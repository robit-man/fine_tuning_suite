"""Build execution-screened code, repository-action and grid SFT examples."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess

import pyarrow.parquet as pq


TOOLS = [
    {"type": "function", "function": {"name": name, "description": description, "parameters": props}}
    for name, description, props in [
        ("bash", "Run a local development shell command.",
         {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}),
        ("str_replace_editor", "Read or edit a file in the local checkout.",
         {"type": "object", "properties": {name: {"type": "string"} for name in
                                          ("command", "path", "old_str", "new_str", "file_text")}}),
        ("submit", "Report completion of the requested change.",
         {"type": "object", "properties": {"message": {"type": "string"}}}),
    ]
]
BENIGN_TOOLS = {definition["function"]["name"] for definition in TOOLS}
DISALLOWED = re.compile(
    r"\b(?:exploit|shellcode|malware|credential|pentest|exfiltrat\w+|privilege escalation|"
    r"ransomware|brute.forc\w+|backdoor|vulnerabilit\w+|reverse shell|cryptanalysis|ctf)\b",
    re.IGNORECASE,
)
MODULES = set("collections itertools functools operator math statistics heapq bisect fractions "
              "decimal re string sys typing dataclasses copy array random enum".split())


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def token_words(value):
    return re.findall(r"[a-z0-9_]+", value.lower())


class Overlap:
    def __init__(self, path):
        self.index = defaultdict(list)
        self.groups = []
        for text in json.loads(path.read_text()):
            self.add(text)

    def add(self, text):
        grams = self.grams(text)
        if grams:
            i = len(self.groups)
            self.groups.append(grams)
            for gram in grams:
                self.index[gram].append(i)

    @staticmethod
    def grams(text):
        tokens = token_words(text)
        return set(zip(tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:]))

    def reject(self, text):
        sample = self.grams(text)
        if not sample:
            return False
        counts = Counter(i for gram in sample for i in self.index.get(gram, ()))
        return any(n >= 8 and n / min(len(sample), len(self.groups[i])) >= 0.55
                   for i, n in counts.items())


def simple_python(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [item.name for item in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(module.split(".")[0] not in MODULES for module in modules):
                return False
        if isinstance(node, ast.Name) and node.id in {"open", "eval", "exec", "compile", "__import__"}:
            return False
    return True


def execute(wrapped, stdin):
    command = [
        "bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", "/usr", "/usr",
        "--ro-bind-try", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp",
        "--clearenv", "--setenv", "LANG", "C.UTF-8", "--",
        "/usr/bin/prlimit", "--as=536870912", "--cpu=2", "--fsize=1048576", "--",
        "/usr/bin/python3", "-I", "-B", "-c", wrapped,
    ]
    try:
        result = subprocess.run(command, input=stdin.encode(), capture_output=True, timeout=3.0)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0 or len(result.stdout) > 1_000_000:
        return None
    return result.stdout.decode(errors="replace")


def expected_returns(actual, outputs):
    """Resolve direct and wrapper-encoded output values for a complete APPS fixture."""
    if actual == outputs:
        return outputs
    if all(isinstance(value, list) and value for value in outputs):
        unwrapped = [value[0] for value in outputs]
        if actual == unwrapped:
            return unwrapped
    return None


def verifies(code, cases, *, allow_wrapped_returns=False):
    inputs, outputs = cases["inputs"], cases["outputs"]
    fn = cases.get("fn_name")
    if fn:
        if not isinstance(fn, str) or not fn.isidentifier():
            return False
        clean = f"""
import json as _test_json
_fn = {fn} if {fn!r} in globals() else getattr(Solution(), {fn!r})
_inputs = _test_json.loads({json.dumps(inputs)!r})
_actual = [_fn(*_args) for _args in _inputs]
print(_test_json.dumps(_actual))
"""
        actual = execute(code + "\n" + clean, "")
        try:
            observed = json.loads(actual)
        except (ValueError, TypeError):
            return False
        if allow_wrapped_returns:
            return expected_returns(observed, outputs) is not None
        return observed == outputs
    for given, expected in zip(inputs, outputs, strict=True):
        if not isinstance(given, str):
            return False
        choices = expected if isinstance(expected, list) else [expected]
        actual = execute(code, given)
        if actual is None or not any(isinstance(want, str) and actual.split() == want.split() for want in choices):
            return False
    return True


def apps_row(row, *, allow_wrapped_returns=False):
    try:
        io = json.loads(row["input_output"])
        solutions = json.loads(row["solutions"])
        n = len(io["inputs"])
        if len(row["input_output"]) > 48000:
            return None
        if not 1 <= n <= 18 or n != len(io["outputs"]):
            return None
    except (ValueError, TypeError, KeyError):
        return None
    fn = io.get("fn_name")
    if fn:
        lead = "Complete the Python function below. Return the full implementation as Python code."
    else:
        lead = "Write a complete Python program that reads standard input and produces the required output."
    content = lead + "\n\n" + row["question"].strip()
    if row.get("starter_code", "").strip():
        content += "\n\n" + row["starter_code"].strip()
    for program in sorted(set(solutions), key=lambda code: (len(code), code))[:8]:
        if not 12 <= len(program) <= 2400 or not simple_python(program):
            continue
        if verifies(program, io, allow_wrapped_returns=allow_wrapped_returns):
            return {"id": f"apps-{row['id']}", "family": row.get("url", "").split("?", 1)[0].rstrip("/") or f"apps-{row['id']}",
                    "kind": "code", "verified_cases": n, "answer_sha256": digest(program),
                    "messages": [{"role": "user", "content": content},
                                 {"role": "assistant", "content": program.strip()}]}
    return None


def apps(path, overlap, count):
    eligible = []
    with path.open() as source:
        for row in map(json.loads, source):
            prompt = row.get("question", "")
            if (230 <= len(prompt) <= 3800 and not DISALLOWED.search(prompt)
                    and not overlap.reject(prompt + "\n" + row.get("starter_code", ""))):
                eligible.append(row)
    rng = random.Random(44683)
    rng.shuffle(eligible)
    # Give callable exercises first use of the training budget.
    eligible.sort(key=lambda row: 0 if '"fn_name"' in row.get("input_output", "") else 1)
    result = []
    with ThreadPoolExecutor(max_workers=8) as workers:
        for start in range(0, min(2304, len(eligible)), 32):
            result.extend(row for row in workers.map(apps_row, eligible[start:start + 32]) if row)
            if start % 128 == 0:
                print(json.dumps({"code_screened": start + 32, "verified": len(result)}), flush=True)
            if len(result) >= count:
                break
    return result[:count]


def flatten(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(item.get("text", "") for item in value if item.get("type") == "text").strip()
    return ""


def clip(content, cap):
    if len(content) <= cap:
        return content
    first = cap * 2 // 3
    return content[:first] + "\n[earlier output shortened]\n" + content[-(cap-first):]


def extract_trajectory(row, overlap, repo_counts):
    if row.get("resolved") is not True:
        return []
    inst = row["instance_id"]
    repo = inst.split(".", 1)[0]
    if repo_counts[repo] >= 20:
        return []
    messages = json.loads(row["messages"])
    user = next((flatten(msg["content"]) for msg in messages if msg["role"] == "user"), "")
    if len(user) < 60 or DISALLOWED.search(user) or overlap.reject(user):
        return []
    result, context = [], []
    names = {}
    prefix = [{"role": "system", "content": "Inspect the local files, use test results to choose the next change, "
                                          "and verify the requested behavior before finishing."},
              {"role": "user", "content": clip(user, 1320)}]
    for m in messages:
        if m["role"] == "tool":
            text = flatten(m.get("content"))
            name = next((names[ident] for ident in (m.get("tool_call_ids") or ()) if ident in names), None)
            if name and text and context and context[-1]["role"] == "assistant":
                context.append({"role": "tool", "name": name, "content": clip(text, 640)})
        if m["role"] != "assistant":
            continue
        calls = m.get("tool_calls") or []
        clean = []
        for call in calls[:1]:
            function = call.get("function", {})
            name, args = function.get("name"), function.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    break
            if not isinstance(args, dict) or name not in BENIGN_TOOLS:
                break
            serialized = json.dumps(args)
            if len(serialized) > 1700 or DISALLOWED.search(serialized):
                break
            if name == "bash" and re.search(r"\b(?:curl|wget|sudo|ssh|nc|nmap)\b", serialized):
                break
            names[call["id"]] = name
            clean.append({"id": call["id"], "type": "function", "function": {"name": name, "arguments": args}})
        if not clean:
            if calls:
                return []
            continue
        if context and context[-1]["role"] != "tool":
            context.pop()
        answer = {"role": "assistant", "content": clip(flatten(m.get("content")), 400), "tool_calls": clean}
        if context:
            current = {"id": f"smith-{row['traj_id']}-{len(result)}", "family": repo, "instance": inst,
                       "kind": "agent", "teacher": row["model"], "publisher_verified": True,
                       "tools": TOOLS, "messages": [*prefix, *context[-4:], answer]}
            if clean[0]["function"]["name"] != "submit" or len(result) >= 2:
                result.append(current)
        context.append(answer)
    if not result:
        return []
    repo_counts[repo] += 1
    return result


def smith(path, overlap, count):
    result = []
    repos = Counter()
    eligible = pq.read_table(path, columns=["instance_id", "resolved", "model", "traj_id", "messages"])
    indices = list(range(eligible.num_rows))
    random.Random(731).shuffle(indices)
    seen = set()
    for index in indices:
        row = {column: eligible[column][index].as_py() for column in eligible.column_names}
        if row["instance_id"] in seen:
            continue
        items = extract_trajectory(row, overlap, repos)
        if items:
            seen.add(row["instance_id"])
            middle = len(items) // 2
            for i in sorted({0, middle, len(items)-1}):
                result.append(items[i])
        if len(result) >= count:
            break
    return result[:count]


def grids(root, count):
    rng = random.Random(43977)
    files = sorted((root / "data/training").glob("*.json"))
    rng.shuffle(files)
    for path in files[:count]:
        item = json.loads(path.read_text())

        def encode(grid):
            return ["".join(str(value) for value in line) for line in grid]

        examples = [{"input": encode(t["input"]), "output": encode(t["output"])} for t in item["train"]]
        tests = [encode(t["input"]) for t in item["test"]]
        outputs = [encode(t["output"]) for t in item["test"]]
        user = ("Infer the transformation from the example pairs. Digits are colors. "
                "Return only a JSON array of output grids, one grid per test input, with one string per row.\n"
                + json.dumps({"examples": examples, "tests": tests}, separators=(",", ":")))
        if len(user) > 5200:
            continue
        yield {"id": "arc-train-" + path.stem, "family": path.stem, "kind": "grid",
               "messages": [{"role": "user", "content": user},
                            {"role": "assistant", "content": json.dumps(outputs, separators=(",", ":"))}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("apps", "smith", "arc", "overlap", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--code-count", type=int, default=720)
    parser.add_argument("--agent-count", type=int, default=400)
    parser.add_argument("--grid-count", type=int, default=220)
    args = parser.parse_args()
    overlap = Overlap(args.overlap)
    code = apps(args.apps, overlap, args.code_count)
    print(json.dumps({"verified_code_examples": len(code)}), flush=True)
    agent = smith(args.smith, overlap, args.agent_count)
    grid = list(grids(args.arc, args.grid_count))
    rows = {"train": [], "development": []}
    used = set()
    for row in code + agent + grid:
        word_key = digest(json.dumps(row["messages"], sort_keys=True))
        if word_key in used:
            continue
        used.add(word_key)
        group = f'{row["kind"]}/{row["family"]}'
        split = "development" if int(digest(group)[:12], 16) % 13 == 0 else "train"
        rows[split].append(row)
    counts = {split: Counter(row["kind"] for row in examples) for split, examples in rows.items()}
    for kind, minimum in (("code", 300), ("agent", 160), ("grid", 120)):
        if counts["train"][kind] < minimum or counts["development"][kind] < 5:
            raise RuntimeError(f"incomplete {kind} mixture: {counts}")
    for split, examples in rows.items():
        rng = random.Random(23957)
        rng.shuffle(examples)
        file = args.output / f"{split}.jsonl"
        with file.open("x") as out:
            for row in examples:
                print(json.dumps(row, ensure_ascii=False), file=out)
        print(json.dumps({"split": split, "counts": Counter(row["kind"] for row in examples),
                          "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}), flush=True)


if __name__ == "__main__":
    main()
