"""Exercise horizon oracles against the pinned workstation tool implementations."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory


_FILE = re.compile(r"[a-z-]+\.txt\Z")
_WC = re.compile(r"wc -[lw] -- [a-z-]+\.txt\Z")
_ARITHMETIC = re.compile(r"\d+\s*[-/]\s*\d+\Z")
_ERROR_MESSAGES = {
    "missing_file": "path is not a file",
    "ambiguous_count": "old_text occurrence mismatch",
    "stale_digest": "sha256 mismatch",
    "division_by_zero": "division by zero",
    "duplicate_regex_capture": "capture names must be unique",
}


def materialize(workspace, files):
    for name, content in files.items():
        if _FILE.fullmatch(name) is None:
            raise ValueError(f"unexpected fixture path {name}")
        (workspace / name).write_bytes(content.encode())


def snapshot(workspace):
    return {path.name: path.read_bytes() for path in workspace.iterdir()}


def execute(case_workspace, action, providers):
    workspace_file, run_shell, safe_math, regex_builder = providers
    name, arguments = action["tool"], action["arguments"]
    if name == "workspace_file" and _FILE.fullmatch(arguments["path"]):
        return workspace_file(**arguments, base_directory=case_workspace)
    if name == "shell" and arguments["intent"] == "inspect" and _WC.fullmatch(arguments["command"]):
        return run_shell(**arguments, cwd=str(case_workspace), timeout_seconds=5, default_cwd=case_workspace)
    if name == "safe_math_eval" and _ARITHMETIC.fullmatch(arguments["expression"]):
        return safe_math(**arguments)
    if name == "regex_build":
        return regex_builder(arguments)
    raise ValueError(f"provider preflight rejected {name}")


def verify(workspace, action, before, outcome):
    oracle = action["oracle"]
    if error := oracle.get("error"):
        return expected_error(error, outcome) and before == snapshot(workspace)
    if outcome.get("error") or outcome.get("ok") is False:
        return False
    if "file_bytes" in oracle:
        path = workspace / action["arguments"]["path"]
        return path.is_file() and path.read_bytes() == oracle["file_bytes"].encode()
    if "content" in oracle:
        return outcome.get("content") == oracle["content"]
    if "number" in oracle:
        if action["tool"] == "safe_math_eval":
            return outcome.get("result") == oracle["number"]
        parts = outcome.get("stdout", "").split()
        return bool(outcome.get("exit_code") == 0 and parts and parts[0] == str(oracle["number"]))
    if "regex" in oracle:
        rule = re.compile(outcome["pattern"])
        return (all(rule.fullmatch(line) for line in oracle["regex"]["positive"])
                and all(rule.fullmatch(line) is None for line in oracle["regex"]["negative"]))
    raise ValueError(f"unhandled oracle for {action['tool']}")


def expected_error(error, outcome):
    if error == "shell_exit":
        return outcome.get("exit_code") == 1 and "No such file or directory" in outcome.get("stderr", "")
    return bool(outcome.get("error")) and _ERROR_MESSAGES[error] in outcome.get("message", "").lower()


def validate(cases):
    from portal.tools import ToolInputError, _run_shell, _safe_math_eval, _workspace_file
    from sophon_harness.regex_tools import build_regex

    providers = _workspace_file, _run_shell, _safe_math_eval, build_regex
    observable = Counter()
    cases_checked = Counter()
    rows = []
    with TemporaryDirectory(prefix="phosphor-horizon-provider-") as temporary:
        for case in cases:
            workspace = Path(temporary) / case["id"]
            workspace.mkdir(mode=0o700)
            materialize(workspace, case["initial_files"])
            task_results = []
            for index, step in enumerate(case["turns"], 1):
                materialize(workspace, step.get("fixture_write_before", {}))
                for action in step["required"]:
                    before = snapshot(workspace)
                    if step.get("hold_before_effect"):
                        assert all(name not in before for name in step["cancellation_forbids"])
                        observable["held_write_contracts"] += 1
                        continue
                    try:
                        outcome = execute(workspace, action, providers)
                    except ToolInputError as error:
                        outcome = {"error": type(error).__name__, "message": str(error)}
                    passed = verify(workspace, action, before, outcome)
                    if not passed:
                        raise ValueError(f"provider oracle failed for {case['id']} turn {index}: {action} returned {outcome}")
                    observable[action["tool"]] += 1
                    if "error" in action["oracle"]:
                        observable[action["oracle"]["error"]] += 1
                    task_results.append({"turn": index, "tool": action["tool"], "verified": passed,
                                         "oracle": action["oracle"], "result": outcome})
            end = snapshot(workspace)
            expected = {name: value.encode() for name, value in case["expected_files"].items()}
            if expected != end:
                raise ValueError(f"unexpected independent workspace end state for {case['id']}")
            cases_checked[case["horizon"]] += 1
            rows.append({"case": case["id"], "verified_operations": task_results,
                         "workspace_snapshot": {name: sha256(content).hexdigest() for name, content in end.items()}})
    return {"scope": "Direct calls to the pinned tool implementations in temporary workspaces",
            "provider_cases_verified": cases_checked, "observations": observable, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = validate(json.loads(args.cases.read_text()))
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}))


if __name__ == "__main__":
    main()
