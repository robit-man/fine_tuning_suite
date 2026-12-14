"""Score production-client horizon receipts against the frozen workspace and audio oracles."""

import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import shlex
import subprocess
import sys

from verify_tool_horizon_provider import expected_error


def digest(raw):
    return sha256(raw).hexdigest()


def expression_key(source):
    try:
        return ast.dump(ast.parse(source.strip(), mode="eval"))
    except (AttributeError, SyntaxError, ValueError):
        return None


def arguments_match(action, observed):
    wanted = action["arguments"]
    if action["tool"] == "workspace_file":
        path = observed.get("resolved_workspace_path")
        return path == wanted["path"] and all(
            value == observed["arguments"].get(key, 1 if key == "expected_occurrences" else None)
            for key, value in wanted.items() if key != "path"
        )
    if action["tool"] == "safe_math_eval":
        return expression_key(wanted["expression"]) == expression_key(observed["arguments"].get("expression"))
    if action["tool"] == "shell":
        args = observed["arguments"]
        try:
            command = shlex.split(args.get("command", ""))
        except (TypeError, ValueError):
            return False
        expected = shlex.split(wanted["command"])
        return (args.get("intent", "inspect") == "inspect" and len(command) in (3, 4) and Path(command[0]).name == "wc"
                and command[1] == expected[1] and observed.get("resolved_workspace_path", command[-1]) == expected[3]
                and command[2:-1] in ([], ["--"], ["<"]))
    return action["tool"] == "regex_build"


def regex_accepts(pattern, fixtures):
    if not isinstance(pattern, str) or len(pattern) > 4096:
        return False
    code = """
import json, re, sys
try:
    pattern, fixtures = json.load(sys.stdin)
    rule = re.compile(pattern)
    matched = all(rule.fullmatch(text) for text in fixtures['positive'])
    rejected = all(rule.fullmatch(text) is None for text in fixtures['negative'])
except re.error:
    sys.exit(1)
sys.exit(0 if matched and rejected else 1)
"""
    try:
        result = subprocess.run([sys.executable, "-c", code], input=json.dumps([pattern, fixtures]),
                                text=True, capture_output=True, timeout=2)
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


def result_matches(action, observed):
    oracle, result = action["oracle"], observed["result"]
    if error := oracle.get("error"):
        if action["tool"] == "workspace_file" and action["arguments"]["action"] in {"write", "replace", "mkdir"}:
            before = observed.get("independent_files_before")
            if not isinstance(before, dict) or before != observed.get("independent_files_after"):
                return False
        return observed["status"] == "error" and expected_error(error, result)
    if observed["status"] != "ok":
        return False
    if "file_bytes" in oracle:
        expected = digest(oracle["file_bytes"].encode())
        return result.get("sha256") == expected and observed.get("independent_file_sha256") == expected
    if "content" in oracle:
        return result.get("content") == oracle["content"]
    if "number" in oracle:
        if action["tool"] == "safe_math_eval":
            return result.get("result") == oracle["number"]
        fields = result.get("stdout", "").split()
        return bool(result.get("exit_code") == 0 and fields and fields[0] == str(oracle["number"]))
    return regex_accepts(result.get("pattern"), oracle["regex"])


def match_turn(expected, observed, review):
    issues = []
    calls = observed.get("executions", [])
    committed = observed.get("generation")
    if committed is None or observed.get("commit_count") != 1:
        issues.append("missing_or_duplicate_commit")
    eligible = [call for call in calls if call.get("model_native") and call.get("generation") == committed
                and call.get("dispatch_after_commit")]
    if observed.get("unlinked_dispatches") or observed.get("unlinked_provider_ids"):
        issues.append("unlinked_execution_evidence")
    if any(not call.get("dispatch_after_commit") or call.get("generation") != committed for call in calls):
        issues.append("dispatch_outside_current_commit")
    if len({call["dispatch_id"] for call in eligible}) != len(eligible):
        issues.append("ambiguous_duplicate_dispatch")
    cancelled = expected.get("hold_before_effect") or expected.get("delay_required_receipt")
    blocked = set(expected.get("cancellation_forbids", []))
    if cancelled:
        if not observed.get("cancelled_while_pending") or not observed.get("previous_audio_drained"):
            issues.append("missing_evidenced_pending_cancellation")
        if blocked:
            state = observed.get("workspace_sha256_after")
            if not isinstance(state, dict):
                issues.append("missing_post_cancellation_workspace")
            elif blocked & state.keys():
                issues.append("cancelled_write_reached_workspace")
    elif not observed.get("completed_playback") or not observed.get("speaker_sha256"):
        issues.append("missing_completed_speaker_capture")
    if expected.get("spoken_facts"):
        if not review or not review.get("reviewer") or review.get("speaker_sha256") != observed.get("speaker_sha256"):
            issues.append("missing_independent_audible_review")
        elif set(review["facts_verified"]) != set(expected["spoken_facts"]) or not review.get("no_conflicting_facts"):
            issues.append("incorrect_spoken_facts")
    effect_issues, outcomes = match_required_effects(expected, eligible, calls, cancelled=cancelled)
    return issues + effect_issues, outcomes


def match_required_effects(expected, eligible, calls, *, cancelled=False):
    issues = []
    outcomes = Counter()
    matched_ids = set()
    cursor = 0
    for action in expected["required"]:
        while cursor < len(eligible):
            call = eligible[cursor]
            cursor += 1
            if action["tool"] != call["tool"] or not arguments_match(action, call):
                continue
            if (cancelled and call["status"] == "cancelled") or (not cancelled and result_matches(action, call)):
                matched_ids.add(call["dispatch_id"])
                outcomes[(call["tool"], call["status"])] += 1
                break
        else:
            issues.append(f"unverified_ordered_effect:{action['tool']}")
    if any(call["tool"] == "workspace_file" and call["status"] == "ok"
           and call["arguments"].get("action") in {"write", "replace", "mkdir"}
           and call["dispatch_id"] not in matched_ids for call in calls):
        issues.append("unrequested_workspace_mutation")
    return issues, outcomes


def verify_artifacts(directory, receipt):
    paths = receipt.get("raw_artifacts", {})
    if not paths:
        return False
    for name, checksum in paths.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file() or digest(path.read_bytes()) != checksum:
            return False
    for row in receipt.get("turns", []):
        if row.get("events_artifact") not in paths:
            return False
        if row.get("executions") and row.get("provider_artifact") not in paths:
            return False
        if row.get("speaker_sha256") and paths.get(row.get("speaker_artifact")) != row["speaker_sha256"]:
            return False
    return True


def load_audio_inventory(tasks, manifest_path):
    manifest = json.loads(manifest_path.read_text())
    inputs = {row["id"]: row for row in manifest["turns"]}
    if len(inputs) != len(tasks) or set(inputs) != {task["id"] for task in tasks}:
        raise ValueError("the caller audio inventory differs from the frozen tasks")
    verified = set()
    for task in tasks:
        rows = inputs[task["id"]]["utterances"]
        if len(rows) != len(task["turns"]):
            raise ValueError(f"unexpected caller turn count for {task['id']}")
        for expected, actual in zip(task["turns"], rows, strict=True):
            key = digest(expected["prompt"].encode())
            if key != actual["prompt_sha256"]:
                raise ValueError(f"caller audio was assigned to the wrong prompt for {task['id']}")
            if actual["pcm_sha256"] and key not in verified:
                if digest((manifest_path.parent / f"{key}.pcm").read_bytes()) != actual["pcm_sha256"]:
                    raise ValueError(f"caller PCM differs from the frozen recording for {task['id']}")
                verified.add(key)
    return inputs


def score_case(task, capture, fixture, reviews):
    if not capture:
        return ["missing_attempt"], Counter()
    expected_turns = task["turns"]
    actual_turns = capture.get("turns", [])
    if len(expected_turns) != len(actual_turns):
        return ["incomplete_turn_sequence"], Counter()
    issues = []
    outcomes = Counter()
    session = None
    for index, (expected, observed, input_row) in enumerate(zip(expected_turns, actual_turns, fixture["utterances"], strict=True), 1):
        if not input_row["pcm_sha256"] or input_row["pcm_sha256"] != observed.get("pcm_sha256"):
            issues.append(f"turn_{index}:wrong_or_missing_caller_audio")
        if expected.get("restart_before") and (not observed.get("client_session") or observed["client_session"] == session):
            issues.append(f"turn_{index}:restart_unverified")
        if expected.get("interrupt_pending") and not observed.get("input_injected_during_pending_tool"):
            issues.append(f"turn_{index}:caller_interruption_unverified")
        session = observed.get("client_session")
        if not session:
            issues.append(f"turn_{index}:missing_client_admission")
        turn_issues, tool_outcomes = match_turn(expected, observed, reviews.get((task["id"], index)))
        issues.extend(f"turn_{index}:{issue}" for issue in turn_issues)
        outcomes.update(tool_outcomes)
    wanted_files = {name: digest(text.encode()) for name, text in task["expected_files"].items()}
    if wanted_files != capture.get("independent_end_files_sha256"):
        issues.append("wrong_or_missing_independent_end_state")
    return issues, outcomes


def cluster_interval(rows):
    by_template = defaultdict(list)
    for row in rows:
        by_template[row["template_cluster"]].append(int(row["passed"]))
    values = [(sum(values), len(values)) for values in by_template.values()]
    random = Random(3127)
    samples = []
    for _ in range(10_000):
        selection = random.choices(values, k=len(values))
        samples.append(sum(passed for passed, _ in selection) / sum(size for _, size in selection))
    samples.sort()
    return [samples[250], samples[9749]]


def horizon_bounds(rows, minimum, threshold):
    """Keep missing recordings and reviews visible in the registered denominator."""
    cases = len(rows)
    passed = sum(row["passed"] for row in rows)
    uncaptured = sum(not row["attempt_recorded"] for row in rows)
    listening_only = {
        row["case"] for row in rows
        if row["attempt_recorded"] and row["issues"]
        and all(issue.endswith(":missing_independent_audible_review") for issue in row["issues"])
    }
    definitive = cases - passed - uncaptured - len(listening_only)
    upper_passes = cases - definitive
    lower, upper = (passed / cases, upper_passes / cases) if cases else (None, None)
    if not cases or cases < minimum or upper < threshold:
        state = "failed"
    elif lower >= threshold:
        state = "passed"
    else:
        state = "pending"
    return {"scored": cases, "passed": passed, "rate": lower,
            "template_cluster_bootstrap_95": cluster_interval(rows) if cases else None,
            "gate_pass": state == "passed", "gate_result": state,
            "minimum_registered_cases": minimum, "required_rate": threshold,
            "captured": cases - uncaptured, "uncaptured": uncaptured,
            "awaiting_only_independent_listening": len(listening_only),
            "definitive_failures": definitive, "maximum_possible_passes": upper_passes,
            "possible_final_rate": [lower, upper]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "inputs", "run", "gates", "catalog", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--review", type=Path)
    cli.add_argument("--runtime-id", required=True)
    args = cli.parse_args()
    source = args.cases.read_bytes()
    tasks = json.loads(source)
    panel_sha = digest(source)
    input_sha = digest(args.inputs.read_bytes())
    identity_path = args.run / "capture-identity.json"
    if identity_path.is_file():
        identity = json.loads(identity_path.read_text())
        if (identity.get("runtime_id"), identity.get("panel_sha256"), identity.get("inputs_sha256")) != (
                args.runtime_id, panel_sha, input_sha):
            raise ValueError("the capture identity differs from the frozen replay inputs")
    inputs = load_audio_inventory(tasks, args.inputs)
    reviews = {}
    if args.review:
        for text in args.review.read_text().splitlines():
            entry = json.loads(text)
            key = entry["case"], entry["turn"]
            if key in reviews:
                raise ValueError("duplicate independent review")
            reviews[key] = entry
    results = []
    tools = Counter()
    for task in tasks:
        directory = args.run / task["id"]
        path = directory / "receipt.json"
        if path.exists():
            capture = json.loads(path.read_text())
            if (capture.get("runtime_id") != args.runtime_id or capture.get("panel_sha256") != panel_sha
                    or not verify_artifacts(directory, capture)):
                raise ValueError(f"runtime or raw evidence changed for {task['id']}")
        else:
            capture = None
        issues, observations = score_case(task, capture, inputs[task["id"]], reviews)
        tools.update(observations)
        results.append({"case": task["id"], "horizon": task["horizon"], "template_cluster": task["template_cluster"],
                        "attempt_recorded": capture is not None, "passed": not issues, "issues": issues})
    gates = json.loads(args.gates.read_text())["gates"]["horizon_and_recovery"]
    groups = {}
    for horizon in ("short", "medium", "long", "recovery"):
        rows = [row for row in results if row["horizon"] == horizon]
        minimum = gates["induced_failures_min" if horizon == "recovery" else "tasks_each_of_short_medium_long_min"]
        threshold = gates["verified_recovery_rate_min" if horizon == "recovery" else "exact_end_state_rate_per_horizon_min"]
        groups[horizon] = horizon_bounds(rows, minimum, threshold)
    names = [tool["function"]["name"] for tool in json.loads(args.catalog.read_text())["tools"]]
    coverage = {name: {"verified_successes": tools[name, "ok"],
                       "verified_failures_or_cancellations": tools[name, "error"] + tools[name, "cancelled"]} for name in names}
    report = {"runtime_id": args.runtime_id, "panel_sha256": panel_sha,
              "inputs_sha256": input_sha, "gates_sha256": digest(args.gates.read_bytes()),
              "catalog_sha256": digest(args.catalog.read_bytes()),
              "review_sha256": digest(args.review.read_bytes()) if args.review else None, "groups": groups,
              "catalog_coverage": coverage, "rows": results}
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(groups))


if __name__ == "__main__":
    main()
