"""Execute the adapter's next diagnostic and verify the repair in normal chat."""

from collections import defaultdict
import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import random
from statistics import median

from evalplus.eval import PASS, untrusted_check
from evalplus.sanitize import sanitize

from cases import check, inputs, make
from inference import Chat
from skill import CODING_SKILL


TOOL = {"type": "function", "function": {
    "name": "inspect_component",
    "description": "Read the current source of one named pipeline component.",
    "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
}}
ARMS = ("stock", "skill", "trace", "receipt")


def first_call(case, client, guide):
    user, _ = inputs(case)
    user += "\nThere is budget to inspect one file. If the current results justify an inspection, call inspect_component once with the next component."
    result = client.ask(user, guide=guide, tools=[TOOL])
    if not result["calls"]:
        return user, result, None, None
    call = result["calls"][0]
    function = call.get("function", {})
    arguments = function.get("arguments")
    name = arguments.get("name") if isinstance(arguments, dict) else None
    if function.get("name") != "inspect_component" or name not in case.names:
        return user, result, call, None
    return user, result, call, case.names.index(name)


def read_component(case, selected):
    op = case.operations[selected]
    expr = op.mutant if selected == case.faulty else op.reference
    return f"def {case.names[selected]}(values):\n    return {expr}\n"


def verify(case, selected, source):
    entry = case.names[selected]
    inputs = [[], [0], [4], [-2], [-4, 0, 2], [2, 2, 2], [4, 0, 1], [-1, 1]]
    rng = random.Random("independent-verifier-" + case.key)
    inputs.extend([rng.choices(range(-9, 10), k=i % 9) for i in range(64)])
    # Cover the direct target and values that occur in the original pipeline.
    if selected:
        inputs.extend(check(case.operations[0].reference, item) for item in inputs[:])
    args = [[values] for values in inputs]
    expected = [check(case.operations[selected].reference, values) for values in inputs]
    status, _ = untrusted_check("humaneval", sanitize(source, entrypoint=entry), args, entry,
                                expected, 0.0, [0.001] * len(inputs), fast_check=True)
    return status == PASS


def repair(case, client, guide):
    user, action, call, selected = first_call(case, client, guide)
    correct_action = selected is None if case.control else selected == case.faulty
    row = {"action": action, "component": selected, "right_action": correct_action,
           "patch": None, "component_verified": False, "solved": False}
    if selected is None or case.control:
        return row
    name = case.names[selected]
    history = [
        {"role": "user", "content": user},
        {"role": "assistant", "content": action["content"], "tool_calls": [call]},
        {"role": "tool", "tool_name": TOOL["function"]["name"], "tool_call_id": call.get("id", ""),
         "content": read_component(case, selected)},
    ]
    response = client.ask(f"Return the complete fixed Python function {name}. Keep the same signature and "
                          "its specified stage contract. The other file is out of scope for this replacement.",
                          guide=guide, history=history)
    row["patch"] = response
    if not response["error"] and response["content"]:
        row["component_verified"] = verify(case, selected, response["content"])
        row["solved"] = row["right_action"] and row["component_verified"]
    return row


def guide_for(case, arm, predicted):
    if arm == "skill":
        return ("Identify which observation belongs to the current revision and the named stage. "
                "Use a mismatch with the expected behavior to choose a focused inspection. "
                "Keep the repair local. " + CODING_SKILL)
    if arm == "trace":
        target = predicted[case.key]
    elif arm == "receipt":
        target = case.trace()[-1][0]
    else:
        return ""
    if target == 2:
        return "The evidence reader is uncertain. Evaluate the original receipts and choose a justified action."
    return (f"The evidence review proposes inspecting {case.names[target]} first. "
            "Check this suggestion against the raw receipts before choosing an action.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="robit/inkling-2-mini:iq3-xs")
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--tokens", type=int, default=480)
    parser.add_argument("--think", default="low", choices=("off", "low", "medium", "high"))
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--split", choices=("test", "audit"), default="test")
    parser.add_argument("--prediction-arm", help="Select a named arm from a multi-arm prediction receipt")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    multiprocessing.set_start_method("fork")
    prediction_data = args.predictions.read_bytes()
    predictions = {row["id"]: row["chosen"]
                   for row in map(json.loads, prediction_data.splitlines())
                   if args.prediction_arm is None or row.get("arm") == args.prediction_arm}
    # The prefix contains pairs in round-robin family order.
    cases = make(args.split, args.pairs)
    if "trace" in args.arms and not all(case.key in predictions for case in cases):
        raise ValueError("prediction file does not cover all selected cases")
    think = False if args.think == "off" else args.think
    client = Chat(args.model, args.url, args.tokens, think, args.timeout)
    results = defaultdict(list)
    manifest = {"cases": [case.key for case in cases], "arms": args.arms,
                "split": args.split, "prediction_arm": args.prediction_arm,
                "prediction_sha256": hashlib.sha256(prediction_data).hexdigest(),
                "server": client.version(), "model_digest": client.digest(), "tokens": args.tokens, "think": think}
    with args.output.open("x") as sink:
        print(json.dumps({"manifest": manifest}), file=sink, flush=True)
        for index, case in enumerate(cases):
            arms = list(args.arms)
            for arm in arms[index % len(arms):] + arms[:index % len(arms)]:
                guide = guide_for(case, arm, predictions)
                row = repair(case, client, guide)
                row.update(id=case.key, arm=arm, family=case.family, control=case.control)
                print(json.dumps(row), file=sink, flush=True)
                results[arm].append(row)
                print(json.dumps({key: row[key] for key in ("id", "arm", "right_action", "solved")}), flush=True)
    summary = {"manifest": manifest, "scores": {}}
    for arm, rows in results.items():
        pairs = defaultdict(list)
        primary = [row for row in rows if not row["control"]]
        controls = [row for row in rows if row["control"]]
        for row in primary:
            pairs[row["id"].rsplit("-", 1)[0]].append(row["solved"])
        summary["scores"][arm] = {
            "n": len(primary), "correct_action": sum(row["right_action"] for row in primary),
            "invalid_action": sum(row["component"] is None for row in primary),
            "over_budget": sum(len(row["action"]["calls"]) > 1 for row in rows),
            "solved": sum(row["solved"] for row in primary),
            "negative_controls": len(controls),
            "negative_triggers": sum(row["component"] is not None for row in controls),
            "both_pair_members_solved": sum(len(pair) == 2 and all(pair) for pair in pairs.values()),
            "action_api_errors": sum(bool(row["action"]["error"]) for row in rows),
            "patch_api_errors": sum(bool(row["patch"] and row["patch"]["error"]) for row in rows),
            "median_action_ms": median(row["action"]["wall_ms"] for row in rows),
        }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
