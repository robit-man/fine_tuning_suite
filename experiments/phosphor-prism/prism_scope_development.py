"""Prepare and score the counterbalanced Prism spoken preference comparison."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ornith_spoken_scope_development import ARMS, paired
from score_extended_spoken_intent import inspect, summarize
from score_tool_horizon import load_audio_inventory
from tool_horizon_recording import file_sha, write_json


def read(path):
    return json.loads(path.read_text())


def panel(source):
    registration = read(source / "panel/registration.json")
    cases_path = source / "panel/cases.json"
    cases = read(cases_path)
    audio = source / "audio/manifest.json"
    case_ids = [case["id"] for case in cases]
    blocks = registration["blocks"]
    if (registration["cases_sha256"] != file_sha(cases_path)
            or registration["caller_prompts_sha256"] != read(audio)["source_sha256"]
            or registration["catalog_sha256"] != file_sha(source / "catalog.json")
            or registration["arms"] != list(ARMS) or len(blocks) != len(ARMS)
            or len(case_ids) != 40 or len(set(case_ids)) != 40
            or [case for block in blocks for case in block["case_ids"]] != case_ids
            or any(block["arm_order"] != list(ARMS[i:] + ARMS[:i]) or len(block["case_ids"]) != 10
                   for i, block in enumerate(blocks))):
        raise ValueError("the spoken comparison differs from its frozen caller inputs or block order")
    return registration, cases, load_audio_inventory(cases, audio)


def prepare(args):
    registration, _, _ = panel(args.source)
    base = read(args.profile)
    recipe = args.fit / "fit/recipe.json"
    recipe_sha = file_sha(recipe)
    fit_evidence = args.fit / "completed-fit-evidence.sha256"
    render_evidence = args.source / "render-evidence.sha256"
    if (read(recipe)["profile_sha256"] != file_sha(args.profile)
            or base["qwen4"]["reasoning_effort"] != "low" or not read(recipe)["updates"]):
        raise ValueError("the reference profile differs from the fitted native parent")
    if not args.token_file.is_file():
        raise ValueError("the isolated replay needs its Portal credential")
    common = {**base, "speech_worker_url": f"ws://127.0.0.1:{args.speech_port}/tts",
              "phosphor_harness": {**base["phosphor_harness"], "url": f"http://127.0.0.1:{args.portal_port}",
                                   "token_file": str(args.token_file.resolve())}}
    profiles = {}
    for arm in ARMS:
        config = deepcopy(common)
        if arm != "parent":
            target = args.fit / "fit" / arm
            summary = read(target / "summary.json")
            weights = target / "attention.safetensors"
            if (summary["arm"] != arm or summary["recipe_sha256"] != recipe_sha or summary["updates"] != len(read(recipe)["updates"])
                    or summary["adapter_sha256"] != file_sha(weights)):
                raise ValueError(f"incomplete or altered Prism adapter: {arm}")
            config["qwen4"]["adapter"] = {"path": str(weights.resolve()), "sha256": summary["adapter_sha256"]}
        elif file_sha(Path(config["qwen4"]["adapter"]["path"])) != config["qwen4"]["adapter"]["sha256"]:
            raise ValueError("the reference adapter changed")
        profiles[arm] = config
    plan = {"panel_sha256": registration["cases_sha256"], "catalog_sha256": registration["catalog_sha256"],
            "inputs_sha256": file_sha(args.source / "audio/manifest.json"), "fit_evidence_sha256": file_sha(fit_evidence),
            "render_evidence_sha256": file_sha(render_evidence), "recipe_sha256": recipe_sha,
            "blocks": registration["blocks"], "profiles": profiles}
    destination = args.out / "plan.json"
    if destination.is_file():
        if read(destination) != plan or any(read(args.out / f"{arm}.json") != config for arm, config in profiles.items()):
            raise ValueError("Prism replay inputs changed since the preceding attempt")
        return
    with TemporaryDirectory(prefix="scope-plan-", dir=args.out.parent) as staging:
        directory = Path(staging) / "planned"
        directory.mkdir(mode=0o700)
        for arm, config in profiles.items():
            write_json(directory / f"{arm}.json", config)
        write_json(directory / "plan.json", plan)
        directory.rename(args.out)


def ready_matches(ready, config, reference):
    harness = ready.get("phosphor_harness", {})
    expected_harness = reference["phosphor_harness"]
    return (ready.get("status") == "ready" and ready.get("native_reasoning_effort") == "low"
            and ready.get("native_attention_adapter_sha256") == config["qwen4"]["adapter"]["sha256"]
            and ready.get("native_host_expert_layers") == reference["native_host_expert_layers"]
            and ready.get("speak_tool_prefaces") is False
            and all(harness.get(key) == expected_harness[key] for key in ("tool_count", "tool_names", "prompt_sha256")))


def score(args):
    registration, cases, inventory = panel(args.source)
    plan = read(args.plan / "plan.json")
    reference = read(args.reference_ready)
    if (plan["panel_sha256"] != registration["cases_sha256"] or plan["catalog_sha256"] != registration["catalog_sha256"]
            or plan["inputs_sha256"] != file_sha(args.source / "audio/manifest.json")
            or plan["blocks"] != registration["blocks"] or set(plan["profiles"]) != set(ARMS)):
        raise ValueError("the fitted Prism replay differs from the registered panel")
    roots, indexes, results, common = {}, {}, {}, None
    for arm in ARMS:
        capture = args.capture / arm
        roots[arm] = capture
        identity = read(capture / "capture-identity.json")
        runtime = f"prism-spoken-scope-dev-{arm}"
        expected = (runtime, plan["panel_sha256"], plan["inputs_sha256"], plan["catalog_sha256"])
        actual = tuple(identity[key] for key in ("runtime_id", "panel_sha256", "inputs_sha256", "catalog_sha256"))
        settings = tuple(identity.get(key) for key in ("url", "portal_port", "deployed_suite", "vad_sha256", "timeout"))
        if (expected != actual or not all(settings) or (common and common != settings)
                or {path.parent.name for path in capture.glob("*/receipt.json")} != {case["id"] for case in cases}):
            raise ValueError(f"unexpected or incomplete deployed capture: {arm}")
        common = settings
        rows = [inspect(case, inventory[case["id"]]["utterances"][0], capture / case["id"], runtime,
                        plan["panel_sha256"], None) for case in cases]
        indexes[arm] = {row["id"]: row for row in rows}
        results[arm] = {"summary": summarize(rows), "rows": rows}

    plan_digest = file_sha(args.plan / "plan.json")
    for number, block in enumerate(plan["blocks"], 1):
        for arm in block["arm_order"]:
            entry = read(args.blocks / f"{number:02d}-{arm}.json")
            config = plan["profiles"][arm]
            ready = Path(entry["readiness"])
            wanted = {case: file_sha(roots[arm] / case / "receipt.json") for case in block["case_ids"]}
            if (not ready.resolve().is_relative_to(args.blocks.parent.resolve())
                    or entry["plan_sha256"] != plan_digest or entry["receipts"] != wanted
                    or entry["readiness_sha256"] != file_sha(ready) or not ready_matches(read(ready), config, reference)):
                raise ValueError(f"changed Prism block or adapter readiness: {number}, {arm}")
    write_json(args.out, {"scope": registration["scope"], "plan_sha256": plan_digest, "arms": results,
                          "changes_from_parent": {
                              arm: {"review_eligible_requested_actions": paired(cases, indexes["parent"], indexes[arm], True),
                                    "unwanted_dispatches": paired(cases, indexes["parent"], indexes[arm], False)}
                              for arm in ARMS[1:]}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    planner = commands.add_parser("prepare")
    for name in ("source", "fit", "profile", "token-file", "out"):
        planner.add_argument(f"--{name}", type=Path, required=True)
    planner.add_argument("--speech-port", type=int, required=True)
    planner.add_argument("--portal-port", type=int, required=True)
    planner.set_defaults(run=prepare)
    scorer = commands.add_parser("score")
    for name in ("source", "plan", "capture", "blocks", "reference-ready", "out"):
        scorer.add_argument(f"--{name}", type=Path, required=True)
    scorer.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
