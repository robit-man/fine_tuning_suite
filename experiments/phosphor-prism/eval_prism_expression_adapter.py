"""Compare an expression adapter against a pinned Prism profile on disjoint native audio."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from fit_prism_receipt_adapter import cue_locations, expression_eval, independent_eval, sha, write_json
from prism_expression_fit_data import materialize_expression_corpus, media_for
from prism_receipt_tasks import make_cases
from training_suite.models.qwen4_tool_adapter import load_attention_adapter
from training_suite.models.qwen4_video_backplane import check_digest
from training_suite.sophon_native_server import load_acoustic_stack, read_profile


def paired_corpus(args):
    inputs = [(args.base_renders, args.base_screen)]
    if args.heldout_renders:
        groups = json.loads(args.heldout_renders.read_text())["groups"]
        if any(group["split"] != "holdout" for group in groups):
            raise ValueError("additional evaluation recordings must all belong to the held-out split")
        inputs.append((args.heldout_renders, args.heldout_screen))
    return materialize_expression_corpus(inputs, args.out / "verified-inputs")["holdout"]


def cue_positions(report):
    rows = []
    for row in report["rows"]:
        if row.get("task", "fixed_reading") != "fixed_reading" or row["wer"] != 0 or not row["cue_sequence_exact"]:
            continue
        expected, observed = cue_locations(row["expected"]), cue_locations(row["answer"])
        rows.append({"id": row["id"], "level": row["level"], "expected": expected, "observed": observed,
                     "exact": expected == observed})
    return {"exact_words_and_cue_positions": sum(row["exact"] for row in rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("profile", "adapter", "base-renders", "base-screen", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--heldout-renders", type=Path, help="Optional independent holdout recordings")
    parser.add_argument("--heldout-screen", type=Path, help="Lexical screen for the additional holdout")
    parser.add_argument("--adapter-sha256", required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    parser.add_argument("--typed-holdout", action="store_true", help="Also compare the frozen typed tool cases")
    parser.add_argument("--pinned-tool-context", type=Path, help="Show the same verified tool schemas on both audio arms")
    lanes = parser.add_mutually_exclusive_group()
    lanes.add_argument("--exact-transcript-control", action="store_true",
                       help="Run audio and exact caller text with the same expression controls")
    lanes.add_argument("--transcript-only", action="store_true",
                       help="Run only the registered caller text for comparison with a sealed audio evaluation")
    parser.add_argument("--role-contrast-only", action="store_true",
                        help="Use the registered performance-and-review pairs for diagnosis")
    args = parser.parse_args()
    if bool(args.heldout_renders) != bool(args.heldout_screen):
        parser.error("additional holdout recordings require their lexical screen")
    check_digest(args.adapter, args.adapter_sha256, artifact="Qwen4 adapter")
    profile = read_profile(args.profile)
    if "qwen4" not in profile or "prism_video" in profile:
        raise ValueError("this experiment requires a native acoustic Qwen4 profile")
    parent = profile["qwen4"].get("adapter")
    expression_tools = None
    if args.pinned_tool_context:
        if "phosphor_harness" not in profile:
            parser.error("the pinned tool context requires a Phosphor Harness profile")
        from training_suite.sophon_harness_session import phosphor_live_prompt
        from training_suite.sophon_runtime import _tool_validators

        expression_tools = json.loads(args.pinned_tool_context.read_text())["expression_tool_definitions"]
        _tool_validators(expression_tools)
        profile["system_prompt"] = phosphor_live_prompt(profile["system_prompt"])
    args.out.mkdir(mode=0o700)
    cases = paired_corpus(args)
    if args.role_contrast_only:
        cases = [case for case in cases if case.role_contrast]
        if not cases:
            raise ValueError("The registered holdout has no matched performance-and-review cases")
    run_audio = not args.transcript_only
    run_text = args.exact_transcript_control or args.transcript_only
    transcripts = {case.name: case.request for case in cases} if run_text else None
    styles = dict(Counter(sample.style for sample in cases))
    identity = {name: sha(getattr(args, name)) for name in
                ("profile", "base_renders", "base_screen", "heldout_renders", "heldout_screen", "pinned_tool_context")
                if getattr(args, name) is not None}
    if parent is not None:
        identity["parent_adapter"] = parent["sha256"]
    identity["adapter"] = args.adapter_sha256
    conditions = {"cases_by_style": styles, "initial_visible_tools": len(expression_tools or []),
                  "expression_attempts": 2 * len(cases) * (int(run_audio) + int(run_text)),
                  "reference": "profile_adapter" if parent is not None else "base_weights", "sha256": identity}
    if args.role_contrast_only:
        conditions["cohort"] = "role_contrasts"
    write_json(args.out / "preflight.json", conditions)
    backplane, embed, metadata = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    replace_targets = None
    if parent is not None:
        if metadata.get("native_attention_adapter_sha256") != parent["sha256"]:
            raise ValueError("the native stack did not load the pinned parent adapter")
        replace_targets = metadata["native_attention_adapter_targets"]
    audio = media_for(cases, embed) if run_audio else None
    write_json(args.out / "ready.json", {**conditions, "runtime": metadata})
    def run_expression(arm, *, transcript=False):
        lane = "transcript" if transcript else "audio"
        filename = f"{arm}-oracle.json" if transcript else f"{arm}.json"
        with (args.out / "expression-attempts.jsonl").open("a", encoding="utf-8", buffering=1) as journal:
            def record(row):
                journal.write(json.dumps({"arm": arm, "lane": lane, **row}) + "\n")

            return expression_eval(backplane, profile, cases, None if transcript else audio, args.out / filename,
                                   transcripts=transcripts if transcript else None, tools=expression_tools, on_case=record)

    reference = run_expression("frozen") if run_audio else None
    exact_text = {}
    if transcripts is not None:
        exact_text["frozen"] = run_expression("frozen", transcript=True)
    tools = {}
    if args.typed_holdout:
        typed = list(make_cases("holdout"))
        tools["frozen"] = independent_eval(backplane, typed, args.out / "typed-frozen.jsonl", profile["max_new_tokens"])
    load_attention_adapter(backplane.model, profile["model"], args.adapter, args.adapter_sha256,
                           replace_targets=replace_targets)
    candidate = run_expression("adapted") if run_audio else None
    if transcripts is not None:
        exact_text["adapted"] = run_expression("adapted", transcript=True)
    if args.typed_holdout:
        tools["adapted"] = independent_eval(backplane, typed, args.out / "typed-adapted.jsonl", profile["max_new_tokens"])
    scope = "exact registered caller text, generated words and cue grammar" if args.transcript_only else "native audio, generated words and cue grammar"
    write_json(args.out / "summary.json", {"scope": scope, "conditions": conditions,
                                          "cases_by_style": styles, "inputs": identity, "typed_holdout": tools,
                                          "exact_transcript_control": exact_text,
                                          "frozen": reference, "adapted": candidate,
                                          "cue_positions": ({"frozen": cue_positions(reference), "adapted": cue_positions(candidate)}
                                                            if run_audio else {})})


if __name__ == "__main__":
    main()
