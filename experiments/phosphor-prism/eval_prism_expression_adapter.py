"""Compare an expression adapter against frozen Prism on disjoint native audio."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from fit_prism_receipt_adapter import expression_eval, independent_eval, sha, write_json
from prism_expression_fit_data import load_examples, media_for
from prism_receipt_tasks import make_cases
from training_suite.models.qwen4_tool_adapter import load_attention_adapter
from training_suite.sophon_native_server import load_acoustic_stack, read_profile
from training_suite.sophon_speech import MARKUP


def paired_corpus(args):
    combined = args.out / "verified-inputs"
    combined.mkdir(mode=0o700)
    renders, screens = [], []
    for manifest, screen in ((args.base_renders, args.base_screen), (args.heldout_renders, args.heldout_screen)):
        groups = json.loads(manifest.read_text())["groups"]
        evidence = json.loads(screen.read_text())["curriculum"]["groups"]
        if manifest == args.heldout_renders and any(group["split"] != "holdout" for group in groups):
            raise ValueError("additional evaluation recordings must all belong to the held-out split")
        for group in groups:
            names = [group["request_file"], *(asset["file"] for asset in group["variants"].values())]
            for name in names:
                if Path(name).name != name:
                    raise ValueError("expression audio must be local to its manifest")
                (combined / name).symlink_to((manifest.parent / name).resolve(strict=True))
        renders.extend(groups)
        screens.extend(evidence)
    if len({group["verbatim"].casefold() for group in renders}) != len(renders):
        raise ValueError("the independent expression cohort reuses a source line")
    merged_renders, merged_screen = combined / "renders.json", combined / "screen.json"
    write_json(merged_renders, {"groups": renders})
    write_json(merged_screen, {"curriculum": {"groups": screens}})
    return load_examples(merged_renders, merged_screen)["holdout"]


def cue_positions(report):
    def positions(text):
        locations = []
        for marker in MARKUP.finditer(text):
            prefix = MARKUP.sub("", text[:marker.start()]).casefold()
            lexical_offset = sum(map(len, re.findall(r"\w+", prefix)))
            locations.append((marker.group(), lexical_offset))
        return locations

    rows = []
    for row in report["rows"]:
        if row["wer"] != 0 or not row["cue_sequence_exact"]:
            continue
        expected, observed = positions(row["expected"]), positions(row["answer"])
        rows.append({"id": row["id"], "level": row["level"], "expected": expected, "observed": observed,
                     "exact": expected == observed})
    return {"exact_words_and_cue_positions": sum(row["exact"] for row in rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("profile", "adapter", "base-renders", "base-screen", "heldout-renders", "heldout-screen", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--adapter-sha256", required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    parser.add_argument("--typed-holdout", action="store_true", help="Also compare the frozen typed tool cases")
    parser.add_argument("--exact-transcript-control", action="store_true",
                        help="Run the same expression instructions as text to isolate acoustic recognition")
    args = parser.parse_args()
    profile = read_profile(args.profile)
    if "qwen4" not in profile or "adapter" in profile["qwen4"] or "prism_video" in profile:
        raise ValueError("this experiment starts with the unadapted native acoustic Qwen4 profile")
    args.out.mkdir(mode=0o700)
    cases = paired_corpus(args)
    transcripts = None
    if args.exact_transcript_control:
        groups = json.loads((args.out / "verified-inputs" / "renders.json").read_text())["groups"]
        transcripts = {group["id"]: group["spoken_request"] for group in groups}
    styles = dict(Counter(sample.style for sample in cases))
    identity = {name: sha(getattr(args, name)) for name in
                ("profile", "base_renders", "base_screen", "heldout_renders", "heldout_screen")}
    identity["adapter"] = args.adapter_sha256
    write_json(args.out / "preflight.json", {"cases_by_style": styles, "sha256": identity})
    backplane, embed, metadata = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    audio = media_for(cases, embed)
    write_json(args.out / "ready.json", {"cases_by_style": styles, "runtime": metadata})
    reference = expression_eval(backplane, profile, cases, audio, args.out / "frozen.json")
    exact_text = {}
    if transcripts is not None:
        exact_text["frozen"] = expression_eval(
            backplane, profile, cases, None, args.out / "frozen-oracle.json", transcripts=transcripts,
        )
    tools = {}
    if args.typed_holdout:
        typed = list(make_cases("holdout"))
        tools["frozen"] = independent_eval(backplane, typed, args.out / "typed-frozen.jsonl", profile["max_new_tokens"])
    load_attention_adapter(backplane.model, profile["model"], args.adapter, args.adapter_sha256)
    candidate = expression_eval(backplane, profile, cases, audio, args.out / "adapted.json")
    if transcripts is not None:
        exact_text["adapted"] = expression_eval(
            backplane, profile, cases, None, args.out / "adapted-oracle.json", transcripts=transcripts,
        )
    if args.typed_holdout:
        tools["adapted"] = independent_eval(backplane, typed, args.out / "typed-adapted.jsonl", profile["max_new_tokens"])
    write_json(args.out / "summary.json", {"scope": "native audio, generated words and cue grammar",
                                          "cases_by_style": styles, "inputs": identity, "typed_holdout": tools,
                                          "exact_transcript_control": exact_text,
                                          "frozen": reference, "adapted": candidate,
                                          "cue_positions": {"frozen": cue_positions(reference), "adapted": cue_positions(candidate)}})


if __name__ == "__main__":
    main()
