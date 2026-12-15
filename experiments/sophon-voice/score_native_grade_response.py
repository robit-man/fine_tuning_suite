"""Calibrate a native three-step strength curve against fresh generated audio."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean
import wave

import numpy as np

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import read_clocks
from training_suite.evals.transcription import word_error_counts


BLOCK_SIZE = 5
HELD_ARMS = ("stock", "prior-light", "prior-strong", "low", "medium", "high")


def registration(args):
    plan = read_pinned(args.root / "plan.json", args.plan_sha256)
    source = read_pinned(args.parent / "registration.json", plan["registration_sha256"])
    arms = tuple(plan["arms"]) if args.split == "train" else HELD_ARMS
    rows = [case for case in source["rows"] if case["split"] == args.split]
    if plan["cases"][args.split] != [row["id"] for row in rows]:
        raise ValueError("The response plan and original script split disagree")
    return plan, rows, arms


def blocks(rows):
    return [rows[start:start + BLOCK_SIZE] for start in range(0, len(rows), BLOCK_SIZE)]


def inputs(args):
    _, rows, arms = registration(args)
    block = blocks(rows)[args.block]
    args.out.mkdir(parents=True, mode=0o700)
    args.out.joinpath("audio").mkdir(mode=0o700)
    capture = args.root / f"capture-{args.split}"
    review, catalog = [], []
    for row in block:
        for arm in arms:
            identifier = f"{row['id']}-{arm}"
            metadata = capture / f"{identifier}.json"
            native = read_pinned(metadata, digest(metadata))
            original = capture / f"{identifier}.wav"
            name = f"audio/{identifier}.wav"
            if (native["id"] != identifier or native["tagged_text"] != row["text"]
                    or not native["native_replay_exact"] or digest(original) != native["waveform_sha256"]):
                raise ValueError(f"Unexpected original waveform or transcript for {identifier}")
            with wave.open(str(original), "rb") as pcm:
                if (pcm.getframerate(), pcm.getnchannels(), pcm.getsampwidth(), pcm.getnframes()) != (
                    24000, 1, 2, native["replay_samples"]
                ):
                    raise ValueError(f"Unexpected original PCM layout for {identifier}")
            args.out.joinpath(name).hardlink_to(original)
            review.append({"parent": identifier, "speaker": "default-clone", "review_stratum": args.split,
                           "annotation": row["text"], "playback": {"file": name, "sha256": native["waveform_sha256"]}})
            catalog.append({"id": identifier, "text": row["text"], "file": name, "sample_rate_hz": 24000,
                            "samples": native["replay_samples"], "waveform_sha256": native["waveform_sha256"],
                            "max_arrival_gap_ms": None, "language": "en"})
    write_json(args.out / "ctc-input.json", {"review": review})
    write_json(args.out / "whisper-input.json", {"cases": catalog})


def measure_case(case, arms, captures, clocks, source):
    from audit_voiced_grain import inventory
    from score_graded_native_delivery import measures, provider_targets

    per_arm = {}
    targets = provider_targets(case)
    for arm in arms:
        key = f"{case['id']}-{arm}"
        native = captures[key]
        ctc, whisper = (clock[key] for clock in clocks)
        if (native["tagged_text"] != case["text"]
                or not native["waveform_sha256"] == ctc["hash"] == whisper["input_sha256"]):
            raise ValueError(f"Different word-clock audio for {key}")
        audio = inventory(source / f"{key}.wav", native["waveform_sha256"])
        timed = supported_words(case["text"], ctc, whisper)
        per_arm[arm] = {
            "sha256": native["waveform_sha256"],
            "word_edits": [word_error_counts(case["text"], transcript)[0]
                           for transcript in (ctc["decoded"], whisper["transcript"])],
            "word_axes": {str(index): measures(timed.get(index), audio) for index in targets},
        }
    return {"id": case["id"], "style": case["style"], "text": case["text"],
            "targets": {str(index): feats.tolist() for index, feats in targets.items()}, "arms": per_arm}


def style_mean(records):
    groups = defaultdict(list)
    for style, value in records:
        groups[style].append(value)
    return mean(mean(items) for items in groups.values()) if groups else None


def errors(estimate, target, scales, delta):
    diff = np.abs((estimate - target) / scales)
    return np.where(diff <= delta, diff ** 2 / 2, delta * (diff - delta / 2))


def compare(rows, policy, low, medium, high, prior):
    scales = np.asarray(policy["axis_scales"])
    axis_count = len(scales)
    delta = policy["huber_delta"]
    proposed = (low, medium, high)
    endpoints, archived, totals, stages = [[], []], [[], []], [], []
    added, ranked, details = 0, 0, []
    full_count = 0
    for row in rows:
        arms = row["arms"]
        style = row["style"]
        indices = list(row["targets"])
        target = np.asarray([row["targets"][key] for key in indices]).reshape(-1, axis_count, 2).transpose(2, 0, 1)
        values = {key: np.asarray([arm["word_axes"][word] for word in indices], dtype=float).reshape(-1, axis_count)
                  for key, arm in arms.items()}
        common = np.logical_and.reduce([np.isfinite(value) for value in values.values()])
        full_count += common.size
        totals.append(int(common.sum()))
        misses = {key: [a > b for a, b in zip(arms[key]["word_edits"], arms["stock"]["word_edits"], strict=True)]
                  for key in proposed}
        added += sum(sum(pair) for pair in misses.values())
        ranks, scores = None, [None, None]
        if common.any():
            stock = values["stock"]
            response = {key: values[key] - stock for key in values}
            for index, (picked, base) in enumerate(zip((low, high), prior, strict=True)):
                scores[index] = float(errors(response[picked], target[index], scales, delta)[common].mean())
                endpoints[index].append((style, scores[index]))
                archived[index].append((style, float(errors(response[base], target[index], scales, delta)[common].mean())))
            signed = (target[1] / scales)[common]
            norm = float(signed @ signed)
            if norm > 1e-12:
                ranks = [float((response[arm] / scales)[common] @ signed / norm) for arm in proposed]
                ranked += sum(b > a + 1e-8 for a, b in zip([0., *ranks[:-1]], ranks, strict=True))
                stages.append(row["id"])
        details.append({"id": row["id"], "style": style, "added_edits": misses, "common_cells": int(common.sum()),
                        "registered_cells": int(common.size), "strong_target_projection": ranks, "losses": scores})
    prior_loss, candidate_loss = list(map(style_mean, archived)), list(map(style_mean, endpoints))
    coverage = sum(totals) / max(1, full_count)
    ordinal = ranked / (3 * len(rows))
    improves = all(a is not None and b is not None and a < b - 1e-12
                   for a, b in zip(candidate_loss, prior_loss, strict=True))
    return {
        "low": low, "medium": medium, "high": high, "candidate_endpoint_loss": candidate_loss,
        "prior_endpoint_loss": prior_loss, "retention_pass": added == 0, "additional_word_checks": added,
        "ordinal_pass": ordinal >= policy["ordinal_gate"], "ordered_steps": ranked,
        "registered_steps": 3 * len(rows), "scored_scripts": len(stages), "target_agreement_pass": improves,
        "scored_cells": sum(totals), "registered_cells": full_count,
        "coverage_pass": coverage >= policy["min_common_word_fraction"],
        "eligible": added == 0 and ordinal >= policy["ordinal_gate"] and improves
        and coverage >= policy["min_common_word_fraction"],
        "rows": details,
    }


def run(args):
    from score_graded_native_delivery import AXES

    plan, cases, arms = registration(args)
    source = args.root / f"capture-{args.split}"
    capture = read_pinned(source / "summary.json", args.capture_sha256)
    identity = read_pinned(source / "source.json", args.capture_source_sha256)
    if identity["response_plan_sha256"] != args.plan_sha256 or identity["response_split"] != args.split:
        raise ValueError("This capture does not match the requested response split")
    native = {row["id"]: row for row in capture["rows"]}
    expected = {f"{row['id']}-{arm}" for row in cases for arm in arms}
    if set(native) != expected or capture["replay_exact"] != len(expected):
        raise ValueError("Incomplete exact native response panel")
    clocks = ({}, {})
    for index, group in enumerate(blocks(cases)):
        raw = {f"{row['id']}-{arm}": native[f"{row['id']}-{arm}"] for row in group for arm in arms}
        matched = read_clocks(args.clocks / f"block-{index:02d}", raw)
        for all_rows, partial in zip(clocks, matched, strict=True):
            all_rows.update(partial)
    rows = [measure_case(row, arms, native, clocks, source) for row in cases]
    if args.split == "train":
        results = [compare(rows, plan["policy"], *(f"{direction}-{grade}" for grade in ("050", "100", "150")),
                           ("light-100", "strong-100"))
                   for direction in ("light", "mixed", "strong")]
        rankable = [row for row in results if row["coverage_pass"] and all(
            item is not None for item in row["candidate_endpoint_loss"]
        )]
        clean = [row for row in rankable if row["retention_pass"]]
        candidates = [row for row in clean if row["eligible"]] or clean
        selected = min(candidates, key=lambda row: (not row["ordinal_pass"], not row["target_agreement_pass"],
                                                   sum(row["candidate_endpoint_loss"]))) if candidates else None
    else:
        results = [compare(rows, plan["policy"], "low", "medium", "high", ("prior-light", "prior-strong"))]
        selected = results[0] if results[0]["eligible"] else None
    write_json(args.out, {
        "scope": "Actual original Talker PCM, independent CPU word clocks and Praat on the registered script split",
        "plan_sha256": args.plan_sha256, "capture_sha256": args.capture_sha256, "split": args.split,
        "axes": AXES, "selected": selected, "curves": results, "rows": rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("inputs")
    score = commands.add_parser("score")
    for cli in (prepare, score):
        for name in ("root", "parent", "out"):
            cli.add_argument(f"--{name}", type=Path, required=True)
        cli.add_argument("--plan-sha256", required=True)
        cli.add_argument("--split", choices=("train", "dev"), required=True)
    prepare.add_argument("--block", required=True, type=int)
    score.add_argument("--clocks", type=Path, required=True)
    score.add_argument("--capture-sha256", required=True)
    score.add_argument("--capture-source-sha256", required=True)
    opts = parser.parse_args()
    (inputs if opts.command == "inputs" else run)(opts)
