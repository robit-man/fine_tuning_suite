"""Qualify the expanded pause fit on fresh independently registered scripts."""

from argparse import ArgumentParser
from math import ceil
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_emitted_pause_boundary import HOP, NONPAUSE_LIMIT, PROTECTED_LIMIT, summarize
from fit_native_pause_interior import (
    QUIET_WINDOWS_MS, bound_clocks, buffered_centers, evaluate_actions, first_packet_groups, span_acoustics,
    span_triggers, trajectory_rows,
)
from native_pause_support import FAMILIES, MINIMUM_SITES, SPLIT_COUNTS
from qualify_native_pause_support import LENGTHEN_MS, MINIMUM_DETECTION_RECALL
from training_suite.sophon_speech import MARKUP, validate_speech_text
from training_suite.training.sophon_voice.data import transcript_digest


def read_checkpoint(args):
    receipt = read_pinned(args.fit, args.fit_sha256)
    method = receipt["selected"]
    source_file = Path(__file__).with_name("fit_native_pause_interior.py")
    if (not method or receipt["supplemental_role"] != "frames" or receipt["supplemental_clips"] != 65
            or receipt["source_sha256"] != digest(source_file)
            or receipt["protected_frame_limit"] != PROTECTED_LIMIT or receipt["total_nonpause_frame_limit"] != NONPAUSE_LIMIT
            or receipt["maximum_protected_actions"] != 0
            or method["decision_model"] != "span_acoustics_any_frame"):
        raise ValueError("The locked checkpoint must be the admitted trigger-only supplemental fit")
    variant = receipt["variants"][str(method["window_ms"])]
    placement = variant["buffered"][method["placement"]]
    trigger = placement["acoustic_span_triggers"]["any_frame"]
    if trigger["detected_sites"] < receipt["required_sites"] or trigger["actions"]["speech"]:
        raise ValueError("The checkpoint did not pass the original protection gate")
    return receipt, method, variant, placement, trigger


def freeze(args):
    receipt, method, _, _, _ = read_checkpoint(args)
    baseline = read_pinned(args.baseline, args.baseline_sha256)
    prior = read_pinned(args.prior, args.prior_sha256)
    authored = read_pinned(args.panel, args.panel_sha256)
    prior_stock = read_pinned(args.prior_stock, args.prior_stock_sha256)
    parity = read_pinned(args.parity, args.parity_sha256)
    old_holdouts = read_pinned(args.old_holdouts, args.old_holdouts_sha256)
    corpus = read_pinned(args.corpus, args.corpus_sha256)
    if (receipt["registration_sha256"] != args.prior_sha256
            or receipt["baseline_fit_sha256"] != args.baseline_sha256
            or baseline["tokenizer_sha256"] != args.tokenizer_sha256
            or digest(args.tokenizer) != args.tokenizer_sha256
            or authored["schema"] != "phosphor-native-pause-fresh-qualification-v1"
            or set(authored["families"]) != set(FAMILIES)):
        raise ValueError("Expected a fresh set of scripts and the original training registration")
    excluded = {row["text_sha256"] for row in prior["cases"].values()}
    excluded.update(transcript_digest(MARKUP.sub("", row["tagged_text"])) for row in prior_stock["rows"])
    excluded.update(transcript_digest(row["text"]) for row in parity["cases"].values())
    excluded.update(old_holdouts["text_sha256"])
    excluded.update(transcript_digest(row["text_verbatim"]) for row in corpus["samples"])
    known = set(excluded)
    cases = {key: row for key, row in prior["cases"].items() if row["split"] == "train"}
    rows = []
    for family in FAMILIES:
        texts = authored["families"][family]
        if len(texts) != SPLIT_COUNTS["holdout"]:
            raise ValueError(f"Unexpected qualification count for {family}")
        for number, text in enumerate(texts, 1):
            validate_speech_text(text)
            pin = transcript_digest(text)
            key = f"pause-holdout-expanded-{family}-{number:02d}"
            if pin in known or not 18 <= len(words(text)) <= 36:
                raise ValueError(f"Duplicate or unsupported qualification script: {key}")
            known.add(pin)
            cases[key] = {"family": family, "split": "holdout", "text": text, "text_sha256": pin}
            rows.append([key, "en", text])

    args.out.mkdir(mode=0o700)
    panel_path, registration_path = (args.out / name for name in ("holdout.json", "registration.json"))
    write_json(panel_path, rows)
    panel_sha = digest(panel_path)
    write_json(registration_path, {
        "scope": "Fresh independent pause qualification with prior training split pinned",
        "panel_sha256": args.panel_sha256, "original_train_registration_sha256": args.prior_sha256,
        "panels": {"train": prior["panels"]["train"], "holdout": panel_sha},
        "excluded_signatures": len(excluded),
        "exclusion_receipts": {name: getattr(args, f"{name}_sha256")
                               for name in ("prior", "prior_stock", "parity", "old_holdouts", "corpus")},
        "cases": cases, "minimum_usable_consensus_sites": MINIMUM_SITES,
    })
    write_json(args.out / "lock.json", {
        "fit_sha256": args.fit_sha256, "registration_sha256": digest(registration_path),
        "qualification_source_sha256": digest(Path(__file__)), "training_source_sha256": receipt["source_sha256"],
        "tokenizer_sha256": args.tokenizer_sha256, "native_audit_sha256": baseline["audit_sha256"],
        "selected": method, "holdout_panel_sha256": panel_sha, "minimum_recall": MINIMUM_DETECTION_RECALL,
        "protected_frame_limit": PROTECTED_LIMIT, "nonpause_frame_limit": NONPAUSE_LIMIT,
        "maximum_protected_actions": 0, "lengthen_ms": LENGTHEN_MS,
        "edit_policy": "Insert at the middle of the accepted 10 ms window using a 2 ms fade to and from silence",
    })


def fixed_scores(base, acoustic, weights):
    reduced = (acoustic - weights["pca_mean"]) @ np.asarray(weights["pca_components"]).T
    features = np.column_stack((base, reduced))
    normalized = (features - weights["feature_mean"]) / weights["feature_scale"]
    return normalized @ weights["coefficients"] + weights["intercept"]


def score(args):
    receipt, method, variant, placement, trigger = read_checkpoint(args)
    lock = read_pinned(args.lock, args.lock_sha256)
    registration, stock, reviewed, asr, align = bound_clocks(args)
    coverage = read_pinned(args.coverage, args.coverage_sha256)
    capture_source = read_pinned(args.stock.with_name("source.json"), args.source_sha256)
    if (lock["fit_sha256"] != args.fit_sha256 or lock["registration_sha256"] != args.registration_sha256
            or registration["original_train_registration_sha256"] != receipt["registration_sha256"]
            or lock["qualification_source_sha256"] != digest(Path(__file__))
            or lock["training_source_sha256"] != receipt["source_sha256"]
            or capture_source["audit_sha256"] != lock["native_audit_sha256"]
            or args.tokenizer_sha256 != lock["tokenizer_sha256"]
            or lock["holdout_panel_sha256"] != registration["panels"]["holdout"]
            or lock["selected"] != method or coverage["split"] != "holdout" or digest(args.tokenizer) != args.tokenizer_sha256
            or any(coverage[name + "_sha256"] != getattr(args, f"{name}_sha256")
                   for name in ("registration", "stock", "source", "ctc", "whisper"))):
        raise ValueError("Qualification differs from the frozen candidate, source, panel or clock receipts")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    parts = trajectory_rows(stock, reviewed, asr, align, args.stock.parent, tokenizer, len(reviewed))
    base, acoustic, labels, gaps, parents, ends, quiet, eligible, packets = (
        np.concatenate(column) for column in zip(*parts, strict=True)
    )
    active = eligible[:, QUIET_WINDOWS_MS.index(method["window_ms"])]
    scores = np.full(len(labels), -np.inf)
    scores[active] = fixed_scores(base[active], acoustic[active], variant["weights"])
    groups = first_packet_groups(active, quiet, parents, packets)
    proposed = buffered_centers(groups, base[:, 0])[method["placement"]]
    triggered = span_triggers(scores, groups, variant["frame_threshold"])["any_frame"]
    conditioned = np.column_stack((base[proposed], span_acoustics(groups, base)))
    cut_scores = np.full(len(labels), -np.inf)
    cut_scores[proposed] = fixed_scores(conditioned, acoustic[proposed], placement["span_weights"])
    admitted = proposed[triggered]
    accepted = admitted[cut_scores[admitted] >= trigger["threshold"]]

    frames = summarize(scores, variant["frame_threshold"], labels, parents, ends, gaps)
    detected = evaluate_actions(cut_scores, trigger["threshold"], admitted, labels, parents, gaps)
    speech = frames["categories"]["speech"]
    nonpause = [value for name, value in frames["categories"].items() if name != "gap"]
    required = ceil(lock["minimum_recall"] * coverage["placement_coverage"]["total"])
    gates = {
        "coverage": coverage["passes_support_gate"], "recall": detected["detected_sites"] >= required,
        "protected_frames": speech["actions"] <= speech["frames"] * lock["protected_frame_limit"],
        "nonpause_frames": sum(value["actions"] for value in nonpause) <=
        sum(value["frames"] for value in nonpause) * lock["nonpause_frame_limit"],
        "protected_words": detected["actions"]["speech"] <= lock["maximum_protected_actions"],
    }
    write_json(args.out, {
        "scope": "Frozen expanded pause fit on fresh original Talker recordings",
        "lock_sha256": args.lock_sha256, "coverage_sha256": args.coverage_sha256, "split": "holdout",
        "cases": len(reviewed), "quiet_sites": coverage["placement_coverage"]["total"],
        "detected_sites": detected["detected_sites"], "required_sites": required, "checks": gates,
        "placement_qualified": all(gates.values()), "frames": frames, "action_counts": detected["actions"],
        "proposed_actions": [{"case": parents[i], "category": labels[i], "cut_sample": int(ends[i]) - HOP // 2}
                             for i in accepted],
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, handler, sources in (
        ("freeze", freeze, ("fit", "baseline", "tokenizer", "prior", "panel", "prior-stock", "parity", "old-holdouts", "corpus")),
        ("score", score, ("fit", "registration", "stock", "ctc", "whisper-plan", "whisper", "lock", "coverage", "tokenizer")),
    ):
        command = commands.add_parser(name)
        for source in sources:
            command.add_argument(f"--{source}", type=Path, required=True)
            command.add_argument(f"--{source}-sha256", required=True)
        if name == "score":
            for field in ("source", "voice"):
                command.add_argument(f"--{field}-sha256", required=True)
            command.set_defaults(split="holdout")
        command.add_argument("--out", type=Path, required=True)
        command.set_defaults(handler=handler)
    args = parser.parse_args()
    args.handler(args)
