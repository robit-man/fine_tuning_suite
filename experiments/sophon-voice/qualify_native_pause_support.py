"""Freeze an acoustic pause fit and check its independent original Talker decisions."""

from argparse import ArgumentParser
from math import ceil
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_emitted_pause_boundary import (FEATURES, FUTURE_FEATURES, HOP, NONPAUSE_LIMIT, PROTECTED_LIMIT,
                                        RATE, acoustic_features, clock_labels, packet_context, read_pcm, summarize)
from native_pause_support import (ACOUSTIC_PCA_RANK, LEXICAL_FEATURES, MOTION_FEATURES, NATIVE_FEATURES,
                                  PREVIOUS_FRAME_RANK, PROJECTION_SEED, QUIET_FEATURES, TOKEN_OFFSETS, bound_clocks,
                                  native_context, previous_frame_projection, projected_acoustic_context,
                                  quiet_positions, temporal_context)
from probe_native_cadence_pcm import packet_boundaries


MODEL = "temporal_and_compact_acoustic_state"
MINIMUM_DETECTION_RECALL = .25
LENGTHEN_MS = (0, 40, 80)


def fit_receipt(args):
    fit = read_pinned(args.fit, args.fit_sha256)
    if (fit["selected"] != MODEL or fit["registration_sha256"] != args.registration_sha256
            or fit["acoustic_state"]["projection_seed"] != PROJECTION_SEED
            or fit["acoustic_state"]["projection_rank"] != PREVIOUS_FRAME_RANK
            or fit["acoustic_state"]["pca_rank"] != ACOUSTIC_PCA_RANK
            or fit["protected_frame_limit"] != PROTECTED_LIMIT or fit["total_nonpause_frame_limit"] != NONPAUSE_LIMIT):
        raise ValueError("The locked pause model must have passed the original training gate")
    return fit, fit["results"][MODEL]


def freeze(args):
    fit, model = fit_receipt(args)
    registration = read_pinned(args.registration, args.registration_sha256)
    lexical = tuple(f"{side}_{name}" for side in TOKEN_OFFSETS for name in LEXICAL_FEATURES)
    expected = (*FEATURES, *FUTURE_FEATURES, *NATIVE_FEATURES, *lexical, *QUIET_FEATURES, *MOTION_FEATURES,
                *(f"frame_pca_{i:02d}" for i in range(ACOUSTIC_PCA_RANK)))
    if (tuple(model["features"]) != expected or model["threshold"] is None
            or model["oof"]["detected_gaps"] < fit["minimum_oof_detections"]):
        raise ValueError("Compact state model is ineligible for independent qualification")
    write_json(args.out, {
        "registration_sha256": args.registration_sha256, "fit_sha256": args.fit_sha256,
        "source_sha256": digest(Path(__file__)),
        "training_source_sha256": digest(Path(__file__).with_name("native_pause_support.py")),
        "holdout_panel_sha256": registration["panels"]["holdout"], "model": MODEL,
        "minimum_detection_recall": MINIMUM_DETECTION_RECALL, "maximum_insertions_on_protected_words": 0,
        "lengthen_ms": LENGTHEN_MS, "event_policy": "First accepted position within an uninterrupted quiet run",
        "edit_policy": "Insert at the middle of the accepted 10 ms window using a 2 ms fade to and from silence",
        "protected_frame_limit": PROTECTED_LIMIT, "total_nonpause_frame_limit": NONPAUSE_LIMIT,
    })


def stock_scores(row, stock, directory, tokenizer, model, projection):
    pcm = read_pcm(Path(row["playback"]["file"]))
    ends, history = acoustic_features(pcm)
    edges = packet_boundaries(stock["native_decoder_batches"], len(pcm))
    following = packet_context(pcm, ends, edges, history[:, 0])
    native = native_context(stock, ends, tokenizer)[:, :len(NATIVE_FEATURES) + len(LEXICAL_FEATURES) * len(TOKEN_OFFSETS)]
    temporal = temporal_context(stock, ends, history)
    current, previous = projected_acoustic_context(stock, ends, directory, projection)
    pca = model["acoustic_pca"]
    reduced = (np.column_stack((current, previous)) - pca["mean"]) @ np.asarray(pca["components"]).T
    features = np.column_stack((history, following, native, temporal, reduced))
    active = quiet_positions(history) & np.isfinite(following).all(axis=1)
    mean, scale, weights = (np.asarray(model[name]) for name in ("feature_mean", "feature_scale", "coefficients"))
    scores = np.full(len(ends), -np.inf)
    scores[active] = ((features[active] - mean) / scale) @ weights + model["intercept"]
    return ends, history, scores


def action_indices(quiet, scores, threshold):
    # Quiet run identities depend only on the frames already observed.
    run = np.cumsum(~quiet)
    accepted = np.flatnonzero(np.isfinite(scores) & (scores >= threshold))
    _, first_in_run = np.unique(run[accepted], return_index=True)
    return accepted[first_in_run]


def score(args):
    if args.split != "holdout":
        raise ValueError("Independent pause qualification requires the frozen held scripts")
    fit, model = fit_receipt(args)
    lock = read_pinned(args.lock, args.lock_sha256)
    if (lock["fit_sha256"] != args.fit_sha256 or lock["registration_sha256"] != args.registration_sha256
            or lock["source_sha256"] != digest(Path(__file__))
            or lock["training_source_sha256"] != digest(Path(__file__).with_name("native_pause_support.py"))
            or digest(args.tokenizer) != fit["tokenizer_sha256"]):
        raise ValueError("Independent qualification differs from the frozen checkpoint or code")
    registration, stock, reviewed, asr, align = bound_clocks(args)
    coverage = read_pinned(args.coverage, args.coverage_sha256)
    pins = ("registration", "stock", "source", "ctc", "whisper")
    if (coverage["split"] != "holdout" or
            any(coverage[name + "_sha256"] != getattr(args, name + "_sha256") for name in pins) or
            lock["holdout_panel_sha256"] != registration["panels"]["holdout"]):
        raise ValueError("Independent coverage must use the same locked audio and clocks")
    projection = previous_frame_projection(next(iter(stock.values()))["latent_shape"][-1])
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    parts, actions = [], []
    for done, row in enumerate(reviewed, 1):
        key = row["parent"]
        if asr[key]["status"] != "scored":
            raise ValueError(f"Independent Whisper observation failed for {key}")
        ends, history, scores = stock_scores(row, stock[key], args.stock.parent, tokenizer, model, projection)
        labels, gaps, _ = clock_labels(ends, words(row["annotation"]), align[key], asr[key])
        chosen = action_indices(quiet_positions(history), scores, model["threshold"])
        for index in chosen:
            actions.append({"case": key, "category": str(labels[index]), "word_gap": int(gaps[index]),
                            "cut_sample": int(ends[index]) - HOP // 2})
        parts.append((scores, labels, np.full(len(ends), key), ends, gaps))
        print(f"progress {done}/{len(reviewed)} {key}", flush=True)
    scores, labels, parents, ends, gaps = (np.concatenate(group) for group in zip(*parts, strict=True))
    findings = summarize(scores, model["threshold"], labels, parents, ends, gaps)
    selected_gaps = {(row["case"], row["word_gap"]) for row in actions if row["category"] == "gap"}
    action_counts = {kind: sum(row["category"] == kind for row in actions) for kind in ("gap", "speech", "uncertain", "edge")}
    speech = findings["categories"]["speech"]
    nonpause = [record for kind, record in findings["categories"].items() if kind != "gap"]
    required = ceil(lock["minimum_detection_recall"] * coverage["placement_coverage"]["total"])
    gates = {"coverage": coverage["passes_support_gate"], "detected_sites": len(selected_gaps) >= required,
             "protected_frames": speech["actions"] <= speech["frames"] * lock["protected_frame_limit"],
             "nonpause_frames": sum(row["actions"] for row in nonpause) <=
             sum(row["frames"] for row in nonpause) * lock["total_nonpause_frame_limit"],
             "protected_word_insertions": action_counts["speech"] <= lock["maximum_insertions_on_protected_words"]}
    write_json(args.out, {"scope": "Frozen independent pause decisions on original PCM",
                          "lock_sha256": args.lock_sha256, "coverage_sha256": args.coverage_sha256,
                          "cases": len(reviewed), "quiet_sites": coverage["placement_coverage"]["total"],
                          "detected_sites": len(selected_gaps), "required_sites": required, "checks": gates,
                          "placement_qualified": all(gates.values()), "frames": findings,
                          "proposed_actions": actions, "action_counts": action_counts})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    for action, handler, sources in (
        ("freeze", freeze, ("fit", "registration")),
        ("score", score, ("fit", "registration", "stock", "ctc", "whisper-plan", "whisper", "lock", "coverage")),
    ):
        command = commands.add_parser(action)
        for source in sources:
            command.add_argument(f"--{source}", type=Path, required=True)
            command.add_argument(f"--{source}-sha256", required=True)
        command.add_argument("--out", type=Path, required=True)
        if action == "score":
            command.set_defaults(split="holdout")
            for name in ("source", "voice"):
                command.add_argument(f"--{name}-sha256", required=True)
            command.add_argument("--tokenizer", type=Path, required=True)
        command.set_defaults(handler=handler)
    args = cli.parse_args()
    args.handler(args)
