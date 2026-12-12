"""Freeze and audit naturally phrased native pause-placement panels."""

from argparse import ArgumentParser
from collections import Counter
from math import ceil
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from audit_native_training_clock import fractional_clock
from audit_opening_breath import digest, read_pinned, words, write_json
from fit_emitted_pause_boundary import (FEATURES, FUTURE_FEATURES, NONPAUSE_LIMIT, PEAK_LIMIT_DB, PROTECTED_LIMIT,
                                        RATE, RMS_LIMIT_DB, acoustic_features, clock_labels, limit_threshold,
                                        packet_context, read_pcm, summarize)
from prepare_talker_codec_alignment import emitted_codes
from probe_native_cadence_pcm import packet_boundaries
from training_suite.sophon_speech import validate_speech_text
from training_suite.training.sophon_voice.data import transcript_digest


FAMILIES = ("sentence", "clause", "list", "continuous")
SPLIT_COUNTS = {"train": 16, "holdout": 8}
MINIMUM_SITES = {"train": {"total": 60, "sentence": 12, "clause": 8, "list": 8},
                 "holdout": {"total": 24, "sentence": 5, "clause": 4, "list": 4}}
NATIVE_FEATURES = ("elapsed_s", "tokens_remaining", "fraction_remaining", "stall_count", "stop_logit")
MIN_TRAINING_RECALL = .25


def register(args):
    panel = read_pinned(args.panel, args.panel_sha256)
    if (panel["schema"] != "phosphor-native-pause-support-v1"
            or panel["language"] != "en" or set(panel["families"]) != set(FAMILIES)):
        raise ValueError("The panel must cover the four registered English script families")
    excluded = set()
    receipts = []
    for kind, path, pin in args.exclusion:
        payload = read_pinned(Path(path), pin)
        receipts.append({"kind": kind, "sha256": pin})
        if kind == "prior":
            excluded.update(payload["text_sha256"])
        elif kind == "corpus":
            excluded.update(transcript_digest(row["text_verbatim"]) for row in payload["samples"])
        elif kind == "cases":
            excluded.update(transcript_digest(row["text"]) for row in payload["cases"].values())
        elif kind == "captures":
            excluded.update(transcript_digest(row["tagged_text"]) for row in payload["rows"])
        else:
            raise ValueError(f"Unknown prior panel inventory {kind}")
    rows = {}
    known = set(excluded)
    for family, split_rows in panel["families"].items():
        if {split: len(texts) for split, texts in split_rows.items()} != SPLIT_COUNTS:
            raise ValueError(f"Training and held script counts differ for {family}")
        for split, texts in split_rows.items():
            for index, text in enumerate(texts, 1):
                validate_speech_text(text)
                key = f"pause-{split}-{family}-{index:02d}"
                pin = transcript_digest(text)
                if pin in known or not 18 <= len(words(text)) <= 36:
                    raise ValueError(f"Repeated or out-of-range script {key}")
                known.add(pin)
                rows[key] = {"family": family, "split": split, "text": text, "text_sha256": pin}
    args.out.mkdir(mode=0o700)
    panels = {}
    for split in SPLIT_COUNTS:
        path = args.out / f"{split}.json"
        write_json(path, [[name, "en", row["text"]] for name, row in rows.items() if row["split"] == split])
        panels[split] = digest(path)
    write_json(args.out / "registration.json", {"scope": "Separate authored training and qualification scripts",
              "source_sha256": digest(Path(__file__)), "panel_sha256": args.panel_sha256,
              "exclusions": receipts, "excluded_signatures": len(excluded), "cases": rows, "panels": panels,
              "minimum_usable_consensus_sites": MINIMUM_SITES})


def verified_stock(args):
    cases = read_pinned(args.registration, args.registration_sha256)
    capture = read_pinned(args.stock, args.stock_sha256)
    provenance = read_pinned(args.stock.with_name("source.json"), args.source_sha256)
    rows = {row["id"]: row for row in capture["rows"]}
    selected = {key: row for key, row in cases["cases"].items() if row["split"] == args.split}
    if (provenance["panel_sha256"] != cases["panels"][args.split] or provenance["arm"] != "stock"
            or provenance["training_arm"] != "stock" or provenance["overlay_sha256"] is not None
            or not provenance["advance_trace"] or provenance["sample_rate_hz"] != 24000
            or provenance["voice_sha256"] != args.voice_sha256 or rows.keys() != selected.keys()
            or capture["completed"] != len(selected) or len(rows) != len(capture["rows"])
            or capture["replay_exact"] != len(selected)):
        raise ValueError("Expected the entire frozen split on the original native Talker voice")
    reviewed = []
    for key, case in selected.items():
        stock = rows[key]
        wav = args.stock.parent / f"{key}.wav"
        if (stock["tagged_text"] != case["text"] or stock["language"] != "en"
                or stock["waveform_sha256"] != digest(wav) or stock["replay_sha256"] != stock["waveform_sha256"]
                or not stock["native_replay_exact"]):
            raise ValueError(f"Original text or PCM changed for {key}")
        fractional_clock(stock)
        reviewed.append({"parent": key, "annotation": case["text"], "review_stratum": case["family"],
                         "speaker": "original-talker-clone",
                         "playback": {"file": str(wav.resolve()), "sha256": stock["waveform_sha256"]}})
    return cases, rows, reviewed


def stage_ctc(args):
    _, _, rows = verified_stock(args)
    write_json(args.out, {"scope": "Independent CTC input on frozen original Talker PCM",
                         "registration_sha256": args.registration_sha256, "stock_sha256": args.stock_sha256,
                         "split": args.split, "review": rows})


def stage_whisper(args):
    _, _, rows = verified_stock(args)
    clocks = read_pinned(args.ctc, args.ctc_sha256)
    manifest = read_pinned(args.ctc_plan, args.ctc_plan_sha256)
    if (manifest["review"] != rows or clocks["input_sha256"] != args.ctc_plan_sha256
            or manifest["registration_sha256"] != args.registration_sha256):
        raise ValueError("CTC clock and generation must describe the same frozen cases")
    ctc = {row["parent"]: row for row in clocks["rows"]}
    if ctc.keys() != {row["parent"] for row in rows} or len(ctc) != len(clocks["rows"]):
        raise ValueError("Independent clock failed to retain the whole generated split")
    for row in rows:
        key = row["parent"]
        reading = ctc[key]
        if reading["hash"] != row["playback"]["sha256"] or reading["file"] != row["playback"]["file"]:
            raise ValueError(f"CTC measured different PCM for {key}")
        row.update(path=reading["file"], seconds=reading["seconds"])
    write_json(args.out, {"scope": "Second clock on frozen original Talker PCM", "audio_origin": "Talker",
                         "inputs": {"ctc": args.ctc_sha256}, "registration_sha256": args.registration_sha256,
                         "stock_sha256": args.stock_sha256, "split": args.split, "rows": rows})


def bound_clocks(args):
    registration, stock, reviewed = verified_stock(args)
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    plan = read_pinned(args.whisper_plan, args.whisper_plan_sha256)
    whisper = read_pinned(args.whisper, args.whisper_sha256)
    if (plan["stock_sha256"] != args.stock_sha256 or plan["inputs"]["ctc"] != args.ctc_sha256
            or plan["registration_sha256"] != args.registration_sha256 or plan["split"] != args.split
            or whisper["plan_sha256"] != args.whisper_plan_sha256 or whisper["ctc_sha256"] != args.ctc_sha256):
        raise ValueError("The clocks must refer to the same freeze and split")
    asr, align = ({row["parent"]: row for row in clock["rows"]} for clock in (whisper, ctc))
    if (asr.keys() != stock.keys() or align.keys() != stock.keys()
            or len(asr) != len(whisper["rows"]) or len(align) != len(ctc["rows"])):
        raise ValueError("The readout requires every registered observation")
    for row in reviewed:
        key = row["parent"]
        checksum = row["playback"]["sha256"]
        if asr[key]["sha256"] != checksum or align[key]["hash"] != checksum:
            raise ValueError(f"Pause evidence is detached from the waveform for {key}")
    return registration, stock, reviewed, asr, align


def case_features(row, stock, whisper, ctc):
    pcm = read_pcm(Path(row["playback"]["file"]))
    ends, history = acoustic_features(pcm)
    following = packet_context(pcm, ends, packet_boundaries(stock["native_decoder_batches"], len(pcm)), history[:, 0])
    labels, gap_ids, all_gaps = clock_labels(ends, words(row["annotation"]), ctc, whisper)
    return ends, history, following, labels, gap_ids, all_gaps


def quiet_positions(history):
    return (history[:, 0] <= RMS_LIMIT_DB) & (history[:, 1] <= PEAK_LIMIT_DB)


def coverage(args):
    registration, stock, reviewed, asr, align = bound_clocks(args)
    results = []
    for row in reviewed:
        key = row["parent"]
        if asr[key]["status"] != "scored":
            results.append({"id": key, "family": row["review_stratum"], "status": "asr_failed"})
            continue
        _, history, following, labels, gap_ids, all_gaps = case_features(row, stock[key], asr[key], align[key])
        inside = labels == "gap"
        quiet = inside & quiet_positions(history)
        eligible = quiet & np.isfinite(following).all(axis=1)
        usable = sorted(set(gap_ids[eligible].tolist()))
        results.append({"id": key, "family": row["review_stratum"], "status": "scored", "consensus_gaps": all_gaps,
                        "gaps_with_lattice_points": len(set(gap_ids[inside].tolist())),
                        "gaps_with_quiet_lattice_points": len(set(gap_ids[inside & quiet].tolist())),
                        "usable_gaps": len(usable), "indices_of_following_words": usable,
                        "eligible_quiet_frames": int(eligible.sum()), "frame_counts": dict(Counter(labels.tolist()))})
    supported = {family: sum(row.get("usable_gaps", 0) for row in results if row["family"] == family)
                 for family in FAMILIES}
    supported["total"] = sum(supported.values())
    required = registration["minimum_usable_consensus_sites"][args.split]
    scored = sum(row["status"] == "scored" for row in results)
    passed = scored == len(results) and all(supported[key] >= count for key, count in required.items())
    write_json(args.out, {"scope": "Quiet original PCM placement evidence with no later packet access",
                         "split": args.split, "registration_sha256": args.registration_sha256,
                         "analysis_source_sha256": digest(Path(__file__)),
                         "source_sha256": args.source_sha256, "stock_sha256": args.stock_sha256,
                         "ctc_sha256": args.ctc_sha256, "whisper_sha256": args.whisper_sha256,
                         "placement_coverage": supported, "required": required,
                         "passes_support_gate": passed, "cases": results})


def native_context(row, ends):
    progress = fractional_clock(row)
    boundaries = np.array([emitted_codes(step) * RATE // 25 for step in range(1, len(progress))])
    at = np.searchsorted(boundaries, ends, side="left")
    if at.max() >= len(boundaries):
        raise ValueError(f"Native frames do not cover PCM for {row['id']}")
    tokens = len(row["text_alignment"]["token_ids"])
    remaining = np.maximum(0., tokens - progress[at + 1])
    steps = np.asarray(row["advance_dynamics"])
    return np.column_stack((ends / RATE, remaining, remaining / tokens, steps[at, 6], steps[at, 7]))


def score_fit(features, categories, parents, samples, gaps, active):
    train = np.flatnonzero(active)
    true = categories == "gap"
    scores = np.full(len(true), -np.inf)
    model = LogisticRegression(class_weight="balanced", max_iter=500)

    def learn(index):
        scaler = StandardScaler().fit(features[index])
        model.fit(scaler.transform(features[index]), true[index])
        return scaler

    for left, right in GroupKFold(n_splits=4).split(train, groups=parents[train]):
        checking = train[right]
        scaler = learn(train[left])
        scores[checking] = model.decision_function(scaler.transform(features[checking]))
    protected = categories == "speech"
    threshold = float(max(limit_threshold(scores, protected, PROTECTED_LIMIT),
                          limit_threshold(scores, ~true, NONPAUSE_LIMIT)))
    result = summarize(scores, threshold, categories, parents, samples, gaps)
    scaler = learn(train)
    return {"oof": result, "threshold": threshold if np.isfinite(threshold) else None,
            "coefficients": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
            "feature_mean": scaler.mean_.tolist(), "feature_scale": scaler.scale_.tolist()}


def fit(args):
    if args.split != "train":
        raise ValueError("Fit only the frozen training scripts")
    _, stock, reviewed, asr, align = bound_clocks(args)
    admission = read_pinned(args.coverage, args.coverage_sha256)
    if (not admission["passes_support_gate"] or admission["split"] != "train"
            or any(admission[name + "_sha256"] != getattr(args, name + "_sha256")
                   for name in ("registration", "stock", "source", "ctc", "whisper"))):
        raise ValueError("Training requires passing coverage on exactly these native receipts")
    parts = []
    for done, row in enumerate(reviewed, 1):
        key = row["parent"]
        if asr[key]["status"] != "scored":
            raise ValueError(f"Missing second-clock labels for {key}")
        ends, history, following, labels, gaps, _ = case_features(row, stock[key], asr[key], align[key])
        audio = np.column_stack((history, following))
        active = quiet_positions(history) & np.isfinite(following).all(axis=1)
        parts.append((audio, native_context(stock[key], ends), labels, np.full(len(ends), key), ends, gaps, active))
        print(f"progress {done}/{len(reviewed)} {key}", flush=True)
    audio, native, categories, parents, samples, gaps, active = (np.concatenate(group) for group in zip(*parts, strict=True))
    results = {}
    for name, features, labels in (
        ("packet_audio", audio, (*FEATURES, *FUTURE_FEATURES)),
        ("packet_audio_and_native_clock", np.column_stack((audio, native)), (*FEATURES, *FUTURE_FEATURES, *NATIVE_FEATURES)),
    ):
        results[name] = {"features": labels, **score_fit(features, categories, parents, samples, gaps, active)}
    required = ceil(MIN_TRAINING_RECALL * admission["placement_coverage"]["total"])
    selected = max(results, key=lambda name: (results[name]["oof"]["detected_gaps"],
                                               -results[name]["oof"]["categories"]["speech"]["actions"]))
    if results[selected]["oof"]["detected_gaps"] < required:
        selected = None
    write_json(args.out, {"scope": "Training-only grouped acoustic fit with no qualification audio",
                          "registration_sha256": args.registration_sha256, "coverage_sha256": args.coverage_sha256,
                          "source_sha256": digest(Path(__file__)), "protected_frame_limit": PROTECTED_LIMIT,
                          "total_nonpause_frame_limit": NONPAUSE_LIMIT, "minimum_oof_detections": required,
                          "usable_training_sites": admission["placement_coverage"]["total"],
                          "results": results, "selected": selected})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    for name, handler, inputs in (("register", register, ("panel",)),
                                  ("ctc", stage_ctc, ("registration", "stock")),
                                  ("whisper", stage_whisper, ("registration", "stock", "ctc", "ctc-plan")),
                                  ("coverage", coverage, ("registration", "stock", "ctc", "whisper-plan", "whisper")),
                                  ("fit", fit, ("registration", "stock", "ctc", "whisper-plan", "whisper", "coverage"))):
        command = commands.add_parser(name)
        for source in inputs:
            command.add_argument(f"--{source}", type=Path, required=True)
            command.add_argument(f"--{source}-sha256", required=True)
        command.add_argument("--out", type=Path, required=True)
        if name == "register":
            command.add_argument("--exclusion", action="append", nargs=3, required=True, metavar=("KIND", "FILE", "SHA"))
        else:
            command.add_argument("--split", choices=SPLIT_COUNTS, required=True)
            command.add_argument("--voice-sha256", required=True)
            command.add_argument("--source-sha256", required=True)
        command.set_defaults(handler=handler)
    parsed = cli.parse_args()
    parsed.handler(parsed)
