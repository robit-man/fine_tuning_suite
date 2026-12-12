"""Freeze and audit naturally phrased native pause-placement panels."""

from argparse import ArgumentParser
from collections import Counter
from math import ceil
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer

from audit_native_training_clock import fractional_clock
from audit_opening_breath import digest, read_pinned, words, write_json
from fit_emitted_pause_boundary import (FEATURES, FUTURE_FEATURES, NONPAUSE_LIMIT, PEAK_LIMIT_DB, PROTECTED_LIMIT,
                                        HOP, RATE, RMS_LIMIT_DB, acoustic_features, clock_labels, limit_threshold,
                                        packet_context, read_pcm, summarize)
from prepare_talker_codec_alignment import emitted_codes
from probe_native_cadence_pcm import packet_boundaries
from training_suite.sophon_speech import validate_speech_text
from training_suite.training.sophon_voice.data import transcript_digest
from training_suite.training.sophon_voice.pause_advance import (PREVIOUS_FRAME_RANK, PROJECTION_SEED,
                                                               pause_token_features, previous_frame_projection)


FAMILIES = ("sentence", "clause", "list", "continuous")
SPLIT_COUNTS = {"train": 16, "holdout": 8}
MINIMUM_SITES = {"train": {"total": 60, "sentence": 12, "clause": 8, "list": 8},
                 "holdout": {"total": 24, "sentence": 5, "clause": 4, "list": 4}}
NATIVE_FEATURES = ("elapsed_s", "tokens_remaining", "fraction_remaining", "stall_count", "stop_logit")
TOKEN_OFFSETS = {"left": -1, "current": 0, "right": 1}
LEXICAL_FEATURES = ("starts_word", "word_chars")
BREAK_FEATURES = ("sentence_break", "clause_break")
QUIET_FEATURES = ("quiet_run_s", "quiet_fraction_40ms")
MOTION_FEATURES = ("time_since_cursor_move_s", "native_progress_last_two_steps")
MIN_TRAINING_RECALL = .25
HARD_SPEECH_FRACTION = .02
HARD_SPEECH_NEGATIVE_MASS = .25
ACOUSTIC_PCA_RANK = 16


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


def native_frame_indices(row, ends):
    progress = fractional_clock(row)
    boundaries = np.array([emitted_codes(step) * RATE // 25 for step in range(1, len(progress))])
    at = np.searchsorted(boundaries, ends, side="left")
    if at.max() >= len(boundaries):
        raise ValueError(f"Native frames do not cover PCM for {row['id']}")
    return progress, at


def native_context(row, ends, tokenizer=None):
    progress, at = native_frame_indices(row, ends)
    tokens = len(row["text_alignment"]["token_ids"])
    remaining = np.maximum(0., tokens - progress[at + 1])
    steps = np.asarray(row["advance_dynamics"])
    native = np.column_stack((ends / RATE, remaining, remaining / tokens, steps[at, 6], steps[at, 7]))
    if tokenizer is None:
        return native
    cursor = np.asarray(row["text_alignment"]["pre_step_cursors"])[at]
    text = [tokenizer.decode([token], skip_special_tokens=True) for token in row["text_alignment"]["token_ids"]]
    lexical = np.asarray([pause_token_features(piece)[1:] for piece in text])
    breaks = np.asarray([[any(c in ".?!…" for c in piece) and not any(c.isdigit() for c in piece),
                          any(c in ",;:—" for c in piece)] for piece in text], dtype=float)
    columns = []
    for source in (lexical, breaks):
        for offset in TOKEN_OFFSETS.values():
            position = cursor + offset
            known = (position >= 0) & (position < tokens)
            columns.append(np.where(known[:, None], source[np.clip(position, 0, tokens - 1)], 0.))
    return np.column_stack((native, *columns))


def temporal_context(stock, ends, history):
    quiet = quiet_positions(history)
    indices = np.arange(len(quiet))
    last_loud = np.maximum.accumulate(np.where(quiet, -1, indices))
    cumulative = np.r_[0, np.cumsum(quiet)]
    quiet_fraction = (cumulative[indices + 1] - cumulative[np.maximum(indices - 3, 0)]) / 4
    progress, at = native_frame_indices(stock, ends)
    cursors = np.asarray(stock["text_alignment"]["pre_step_cursors"])
    steps = np.arange(len(cursors))
    changed = np.r_[True, cursors[1:] != cursors[:-1]]
    last_move = np.maximum.accumulate(np.where(changed, steps, 0))[at]
    entered = np.array([emitted_codes(step) * RATE // 25 for step in steps])[last_move]
    return np.column_stack(((indices - last_loud) * HOP / RATE, quiet_fraction,
                            (ends - entered) / RATE, progress[at + 1] - progress[np.maximum(at - 1, 0)]))


def projected_acoustic_context(stock, ends, directory, projection):
    path = directory / f"{stock['id']}.safetensors"
    if digest(path) != stock["latent_sha256"]:
        raise ValueError(f"Acoustic frame artifact changed for {stock['id']}")
    frames = load_file(path)["frames"]
    count = len(stock["text_alignment"]["pre_step_cursors"])
    if (list(frames.shape) != stock["latent_shape"] or frames.shape != (count, projection.shape[0])
            or not np.isfinite(frames).all() or stock["replay_samples"] != emitted_codes(count) * RATE // 25):
        raise ValueError(f"Native frame and emitted sample clocks disagree for {stock['id']}")
    _, at = native_frame_indices(stock, ends)
    state = frames @ projection
    previous = np.vstack((np.zeros(projection.shape[1], dtype=state.dtype), state[:-1]))
    return state[at], previous[at]


def score_fit(features, categories, parents, samples, gaps, active, *, equal_site_weight=False, hard_speech=False,
              acoustic_tail=0):
    train = np.flatnonzero(active)
    true = categories == "gap"
    scores = np.full(len(true), -np.inf)
    model = LogisticRegression(class_weight=None if equal_site_weight or hard_speech else "balanced", max_iter=500)

    def project(index, pca):
        vectors = features[index]
        if pca is None:
            return vectors
        return np.column_stack((vectors[:, :-acoustic_tail], pca.transform(vectors[:, -acoustic_tail:])))

    def learn(index):
        pca = None
        if acoustic_tail:
            # A frame contributes once even when several eligible PCM positions use it.
            states = np.unique(features[index, -acoustic_tail:], axis=0)
            pca = PCA(n_components=ACOUSTIC_PCA_RANK, svd_solver="full").fit(states)
        training = project(index, pca)
        scaler = StandardScaler().fit(training)
        scaled = scaler.transform(training)
        positive = true[index]
        weight = None
        if equal_site_weight:
            sites = list(zip(parents[index[positive]], gaps[index[positive]], strict=True))
            counts = Counter(sites)
            weight = np.full(len(index), len(index) / (2 * (~positive).sum()))
            weight[positive] = [len(index) / (2 * len(counts) * counts[site]) for site in sites]
        if hard_speech:
            # Mine false pause resemblances exclusively from this fitting fold.
            starter = LogisticRegression(class_weight="balanced", max_iter=500).fit(scaled, positive)
            speech = np.flatnonzero(categories[index] == "speech")
            count = ceil(HARD_SPEECH_FRACTION * len(speech))
            if not count:
                raise ValueError("Protected speech training requires speech positions in every fitting fold")
            order = np.argsort(starter.decision_function(scaled[speech]), kind="stable")
            hard = speech[order[-count:]]
            negative_mass = len(index) / 2.
            weight = np.full(len(index), negative_mass * (1 - HARD_SPEECH_NEGATIVE_MASS) / (~positive).sum())
            weight[positive] = negative_mass / positive.sum()
            weight[hard] += negative_mass * HARD_SPEECH_NEGATIVE_MASS / count
        model.fit(scaled, positive, sample_weight=weight)
        return scaler, pca

    for left, right in GroupKFold(n_splits=4).split(train, groups=parents[train]):
        checking = train[right]
        scaler, pca = learn(train[left])
        scores[checking] = model.decision_function(scaler.transform(project(checking, pca)))
    protected = categories == "speech"
    threshold = float(max(limit_threshold(scores, protected, PROTECTED_LIMIT),
                          limit_threshold(scores, ~true, NONPAUSE_LIMIT)))
    result = summarize(scores, threshold, categories, parents, samples, gaps)
    scaler, pca = learn(train)
    projection = ({"acoustic_pca": {"mean": pca.mean_.tolist(), "components": pca.components_.tolist()}}
                  if pca is not None else {})
    return {"oof": result, "threshold": threshold if np.isfinite(threshold) else None,
            "coefficients": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
            "feature_mean": scaler.mean_.tolist(), "feature_scale": scaler.scale_.tolist(), **projection}


def fit(args):
    if args.split != "train":
        raise ValueError("Fit only the frozen training scripts")
    _, stock, reviewed, asr, align = bound_clocks(args)
    admission = read_pinned(args.coverage, args.coverage_sha256)
    if (not admission["passes_support_gate"] or admission["split"] != "train"
            or any(admission[name + "_sha256"] != getattr(args, name + "_sha256")
                   for name in ("registration", "stock", "source", "ctc", "whisper"))):
        raise ValueError("Training requires passing coverage on exactly these native receipts")
    tokenizer = None
    if args.tokenizer:
        audit = read_pinned(args.audit, args.audit_sha256)
        source = read_pinned(args.stock.with_name("source.json"), args.source_sha256)
        if (source["audit_sha256"] != args.audit_sha256 or
                audit["assets"]["talker220/tokenizer.json"]["sha256"] != args.tokenizer_sha256 or
                digest(args.tokenizer) != args.tokenizer_sha256):
            raise ValueError("Token features require the original Talker tokenizer and verified source audit")
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
    parts, acoustic_parts = [], []
    projection = (previous_frame_projection(next(iter(stock.values()))["latent_shape"][-1])
                  if args.acoustic_state else None)
    for done, row in enumerate(reviewed, 1):
        key = row["parent"]
        if asr[key]["status"] != "scored":
            raise ValueError(f"Missing second-clock labels for {key}")
        ends, history, following, labels, gaps, _ = case_features(row, stock[key], asr[key], align[key])
        audio = np.column_stack((history, following))
        active = quiet_positions(history) & np.isfinite(following).all(axis=1)
        tempo = temporal_context(stock[key], ends, history) if args.temporal_context else np.empty((len(ends), 0))
        parts.append((audio, native_context(stock[key], ends, tokenizer), tempo, labels, np.full(len(ends), key),
                      ends, gaps, active))
        if projection is not None:
            acoustic_parts.append(projected_acoustic_context(stock[key], ends, args.stock.parent, projection))
        print(f"progress {done}/{len(reviewed)} {key}", flush=True)
    audio, native, tempo, categories, parents, samples, gaps, active = (
        np.concatenate(group) for group in zip(*parts, strict=True)
    )
    results = {}
    base_features = (*FEATURES, *FUTURE_FEATURES)
    paired = np.column_stack((audio, native))
    compared = {"packet_audio": (audio, base_features),
                "packet_audio_and_native_clock": (paired[:, :len(base_features) + len(NATIVE_FEATURES)],
                                                  (*base_features, *NATIVE_FEATURES))}
    if tokenizer is not None:
        lexical = tuple(f"{side}_{feature}" for side in TOKEN_OFFSETS for feature in LEXICAL_FEATURES)
        boundaries = tuple(f"{side}_{feature}" for side in TOKEN_OFFSETS for feature in BREAK_FEATURES)
        shared = (*base_features, *NATIVE_FEATURES, *lexical)
        compared["packet_audio_and_lexical"] = (paired[:, :len(shared)], shared)
        compared["packet_audio_and_break_cues"] = (paired, (*shared, *boundaries))
        # Allow an acoustic measurement to carry a different effect near punctuation.
        punctuation = np.max(paired[:, -len(boundaries):], axis=1)
        interactions = ("rms", "relative_rms", "following_rms_rise")
        products = audio[:, [base_features.index(name) for name in interactions]] * punctuation[:, None]
        compared["packet_audio_and_break_interactions"] = (
            np.column_stack((paired, products)),
            (*shared, *boundaries, *(f"break_times_{name}" for name in interactions)),
        )
        if args.temporal_context:
            lexical_base = compared["packet_audio_and_lexical"][0]
            compared["lexical_and_quiet_duration"] = (
                np.column_stack((lexical_base, tempo[:, :len(QUIET_FEATURES)])), (*shared, *QUIET_FEATURES),
            )
            compared["lexical_with_quiet_and_motion"] = (
                np.column_stack((lexical_base, tempo)), (*shared, *QUIET_FEATURES, *MOTION_FEATURES),
            )
            compared["lexical_with_quiet_and_motion_equal_sites"] = compared["lexical_with_quiet_and_motion"]
        if args.protected_speech_training:
            compared["lexical_weighted_protected_speech"] = compared["packet_audio_and_lexical"]
            compared["temporal_weighted_protected_speech"] = compared["lexical_with_quiet_and_motion"]
    compact = "temporal_and_compact_acoustic_state"
    compact_tail = 0
    if acoustic_parts:
        current, previous = (np.concatenate(group) for group in zip(*acoustic_parts, strict=True))
        baseline, baseline_names = compared["lexical_with_quiet_and_motion"]
        for moment, values in (("current", current), ("previous", previous), ("change", current - previous)):
            compared[f"temporal_and_{moment}_acoustic_state"] = (
                np.column_stack((baseline, values)),
                (*baseline_names, *(f"frame_{moment}_{i:02d}" for i in range(values.shape[1]))),
            )
        compact_tail = current.shape[1] + previous.shape[1]
        compared[compact] = (np.column_stack((baseline, current, previous)),
                             (*baseline_names, *(f"frame_pca_{i:02d}" for i in range(ACOUSTIC_PCA_RANK))))
    for name, (features, labels) in compared.items():
        equal_sites = name == "lexical_with_quiet_and_motion_equal_sites"
        hard_speech = name.endswith("_weighted_protected_speech")
        results[name] = {"features": labels, **score_fit(features, categories, parents, samples, gaps, active,
                                                       equal_site_weight=equal_sites, hard_speech=hard_speech,
                                                       acoustic_tail=compact_tail if name == compact else 0)}
    required = ceil(MIN_TRAINING_RECALL * admission["placement_coverage"]["total"])
    selected = max(results, key=lambda name: (results[name]["oof"]["detected_gaps"],
                                               -results[name]["oof"]["categories"]["speech"]["actions"]))
    if results[selected]["oof"]["detected_gaps"] < required:
        selected = None
    provenance = {"tokenizer_sha256": args.tokenizer_sha256, "audit_sha256": args.audit_sha256} if tokenizer else {}
    if args.protected_speech_training:
        provenance["protected_speech_training"] = {"hard_fraction": HARD_SPEECH_FRACTION,
                                                   "negative_mass": HARD_SPEECH_NEGATIVE_MASS}
    if acoustic_parts:
        provenance["acoustic_state"] = {"projection_seed": PROJECTION_SEED, "projection_rank": PREVIOUS_FRAME_RANK,
                                        "pca_rank": ACOUSTIC_PCA_RANK,
                                        "clock": "first native frame whose emitted samples cover the position"}
    write_json(args.out, {"scope": "Training-only grouped acoustic fit with no qualification audio",
                          "registration_sha256": args.registration_sha256, "coverage_sha256": args.coverage_sha256,
                          "source_sha256": digest(Path(__file__)), "protected_frame_limit": PROTECTED_LIMIT,
                          "total_nonpause_frame_limit": NONPAUSE_LIMIT, "minimum_oof_detections": required,
                          "usable_training_sites": admission["placement_coverage"]["total"],
                          "results": results, "selected": selected, **provenance})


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
        if name == "fit":
            for asset in ("tokenizer", "audit"):
                command.add_argument(f"--{asset}", type=Path)
                command.add_argument(f"--{asset}-sha256")
            command.add_argument("--temporal-context", action="store_true")
            command.add_argument("--protected-speech-training", action="store_true")
            command.add_argument("--acoustic-state", action="store_true")
        command.set_defaults(handler=handler)
    parsed = cli.parse_args()
    if parsed.handler is fit:
        supplied = (parsed.tokenizer, parsed.tokenizer_sha256, parsed.audit, parsed.audit_sha256)
        if (parsed.protected_speech_training or parsed.acoustic_state) and not parsed.temporal_context:
            cli.error("Protected speech training and acoustic state comparisons require temporal context")
        if (any(supplied) or parsed.temporal_context) and not all(supplied):
            cli.error("Token cues require the tokenizer and audit digest pairs")
    parsed.handler(parsed)
