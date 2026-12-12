"""Train pause recognition on original generated Talker states and matched CTC word offsets."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from sklearn.model_selection import GroupKFold
from tokenizers import Tokenizer

from audit_native_training_clock import fractional_clock
from audit_opening_breath import digest, read_pinned, words, write_json
from fit_native_cadence_pause import (BOUNDARY_PAD, PREVIOUS_FRAME_RANK, PROJECTION_SEED, SECONDS_PER_CODE,
                                     evaluate, fit_model, labeled_contexts, previous_frame_projection)
from prepare_talker_codec_alignment import emitted_codes
from prepare_talker_word_alignment import anchors_on_reference
from probe_native_cadence import RATE
from training_suite.sophon_speech import MARKUP
from training_suite.training.sophon_voice.pause_advance import TOKEN_FEATURES, pause_token_features


FRACTIONAL_FEATURES = {"fractional_progress", "native_stall", "last_fractional_step", "last_stop_logit"}


def add_context(states, cursors, tokens, previous, tokenizer):
    neighborhood = [pause_token_features(tokenizer.decode([token], skip_special_tokens=False)) for token in tokens]
    for i, (row, cursor) in enumerate(zip(states, cursors, strict=True)):
        row["frame_index"] = i
        for prefix, index in (("left", max(0, cursor - 1)), ("right", min(len(tokens) - 1, cursor + 1))):
            row.update({f"{prefix}_{field}": value for field, value in zip(TOKEN_FEATURES, neighborhood[index], strict=True)})
        earlier = previous[i - 1] if i else previous[i]
        row.update({f"frame_delta_{axis:02d}": float(value) for axis, value in enumerate(previous[i] - earlier)})


def observations(registration, capture, clocks, folder, tokenizer, whisper=None):
    features, labels, scripts, cohorts = [], [], [], []
    sources, inventory, cache = {}, {}, {}
    omissions = Counter()
    protected = []
    projector = None
    for name, keys in registration["groups"].items():
        for key in keys:
            link = registration["links"][key]
            source = link["native_reference"]
            identity = name, link["text_sha256"]
            if (source in sources and sources[source] != identity) or (identity[1] in inventory and inventory[identity[1]] != source):
                raise ValueError("Generated pause supervision crosses the frozen script split")
            sources[source] = identity
            inventory[identity[1]] = source
    if not sources.keys() <= capture.keys() or not sources.keys() <= clocks.keys():
        raise ValueError("Original generated pause labels omit a registered training or optimizer script")

    for done, (source, (cohort, script)) in enumerate(sources.items(), 1):
        row, offsets = capture[source], clocks[source]
        tensor = folder / f"{source}.safetensors"
        if not row["native_replay_exact"] or offsets["hash"] != row["waveform_sha256"] or digest(tensor) != row["latent_sha256"]:
            raise ValueError(f"Generated pause features are detached from the original waveform: {source}")
        frames = load_file(tensor)["frames"].astype(np.float32, copy=False)
        codes, remainder = divmod(row["replay_samples"], round(SECONDS_PER_CODE * RATE))
        clock = row["text_alignment"]
        cursors = clock["pre_step_cursors"]
        if remainder or len(frames) != len(cursors):
            raise ValueError(f"Original pause evidence has a changed acoustic clock: {source}")
        if projector is None:
            projector = previous_frame_projection(frames.shape[-1])
        previous = np.vstack((np.zeros(PREVIOUS_FRAME_RANK, dtype=np.float32), frames[:-1] @ projector))
        progress = fractional_clock(row)
        steps = np.asarray(row["advance_dynamics"][:len(cursors)])
        state = [{"fractional_progress": float(progress[i] % 1.), "native_stall": float(steps[i, 3]),
                  "last_fractional_step": float(progress[i] - progress[i - 1]) if i else 0.,
                  "last_stop_logit": float(steps[i - 1, 7]) if i else 0.}
                 for i in range(len(cursors))]
        spans = anchors_on_reference(words(MARKUP.sub("", row["tagged_text"])), offsets)
        whisper_speech = []
        if whisper is not None:
            reading = whisper[source]
            if reading["waveform_sha256"] != row["waveform_sha256"]:
                raise ValueError(f"Pause boundary protection received different Whisper audio for {source}")
            reference = words(MARKUP.sub("", row["tagged_text"]))
            alignment = anchors_on_reference(reference, {"word_spans": [
                {**span, "word": token, "posterior_mean": 1.} for span in reading["words"] for token in words(span["word"])]})
            whisper_speech = [(span["start_s"] + BOUNDARY_PAD, span["end_s"] - BOUNDARY_PAD) for span in alignment.values()]
            add_context(state, cursors, clock["token_ids"], previous, tokenizer)
        contexts = list(labeled_contexts(cursors, clock["token_ids"], codes, spans, tokenizer, cache, previous, state,
                                         include_uncertain=whisper is not None))
        omissions[cohort] += len(cursors) - len(contexts)
        for vector, gap in contexts:
            if whisper is not None:
                step = vector.pop("frame_index")
                left, right = (min(emitted_codes(n), codes) * SECONDS_PER_CODE for n in (step, step + 1))
                center = (left + right) / 2
                protected.append(any(start <= center <= end for start, end in whisper_speech))
            features.append(vector)
            labels.append(-1 if gap is None else int(gap))
            scripts.append(script)
            cohorts.append(cohort)
        print(f"progress {done}/{len(sources)} {source}", flush=True)
    counts = Counter(cohort for cohort, _ in sources.values())
    return features, np.asarray(labels), np.asarray(scripts), np.asarray(cohorts), counts, omissions, np.asarray(protected, dtype=bool)


def fit_ablation(features, labels, scripts, cohorts):
    train, held = (np.flatnonzero(cohorts == name) for name in ("train", "validation"))
    oof = np.zeros(len(train))
    for fitting, checking in GroupKFold(n_splits=4).split(train, groups=scripts[train]):
        encoder, model = fit_model(features, labels, train[fitting])
        oof[checking] = model.predict_proba(encoder.transform([features[i] for i in train[checking]]))[:, 1]
    threshold = float(np.nextafter(np.quantile(oof[~labels[train]], .90, method="higher"), np.inf))
    encoder, model = fit_model(features, labels, train)
    result = model.predict_proba(encoder.transform([features[i] for i in held]))[:, 1]
    return {"threshold": threshold, "features": encoder.get_feature_names_out().tolist(),
            "coefficients": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
            "training_oof": evaluate(labels[train], oof, threshold), "optimizer_validation": evaluate(labels[held], result, threshold)}


def context_metrics(labels, protected, probabilities, threshold):
    decision = probabilities >= threshold
    certain = labels >= 0
    unsafe = (labels == 0) | protected
    uncertain = (labels < 0) & ~protected
    return {**evaluate(labels[certain] == 1, probabilities[certain], threshold),
            "protected_frames": int(unsafe.sum()), "protected_actions": int((decision & unsafe).sum()),
            "uncertain_frames": int(uncertain.sum()), "uncertain_actions": int((decision & uncertain).sum()),
            "eligible_pause_frames": int(((labels == 1) & ~protected).sum()),
            "eligible_pauses_detected": int((decision & (labels == 1) & ~protected).sum())}


def fit_context(features, labels, scripts, cohorts, protected, *, boundary_aware=False):
    train, held = (np.flatnonzero(cohorts == name) for name in ("train", "validation"))
    fitting_labels = (labels == 1) & ~protected if boundary_aware else labels == 1
    use = np.ones(len(labels), dtype=bool) if boundary_aware else labels >= 0
    confident = train[labels[train] >= 0]
    oof = np.full(len(train), np.nan)
    # Preserve the original CTC-labelled script folds, then add the remaining
    # frames from each fold's scripts to the corresponding safety comparison.
    for _, checking in GroupKFold(n_splits=4).split(confident, groups=scripts[confident]):
        validation_rows = np.isin(scripts[train], scripts[confident[checking]])
        encoder, model = fit_model(features, fitting_labels, train[~validation_rows & use[train]])
        oof[validation_rows] = model.predict_proba(encoder.transform([features[i] for i in train[validation_rows]]))[:, 1]
    if not np.isfinite(oof).all():
        raise ValueError("Pause contexts include a training script without a registered CTC fold")
    speech = labels[train] == 0
    threshold = float(np.nextafter(np.quantile(oof[speech], .90, method="higher"), np.inf))
    protected_threshold = max(threshold, float(np.nextafter(np.quantile(oof[speech | protected[train]], .90,
                                                                          method="higher"), np.inf)))
    encoder, model = fit_model(features, fitting_labels, train[use[train]])
    result = model.predict_proba(encoder.transform([features[i] for i in held]))[:, 1]
    return {"threshold": threshold, "features": encoder.get_feature_names_out().tolist(),
            "coefficients": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
            "training_oof": context_metrics(labels[train], protected[train], oof, threshold),
            "optimizer_validation": context_metrics(labels[held], protected[held], result, threshold),
            "protected_threshold": protected_threshold,
            "protected_training_oof": context_metrics(labels[train], protected[train], oof, protected_threshold),
            "protected_optimizer_validation": context_metrics(labels[held], protected[held], result, protected_threshold)}


def run(args):
    reg = read_pinned(args.registration, args.registration_sha256)
    checks = read_pinned(args.clock, args.clock_sha256)
    path = Path(checks["trace_summary_file"])
    capture = read_pinned(path, checks["trace_summary_sha256"])
    recognition = read_pinned(args.ctc, args.ctc_sha256)
    if not checks["compatible"] or digest(args.tokenizer) != args.tokenizer_sha256:
        raise ValueError("Generated pause training requires verified native timing and tokenizer")
    whisper = None
    if args.whisper:
        source = read_pinned(args.whisper, args.whisper_sha256)
        if source["voice_sha256"] != checks["voice_sha256"]:
            raise ValueError("Pause boundary protection needs the original baked voice")
        whisper = {row["id"]: row for row in source["rows"] if row["role"] == "ordinary"}
    features, labels, scripts, cohorts, counts, omissions, protected = observations(
        reg, {row["id"]: row for row in capture["rows"]}, {row["parent"]: row for row in recognition["rows"]},
        path.parent, Tokenizer.from_file(str(args.tokenizer)), whisper)
    if whisper is None:
        previous_only = [{key: value for key, value in row.items() if key not in FRACTIONAL_FEATURES} for row in features]
        cursor_only = [{key: value for key, value in row.items() if not key.startswith("previous_frame_")}
                       for row in previous_only]
        results = {name: fit_ablation(vectors, labels.astype(bool), scripts, cohorts) for name, vectors in
                   (("cursor", cursor_only), ("previous_frame", previous_only), ("fractional", features))}
        selected = None
    else:
        candidates = {"previous_frame": (), "audio_history": ("frame_delta_",), "text_context": ("left_", "right_"),
                      "audio_text_context": ("frame_delta_", "left_", "right_"),
                      "boundary_context": ("frame_delta_", "left_", "right_")}
        extra = ("frame_delta_", "left_", "right_")
        results = {}
        for name, allowed in candidates.items():
            vectors = [{key: value for key, value in row.items() if key not in FRACTIONAL_FEATURES
                        and (not key.startswith(extra) or key.startswith(allowed))} for row in features]
            results[name] = fit_context(vectors, labels, scripts, cohorts, protected, boundary_aware=name == "boundary_context")
        def priority(name):
            row = results[name]["protected_training_oof"]
            return -row["eligible_pauses_detected"], row["protected_actions"], row["uncertain_actions"]
        selected = min(results, key=priority)
    write_json(args.out, {"scope": "Causal pre-step states on original generated training speech. Native pause labels use frozen independent CTC boundaries.",
                          "source_sha256": digest(Path(__file__)), "registration_sha256": args.registration_sha256,
                          "clock_sha256": args.clock_sha256, "ctc_sha256": args.ctc_sha256,
                          "tokenizer_sha256": args.tokenizer_sha256, "script_counts": counts,
                          "omitted_frames": omissions, "boundary_pad_seconds": BOUNDARY_PAD,
                          "previous_frame_projection": {"rank": PREVIOUS_FRAME_RANK, "seed": PROJECTION_SEED},
                          "whisper_sha256": args.whisper_sha256, "selected_on_training_folds": selected, "models": results})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("registration", "clock", "ctc", "tokenizer"):
        cli.add_argument(f"--{name}", type=Path, required=True)
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--whisper", type=Path, help="Original stock clocks for speech protection and context comparison")
    cli.add_argument("--whisper-sha256")
    args = cli.parse_args()
    if bool(args.whisper) != bool(args.whisper_sha256):
        cli.error("Whisper boundaries and their digest must be supplied together")
    run(args)
