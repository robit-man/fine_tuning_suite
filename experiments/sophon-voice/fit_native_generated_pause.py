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
from prepare_talker_word_alignment import anchors_on_reference
from probe_native_cadence import RATE
from training_suite.sophon_speech import MARKUP


def observations(registration, capture, clocks, folder, tokenizer):
    features, labels, scripts, cohorts = [], [], [], []
    sources, inventory, cache = {}, {}, {}
    omissions = Counter()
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
        contexts = list(labeled_contexts(cursors, clock["token_ids"], codes, spans, tokenizer, cache, previous, state))
        omissions[cohort] += len(cursors) - len(contexts)
        for vector, gap in contexts:
            features.append(vector)
            labels.append(gap)
            scripts.append(script)
            cohorts.append(cohort)
        print(f"progress {done}/{len(sources)} {source}", flush=True)
    counts = Counter(cohort for cohort, _ in sources.values())
    return features, np.asarray(labels), np.asarray(scripts), np.asarray(cohorts), counts, omissions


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


def run(args):
    reg = read_pinned(args.registration, args.registration_sha256)
    checks = read_pinned(args.clock, args.clock_sha256)
    path = Path(checks["trace_summary_file"])
    capture = read_pinned(path, checks["trace_summary_sha256"])
    recognition = read_pinned(args.ctc, args.ctc_sha256)
    if not checks["compatible"] or digest(args.tokenizer) != args.tokenizer_sha256:
        raise ValueError("Generated pause training requires verified native timing and tokenizer")
    features, labels, scripts, cohorts, counts, omissions = observations(
        reg, {row["id"]: row for row in capture["rows"]}, {row["parent"]: row for row in recognition["rows"]},
        path.parent, Tokenizer.from_file(str(args.tokenizer)))
    ending_features = {"fractional_progress", "native_stall", "last_fractional_step", "last_stop_logit"}
    previous_only = [{key: value for key, value in row.items() if key not in ending_features} for row in features]
    cursor_only = [{key: value for key, value in row.items() if not key.startswith("previous_frame_")}
                   for row in previous_only]
    results = {name: fit_ablation(vectors, labels, scripts, cohorts) for name, vectors in
               (("cursor", cursor_only), ("previous_frame", previous_only), ("fractional", features))}
    write_json(args.out, {"scope": "Causal pre-step states on original generated training speech. Native pause labels use frozen independent CTC boundaries.",
                          "source_sha256": digest(Path(__file__)), "registration_sha256": args.registration_sha256,
                          "clock_sha256": args.clock_sha256, "ctc_sha256": args.ctc_sha256,
                          "tokenizer_sha256": args.tokenizer_sha256, "script_counts": counts,
                          "omitted_frames": omissions, "boundary_pad_seconds": BOUNDARY_PAD,
                          "previous_frame_projection": {"rank": PREVIOUS_FRAME_RANK, "seed": PROJECTION_SEED}, "models": results})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("registration", "clock", "ctc", "tokenizer"):
        cli.add_argument(f"--{name}", type=Path, required=True)
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
