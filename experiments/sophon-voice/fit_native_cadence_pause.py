"""Predict human-aligned pause frames from the original Talker's pre-step state."""

from argparse import ArgumentParser
from collections import Counter
from math import log1p
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from tokenizers import Tokenizer

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_cadence_targets import MIN_POSTERIOR
from prepare_talker_codec_alignment import emitted_codes


SECONDS_PER_CODE = .040
BOUNDARY_PAD = .020
PAUSE_CUE = frozenset(",.?!;:—…")
PREVIOUS_FRAME_RANK = 96
PROJECTION_SEED = 20261211


def previous_frame_projection(width):
    random = np.random.default_rng(PROJECTION_SEED)
    return random.standard_normal((width, PREVIOUS_FRAME_RANK), dtype=np.float32) / np.float32(width ** .5)


def labeled_contexts(cursors, token_ids, code_count, spans, tokenizer, cache, previous_frame, timing_features=None):
    lexical = [(span["start_s"] + BOUNDARY_PAD, span["end_s"] - BOUNDARY_PAD) for span in spans.values()]
    pauses = [(span["end_s"] + BOUNDARY_PAD, spans[index + 1]["start_s"] - BOUNDARY_PAD)
              for index, span in spans.items() if index + 1 in spans]
    previous, dwell = -1, 0
    for frame, cursor in enumerate(cursors):
        dwell = dwell + 1 if cursor == previous else 0
        prior, previous = previous, cursor
        left, right = (min(emitted_codes(n), code_count) * SECONDS_PER_CODE for n in (frame, frame + 1))
        center = (left + right) / 2
        gap = any(start <= center <= stop for start, stop in pauses)
        spoken = any(start <= center <= stop for start, stop in lexical)
        if gap == spoken or cursor >= len(token_ids) - 1 or right <= left:
            continue
        tid = token_ids[cursor]
        if tid not in cache:
            token = tokenizer.decode([tid], skip_special_tokens=False)
            cache[tid] = (float(bool(PAUSE_CUE.intersection(token))), float(token.startswith(" ")), log1p(len(token.strip())))
        punctuation, starts_word, token_length = cache[tid]
        row = {"punctuation": punctuation, "starts_word": starts_word, "word_chars": token_length,
               "position": log1p(cursor), "dwell": log1p(dwell), "frame": log1p(frame),
               "previous_advance": float(max(0, cursor - prior))}
        if previous_frame is not None:
            row.update({f"previous_frame_{axis:02d}": float(value) for axis, value in enumerate(previous_frame[frame])})
        if timing_features is not None:
            row.update(timing_features[frame])
        yield row, gap


def observations(targets, registration, anchors, tokenizer_path, frames_directory=None):
    cache = {}
    tok = Tokenizer.from_file(str(tokenizer_path))
    pairs = {row["directed"]: row for row in anchors["qualified"]}
    script = {}
    for cohort, keys in registration["groups"].items():
        for name in keys:
            script[name] = cohort, registration["links"][name]["text_sha256"]
    groups = {cohort: {identity for kind, identity in script.values() if kind == cohort} for cohort in registration["groups"]}
    if groups["train"] & groups["validation"]:
        raise ValueError("Pause labels cross the frozen script split")
    features, flags, scripts, cohorts, omitted = [], [], [], [], Counter()
    projector = None
    for entry in targets["rows"]:
        pair = entry["pair"]
        cohort, identity = script[pair["id"]]
        source = pairs[pair["human_recording"]]
        if source["text_sha256"] != identity or source["split"] != "train":
            raise ValueError(f"Native pause supervision changed source for {pair['id']}")
        spans = {row["word_index"]: row["human_directed"] for row in source["anchors"]
                 if row["human_directed"]["posterior_mean"] >= MIN_POSTERIOR}
        clock = pair["text_alignment"]
        cursors = clock["training_target_cursors"]
        previous_frame = None
        if frames_directory is not None:
            path = frames_directory / f"{pair['id']}.safetensors"
            if (path.name != entry["fitted_file"] or digest(path) != entry["fitted_sha256"]
                    or path.parent != frames_directory):
                raise ValueError(f"Previous-frame state detached from its target: {pair['id']}")
            frames = load_file(path)["frames"].astype(np.float32, copy=False)
            if frames.ndim != 2 or len(frames) != len(cursors) or not np.isfinite(frames).all():
                raise ValueError("Invalid previous native speech frames")
            if projector is None:
                projector = previous_frame_projection(frames.shape[-1])
            previous_frame = np.vstack((np.zeros(PREVIOUS_FRAME_RANK, dtype=np.float32), frames[:-1] @ projector))
        contexts = list(labeled_contexts(cursors, clock["token_ids"], pair["target_codes"], spans, tok, cache, previous_frame))
        omitted[cohort] += len(cursors) - len(contexts)
        for row, gap in contexts:
            features.append(row)
            flags.append(gap)
            scripts.append(identity)
            cohorts.append(cohort)
    return features, np.asarray(flags), np.asarray(scripts), np.asarray(cohorts), omitted


def fit_model(features, labels, train):
    vectorizer = DictVectorizer(sparse=False)
    x = vectorizer.fit_transform([features[i] for i in train])
    model = LogisticRegression(C=1., class_weight="balanced").fit(x, labels[train])
    return vectorizer, model


def evaluate(labels, probabilities, threshold):
    decisions = probabilities >= threshold
    return {"frames": len(labels), "pauses": int(labels.sum()), "speech": int((~labels).sum()),
            "correct_pause": int((decisions & labels).sum()), "false_pause": int((decisions & ~labels).sum()),
            "roc_auc": float(roc_auc_score(labels, probabilities)),
            "average_precision": float(average_precision_score(labels, probabilities))}


def run(args):
    reg = read_pinned(args.registration, args.registration_sha256)
    targets = read_pinned(args.targets, args.targets_sha256)
    aligned = read_pinned(args.anchors, reg["aligned_training_sha256"])
    if digest(args.tokenizer) != args.tokenizer_sha256 or targets["pairs_sha256"] != reg["pairs_sha256"]:
        raise ValueError("Pause timing inputs changed their original registration")
    frames_directory = args.targets.parent if args.previous_frame else None
    x, labels, scripts, splits, omitted = observations(targets, reg, aligned, args.tokenizer, frames_directory)
    train, held = (np.flatnonzero(splits == name) for name in ("train", "validation"))
    oof = np.zeros(len(train))
    for indices, check in GroupKFold(n_splits=4).split(train, groups=scripts[train]):
        encoder, model = fit_model(x, labels, train[indices])
        oof[check] = model.predict_proba(encoder.transform([x[i] for i in train[check]]))[:, 1]
    # Freeze the threshold on training-fold predictions at no more than 10% false pauses.
    threshold = float(np.nextafter(np.quantile(oof[~labels[train]], .90, method="higher"), np.inf))
    encoder, model = fit_model(x, labels, train)
    result = model.predict_proba(encoder.transform([x[i] for i in held]))[:, 1]
    write_json(args.out, {"scope": "Pause prediction on human-aligned teacher states, using pre-step text and cursor features.",
                          "source_sha256": digest(Path(__file__)), "targets_sha256": args.targets_sha256,
                          "registration_sha256": args.registration_sha256, "tokenizer_sha256": args.tokenizer_sha256,
                          "previous_frame_projection": ({"rank": PREVIOUS_FRAME_RANK, "seed": PROJECTION_SEED}
                                                        if args.previous_frame else None),
                          "boundary_pad_seconds": BOUNDARY_PAD, "omitted_frames": omitted, "threshold": threshold,
                          "features": encoder.get_feature_names_out().tolist(), "coefficients": model.coef_[0].tolist(),
                          "intercept": float(model.intercept_[0]), "training_oof": evaluate(labels[train], oof, threshold),
                          "optimizer_validation": evaluate(labels[held], result, threshold)})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("registration", "targets", "tokenizer"):
        cli.add_argument(f"--{name}", type=Path, required=True)
        cli.add_argument(f"--{name}-sha256", required=True)
    for name in ("anchors", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--previous-frame", action="store_true",
                     help="also use a fixed projection of the immediately preceding native speech frame")
    run(cli.parse_args())
