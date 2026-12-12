"""Predict human-aligned pause frames from the original Talker's pre-step state."""

from argparse import ArgumentParser
from collections import Counter
from math import log1p
from pathlib import Path

import numpy as np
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


def observations(targets, registration, anchors, tokenizer_path):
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
    for entry in targets["rows"]:
        pair = entry["pair"]
        cohort, identity = script[pair["id"]]
        source = pairs[pair["human_recording"]]
        if source["text_sha256"] != identity or source["split"] != "train":
            raise ValueError(f"Native pause supervision changed source for {pair['id']}")
        spans = {row["word_index"]: row["human_directed"] for row in source["anchors"]
                 if row["human_directed"]["posterior_mean"] >= MIN_POSTERIOR}
        lexical = [(span["start_s"] + BOUNDARY_PAD, span["end_s"] - BOUNDARY_PAD) for span in spans.values()]
        pauses = [(span["end_s"] + BOUNDARY_PAD, spans[index + 1]["start_s"] - BOUNDARY_PAD)
                  for index, span in spans.items() if index + 1 in spans]
        clock = pair["text_alignment"]
        cursors = clock["training_target_cursors"]
        previous, dwell = -1, 0
        for frame, cursor in enumerate(cursors):
            dwell = dwell + 1 if cursor == previous else 0
            prior, previous = previous, cursor
            left, right = (min(emitted_codes(n), pair["target_codes"]) * SECONDS_PER_CODE for n in (frame, frame + 1))
            center = (left + right) / 2
            gap = any(start <= center <= stop for start, stop in pauses)
            spoken = any(start <= center <= stop for start, stop in lexical)
            if gap == spoken or cursor >= len(clock["token_ids"]) - 1 or right <= left:
                omitted[cohort] += 1
                continue
            tid = clock["token_ids"][cursor]
            if tid not in cache:
                token = tok.decode([tid], skip_special_tokens=False)
                cache[tid] = (float(bool(PAUSE_CUE.intersection(token))), float(token.startswith(" ")), log1p(len(token.strip())))
            punctuation, starts_word, token_length = cache[tid]
            features.append({"punctuation": punctuation, "starts_word": starts_word, "word_chars": token_length,
                             "position": log1p(cursor), "dwell": log1p(dwell), "frame": log1p(frame),
                             "previous_advance": float(max(0, cursor - prior))})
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
    x, labels, scripts, splits, omitted = observations(targets, reg, aligned, args.tokenizer)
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
    run(cli.parse_args())
