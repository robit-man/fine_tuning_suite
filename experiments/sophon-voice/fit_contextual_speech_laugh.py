"""Fit clip-level laughed-speech evidence on matched speaker and script contrasts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from pathlib import Path
import wave

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression

from audit_opening_breath import digest, read_pinned, words, write_json
from label_transition_context import index_by


def verified_audio(root, file, checksum):
    source = (root / file).resolve(strict=True)
    if not source.is_relative_to(root.resolve()) or digest(source) != checksum:
        raise ValueError("Changed or unexpected source recording")
    with wave.open(str(source), "rb") as stream:
        rate = stream.getframerate()
        if (
            stream.getsampwidth() != 2
            or stream.getnchannels() != 1
            or rate not in (16000, 24000)
        ):
            raise ValueError("Expected original mono PCM16")
        signal = np.frombuffer(
            stream.readframes(stream.getnframes()), dtype="<i2"
        ).astype(np.float32)
    return (
        signal / 32768
        if rate == 16000
        else resample_poly(signal / 32768, 2, 3).astype(np.float32)
    )


class Evidence:
    def __init__(self, plan):
        model, class_map = Path(plan["model"]), Path(plan["class_map"])
        if (
            digest(model) != plan["model_sha256"]
            or digest(class_map) != plan["class_map_sha256"]
        ):
            raise ValueError("Changed embedding model")
        with class_map.open(newline="") as stream:
            labels = {
                row["display_name"]: int(row["index"]) for row in csv.DictReader(stream)
            }
        self.speech = labels["Speech"]
        self.laugh = [
            labels[v] for v in ("Laughter", "Giggle", "Chuckle, chortle", "Belly laugh")
        ]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input = self.session.get_inputs()[0].name
        self.cache = {}

    def get(self, root, file, checksum):
        if checksum not in self.cache:
            audio = verified_audio(root, file, checksum)
            scores, embedding, _ = self.session.run(None, {self.input: audio})
            speech = scores[:, self.speech]
            laugh = scores[:, self.laugh].max(1)
            # Speech co-occurrence is a coarse summary of the window. It is
            # not used to assign any within-word event label.
            head = np.log10(np.clip((speech * laugh).max(), 1e-7, None))
            x = np.column_stack([embedding.mean(0), embedding.std(0)]).ravel()
            self.cache[checksum] = x.astype(float), float(head)
        return self.cache[checksum]


def icsi(spec, evidence):
    manifest = Path(spec["manifest"])
    rows = read_pinned(manifest, spec["sha256"])["rows"]
    groups = defaultdict(list)
    for r in rows:
        groups[r["pair"]].append(r)
    records = []
    for label, group in sorted(groups.items()):
        if (
            len(group) != 2
            or len({(r["speaker"], r["split"], r["track_sha256"]) for r in group}) != 1
        ):
            raise ValueError("Unmatched ICSI speaker, split or headset")
        by_label = index_by(group, "label")
        a, b = by_label["unmarked"], by_label["speech_laugh"]
        if words(a["text"]) == words(b["text"]) or a["sha256"] == b["sha256"]:
            raise ValueError("ICSI pair reused audio or words")
        measured = [
            evidence.get(manifest.parent, take["file"], take["sha256"])
            for take in (a, b)
        ]
        records.append(
            record(
                label,
                "icsi",
                b["speaker"],
                b["split"],
                measured,
                [a["text"], b["text"]],
            )
        )
    return records


def expresso(spec, evidence):
    path = Path(spec["manifest"])
    manifest = read_pinned(path, spec["sha256"])
    samples = index_by(manifest["samples"], "id")
    pairs = read_pinned(Path(spec["pairs"]), spec["pairs_sha256"])
    records = []
    for p in pairs:
        if p["style"] != "laughing":
            continue
        a, b = [samples[p[k]] for k in ("neutral", "directed")]
        if (
            a["style"] != "default"
            or b["style"] != "laughing"
            or a["audio"]["sha256"] == b["audio"]["sha256"]
            or not a["speaker_id"] == b["speaker_id"] == p["speaker_id"]
            or not a["split"] == b["split"] == p["split"]
            or words(a["text_verbatim"]) != words(b["text_verbatim"])
        ):
            raise ValueError("Expresso contrast changed actor, words, split or style")
        measured = [
            evidence.get(path.parent, take["audio"]["path"], take["audio"]["sha256"])
            for take in (a, b)
        ]
        records.append(
            record(
                b["id"],
                "expresso",
                b["speaker_id"],
                b["split"],
                measured,
                [b["text_verbatim"]],
            )
        )
    return records


def record(key, source, speaker, split, measured, text):
    (plain, base), (laughed, head) = measured
    return dict(
        id=key,
        source=source,
        speaker=speaker,
        split=split,
        features=laughed - plain,
        baseline=head - base,
        texts={tuple(words(line)) for line in text},
    )


def train(rows):
    values = np.stack([r["features"] for r in rows])
    grouped = Counter((r["source"], r["speaker"]) for r in rows)
    by_source = Counter(source for source, _ in grouped)
    weights = np.asarray(
        [
            1 / (grouped[r["source"], r["speaker"]] * by_source[r["source"]])
            for r in rows
        ]
    )
    weights *= len(rows) / weights.sum()
    scale = np.maximum(np.sqrt(np.average(values**2, weights=weights, axis=0)), 0.02)
    data = values / scale
    model = LogisticRegression(
        C=0.1, fit_intercept=False, solver="liblinear", random_state=20261215
    )
    model.fit(
        np.vstack([data, -data]),
        np.r_[np.ones(len(rows)), np.zeros(len(rows))],
        sample_weight=np.tile(weights, 2),
    )
    return model.coef_[0] / scale


def decision(rows, scores):
    return [
        dict(
            id=r["id"],
            speaker=r["speaker"],
            source=r["source"],
            split=r["split"],
            baseline=r["baseline"],
            fitted=float(score),
        )
        for r, score in zip(rows, scores, strict=True)
    ]


def metrics(records):
    stats = {}
    for cohort in sorted({(r["source"], r["split"], r["speaker"]) for r in records}):
        group = [
            r for r in records if (r["source"], r["split"], r["speaker"]) == cohort
        ]
        stats["/".join(cohort)] = dict(
            pairs=len(group),
            baseline=sum(r["baseline"] > 0 for r in group),
            fitted=sum(r["fitted"] > 0 for r in group),
        )
    return stats


def run(args):
    p = read_pinned(args.plan, args.plan_sha256)
    inference = Evidence(p)
    human = icsi(p["icsi"], inference)
    acted = expresso(p["expresso"], inference)
    held_acted = [r for r in acted if r["split"] == "dev"]
    reserved = set().union(
        *(r["texts"] for r in human + acted if r["split"] != "train")
    )
    crossovers = [
        r["id"]
        for r in human + acted
        if r["split"] == "train" and (r["texts"] & reserved)
    ]
    training = [
        r
        for r in human + acted
        if r["split"] == "train" and not (r["texts"] & reserved)
    ]
    human_train = [r for r in training if r["source"] == "icsi"]
    speaker_keys = sorted({r["speaker"] for r in human_train})
    if len(speaker_keys) < 4 or {r["speaker"] for r in held_acted} & {
        r["speaker"] for r in training
    }:
        raise ValueError("Insufficient speaker-disjoint evidence")
    args.out.mkdir(mode=0o700)
    output = {}
    for arm, fit in (("human", human_train), ("mixed", training)):
        findings = []
        for index, speaker in enumerate(speaker_keys, 1):
            cohort = [r for r in human_train if r["speaker"] == speaker]
            fitted = train([r for r in fit if r["speaker"] != speaker])
            findings.extend(decision(cohort, [r["features"] @ fitted for r in cohort]))
            print(f"{index}/{len(speaker_keys)} {arm} speaker folds", flush=True)
        fitted = train(fit)
        stored = args.out / f"{arm}.npz"
        np.savez_compressed(stored, coefficients=fitted)
        evaluation = held_acted + [r for r in human if r["split"] == "calibration"]
        findings.extend(
            decision(evaluation, [r["features"] @ fitted for r in evaluation])
        )
        output[arm] = dict(
            rows=findings, metrics=metrics(findings), weights_sha256=digest(stored)
        )
    write_json(
        args.out / "results.json",
        dict(
            scope="Paired clip ranking only. Use original annotations and roles. No event boundaries or synthesis claim.",
            plan_sha256=args.plan_sha256,
            excluded_text_crossovers=crossovers,
            arms=output,
        ),
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
