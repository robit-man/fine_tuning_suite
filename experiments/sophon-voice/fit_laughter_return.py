"""Learn when speech resumes after a marked laugh or ordinary gap from causal acoustic history."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile
import wave

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from audit_opening_breath import digest, read_pinned, words, write_json
from extract_laughter_returns import validate

RATE = 16000
STEP = 320


def features(samples, ticks, *, preceding=False):
    """Forty milliseconds ending on each tick, plus trailing context only."""
    if (
        samples.ndim != 1
        or not np.isfinite(samples).all()
        or not len(ticks)
        or min(ticks) < 640
        or max(ticks) > len(samples)
    ):
        raise ValueError("Bad recording or emission clock")
    x = samples[ticks[:, None] + np.arange(-640, 0)]
    power = np.abs(np.fft.rfft(x * np.hanning(640))) ** 2
    bands = [1, 4, 7, 10, 16, 24, 40, 60, 80, 120, 160, 220, 320]

    def db(value):
        return 10 * np.log10(value + 1e-10)

    levels = np.column_stack(
        [db(power[:, i:j].sum(1)) for i, j in zip(bands, bands[1:])]
    )
    total = db(power[:, 1:].sum(1, keepdims=True))
    corr = np.fft.irfft(np.abs(np.fft.rfft(x, n=1280)) ** 2)
    lags = corr[:, 40:240] / np.maximum(corr[:, :1], 1e-10)
    crest = np.max(abs(x), axis=1) / np.sqrt((x * x).mean(1) + 1e-12)
    zcr = (np.signbit(x[:, 1:]) != np.signbit(x[:, :-1])).mean(1)
    base = np.column_stack(
        [levels - total, total, crest, zcr, lags.max(1), lags.argmax(1)]
    )
    if preceding:
        anchor = int(ticks[0]) - STEP
        if anchor < 640:
            raise ValueError("Missing previous word")
        times = np.arange(anchor, max(639, anchor - 12 * STEP), -STEP)[::-1]
        reference = features(samples[:anchor], times)[:, : base.shape[1]]
        center = np.median(reference, axis=0)
        base[:, 12] -= center[12]
        center[12] = 0
        history = [base, base - center]
    else:
        history = [base]
    for n in (1, 3, 8):
        old = base[np.maximum(0, np.arange(len(base)) - n)]
        history.extend([old, base - old])
    return np.column_stack(history)


def example(root, row, *, preceding=False, word_evidence=None):
    path = (root / row["file"]).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or digest(path) != row["sha256"]:
        raise ValueError("Changed training waveform")
    with wave.open(str(path), "rb") as data:
        if (data.getframerate(), data.getsampwidth(), data.getnchannels()) != (
            RATE,
            2,
            1,
        ):
            raise ValueError("Original 16 kHz mono PCM16 required")
        x = (
            np.frombuffer(data.readframes(data.getnframes()), dtype="<i2").astype(float)
            / 32768
        )
    a, b = row["gap_samples"]
    offset = round(row["source_interval_s"][0] * RATE)
    if [round(t * RATE) - offset for t in row["gap_s"]] != [
        a,
        b,
    ] or not 640 <= a < b < len(x):
        raise ValueError("Gap outside publisher clock")
    return record(row, x, a, b, preceding, word_evidence)


def record(row, x, a, b, preceding, word_evidence=None):
    ticks = np.arange(a + STEP, min(len(x), b + 12 * STEP) + 1, STEP)
    if len(ticks) == 0 or ticks[-1] < b or ticks[0] >= b:
        raise ValueError("Missing return")
    inputs = features(x, ticks, preceding=preceding)
    if word_evidence is not None:
        inputs = np.column_stack([inputs, word_evidence(x, ticks, a)])
    return dict(
        id=row["id"],
        speaker=row["speaker"],
        label=row["label"],
        x=inputs,
        elapsed=ticks - a,
        onset=b - a,
    )


def supplement(source, human, preceding, word_evidence=None):
    from package_expression_returns import pair
    from scipy.signal import resample_poly

    path = Path(source["archive"])
    if digest(path) != source["sha256"]:
        raise ValueError("Changed expression archive")
    reserved = {tuple(words(r["annotation"])) for r in human}
    records = {}
    with tarfile.open(path) as archive:

        def load(name):
            return [json.loads(line) for line in archive.extractfile(name)]

        takes = {t["id"]: t for t in load("takes.jsonl")}
        selected = [r for r in load("pairs.jsonl") if r["return_weight"] > 0]
        if not selected or len(selected) != source["pairs"]:
            raise ValueError("Missing registered contrasts")
        for r in selected:
            current = pair(takes[r["plain"]], takes[r["id"]])
            if current["excluded"] or current["brackets"] != r["brackets"]:
                raise ValueError("Invalid synthetic speech support")
            for arm, key, label in (
                ("plain", "plain", "plain"),
                ("directed", "id", "laughter"),
            ):
                take = takes[r[key]]
                if (
                    take["split"] != "train"
                    or not take["synthetic"]
                    or tuple(words(take["text"])) in reserved
                ):
                    raise ValueError("Training text or split crossover")
                if take["sha256"] in records:
                    if arm != "plain" or records[take["sha256"]]["id"] != take["id"]:
                        raise ValueError("Unexpected source reuse")
                    continue
                raw = archive.extractfile(take["file"]).read()
                if sha256(raw).hexdigest() != take["sha256"]:
                    raise ValueError("Changed supplemental audio")
                with wave.open(BytesIO(raw), "rb") as stream:
                    if stream.getparams()[:4] != (1, 2, 24000, take["samples"]):
                        raise ValueError("Expected original 24 kHz audio")
                    pcm = np.frombuffer(stream.readframes(take["samples"]), dtype="<i2")
                # Only the supplemental training examples are resampled.
                x = resample_poly(pcm.astype(float) / 32768, 2, 3)
                a, b = [round(i * 2 / 3) for i in r["brackets"][arm]]
                records[take["sha256"]] = record(
                    dict(take, label=label), x, a, b, preceding, word_evidence
                )
    return list(records.values())


def fit(rows, plan):
    model = ExtraTreesClassifier(
        n_estimators=plan["trees"],
        min_samples_leaf=3,
        random_state=plan["seed"],
        n_jobs=1,
        max_features="sqrt",
    )
    y = [r["elapsed"] >= r["onset"] for r in rows]
    weights = np.concatenate([np.where(t, 1 / t.sum(), 1 / (~t).sum()) for t in y])
    model.fit(
        np.concatenate([r["x"] for r in rows]), np.concatenate(y), sample_weight=weights
    )
    return model


def predict(model, records):
    return [model.predict_proba(r["x"])[:, 1] for r in records]


def measure(rows, scores, threshold, plan):
    decisions = []
    for r, y in zip(rows, scores, strict=True):
        hits = np.flatnonzero(y >= threshold)
        delay = int(r["elapsed"][hits[0]] - r["onset"]) / 16 if len(hits) else None
        result = (
            "miss"
            if delay is None
            else (
                "early"
                if delay < 0
                else "hit"
                if delay <= plan["maximum_delay_ms"]
                else "late"
            )
        )
        decisions.append(
            dict(id=r["id"], label=r["label"], outcome=result, delay_ms=delay)
        )
    summary = {}
    for label in ["laughter", "plain"]:
        group = [r for r in decisions if r["label"] == label]
        summary[label] = dict(
            count=len(group),
            **{
                k: sum(r["outcome"] == k for r in group)
                for k in ["early", "hit", "miss", "late"]
            },
        )
    safe = all(
        g["count"] and g["early"] <= plan["early"] * g["count"]
        for g in summary.values()
    )
    return dict(
        threshold=float(threshold),
        groups=summary,
        rows=decisions,
        safe=safe,
        passes=safe
        and all(g["hit"] >= plan["recall"] * g["count"] for g in summary.values()),
    )


def calibrate(records, scores, plan):
    # A same-tick tie is always treated as a detection.
    def quality(result):
        hits = [v["hit"] for v in result["groups"].values()]
        early = sum(v["early"] for v in result["groups"].values())
        return result["safe"], min(hits), sum(hits), -early, result["threshold"]

    # Only thresholds crossing a new running maximum can move a first detection.
    levels = np.unique(np.concatenate([np.maximum.accumulate(s) for s in scores]))
    thresholds = np.r_[levels, np.nextafter(levels[-1], np.inf)]
    return max((measure(records, scores, t, plan) for t in thresholds), key=quality)


def sustained(scores, width):
    if width not in (1, 2, 3, 4):
        raise ValueError("Invalid persistence")
    out = []
    for scores_i in scores:
        y = np.zeros_like(scores_i)
        if len(y) >= width:
            y[width - 1 :] = np.lib.stride_tricks.sliding_window_view(
                scores_i, width
            ).mean(axis=1)
        out.append(y)
    return out


def choose(records, scores, plan):
    widths = plan.get("persistence", [1])
    trials = [
        dict(**calibrate(records, sustained(scores, k), plan), width=k) for k in widths
    ]

    def utility(r):
        hits = [v["hit"] for v in r["groups"].values()]
        return (
            r["safe"],
            min(hits),
            sum(hits),
            -sum(v["early"] for v in r["groups"].values()),
            -r["width"],
        )

    return max(trials, key=utility), trials


def run(args):
    p = read_pinned(args.plan, args.plan_sha256)
    labels = Path(p["labels"])
    rows = read_pinned(labels, p["sha256"])["rows"]
    validate(rows)
    word_evidence = None
    if "word_evidence" in p:
        from laughter_word_evidence import WordEvidence

        word_evidence = WordEvidence(p["word_evidence"])

    def cohort(split):
        items = [r for r in rows if r["split"] == split]
        result = []
        for i, row in enumerate(items, 1):
            result.append(
                example(
                    labels.parent,
                    row,
                    preceding=p.get("preceding", False),
                    word_evidence=word_evidence,
                )
            )
            if word_evidence is not None:
                print(f"{i}/{len(items)} {split} word posteriors", flush=True)
        return result

    train = cohort("train")
    extra = (
        supplement(p["supplement"], rows, p["preceding"], word_evidence)
        if "supplement" in p
        else []
    )
    speakers = sorted({r["speaker"] for r in train})
    held = {}
    for i, speaker in enumerate(speakers, 1):
        model = fit([r for r in train if r["speaker"] != speaker] + extra, p)
        group = [r for r in train if r["speaker"] == speaker]
        held.update(
            {r["id"]: s for r, s in zip(group, predict(model, group), strict=True)}
        )
        print(f"{i}/{len(speakers)} speaker folds", flush=True)
    clock = calibrate(train, [r["elapsed"] for r in train], p)
    scores = [held[r["id"]] for r in train]
    first, trials = choose(train, scores, p)
    results = {"speaker_folds": dict(acoustic=first, elapsed=clock)}
    model = fit(train + extra, p)
    args.out.mkdir(mode=0o700)
    weights = args.out / "forest.npz"
    trees = [e.tree_ for e in model.estimators_]
    np.savez_compressed(
        weights,
        offsets=np.cumsum([0] + [t.node_count for t in trees]),
        probability=np.concatenate(
            [t.value[:, 0, 1] / t.value[:, 0].sum(1) for t in trees]
        ),
        **{
            k: np.concatenate([getattr(t, k) for t in trees])
            for k in ("children_left", "children_right", "feature", "threshold")
        },
    )
    passed = first["passes"]
    for split in ("validation", "heldout"):
        if not passed:
            break
        subset = cohort(split)
        print(f"opening {split}", flush=True)
        results[split] = dict(
            acoustic=measure(
                subset,
                sustained(predict(model, subset), first["width"]),
                first["threshold"],
                p,
            ),
            elapsed=measure(
                subset, [r["elapsed"] for r in subset], clock["threshold"], p
            ),
        )
        passed = results[split]["acoustic"]["passes"]
    write_json(
        args.out / "fit.json",
        dict(
            plan_sha256=args.plan_sha256,
            code_sha256=digest(Path(__file__)),
            weights=digest(weights),
            supplemental_train_ids=[r["id"] for r in extra],
            trials=trials,
            results=results,
            passed=passed,
        ),
    )
    print(first["groups"], flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
