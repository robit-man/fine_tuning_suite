"""Test lexical context through the frozen ICSI draft boundary using timed manual words."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from fit_icsi_causal_pause import FALSE_RELEASE_LIMIT, FIXED_FAST, FIXED_HOLD, KINDS, LEAD, RATE
from fit_icsi_stream_floor import digest, partitions
from score_capability_retention import interval
from score_tool_horizon import cluster_interval
from tool_horizon_recording import write_json


WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
MAX_WORDS = 5
CONTROL = "prosody"


def load_words(archive, meetings):
    tracks = {}
    with ZipFile(archive) as source:
        for entry in source.namelist():
            if not entry.startswith("ICSI/Words/") or not entry.endswith(".words.xml"):
                continue
            name = Path(entry).name.removesuffix(".words.xml")
            if name.split(".")[0] not in meetings:
                continue
            timed = []
            root = ET.fromstring(source.read(entry))
            for node in root.findall("w"):
                try:
                    start, end = float(node.attrib["starttime"]), float(node.attrib["endtime"])
                except (KeyError, ValueError):
                    continue
                if 0 <= start < end < 100_000:
                    tokens = WORD.findall((node.text or "").casefold())
                    if tokens:
                        timed.append((end, start, tokens))
            timed.sort(key=lambda item: (item[0], item[1]))
            tracks[name] = ([item[0] for item in timed], timed)
    return tracks


def draft_words(track, start, through):
    """A word must begin after the captured prefix starts and end within it."""
    ends, entries = track
    right = bisect_right(ends, through)
    left = bisect_right(ends, start, hi=right)
    tokens = [token for _, begin, words in entries[left:right] if begin >= start for token in words]
    return tokens[-MAX_WORDS:]


def word_features(words, lexical):
    features = {"word_count": len(words)}
    if lexical:
        for word in words:
            features[f"contains:{word}"] = 1
        for length in range(1, min(3, len(words)) + 1):
            features[f"suffix:{' '.join(words[-length:])}"] = 1
    return features


def cutoff_at_budget(scores, allowed_fraction):
    allowed = int(len(scores) * allowed_fraction)
    ranked = np.sort(scores)
    return float(np.nextafter(ranked[-allowed - 1], np.inf))


def fit(rows, prefixes, lexical):
    available = [index for index, words in enumerate(prefixes) if words is not None]
    selected = [index for index in available if rows[index]["split"] == "train"]
    model = make_pipeline(DictVectorizer(), LogisticRegression(class_weight="balanced", C=1.0, max_iter=500))
    model.fit([word_features(prefixes[index], lexical) for index in selected],
              [rows[index]["kind"] == KINDS[1] for index in selected])
    scores = np.full(len(rows), -np.inf)
    scores[available] = model.decision_function([word_features(prefixes[index], lexical) for index in available])
    negatives = [score for row, score in zip(rows, scores, strict=True)
                 if row["split"] == "calibration" and row["kind"] == KINDS[0]]
    return model, scores, cutoff_at_budget(negatives, FALSE_RELEASE_LIMIT)


def summarize(rows, arms):
    results = {}
    for phase in ("calibration", "test"):
        selected = [row for row in rows if row["split"] == phase]
        outcomes = {}
        for name in arms:
            measurable = [row for row in selected if row["scores"][name] is not None]
            labels = [row["kind"] == KINDS[1] for row in measurable]
            auc = roc_auc_score(labels, [row["scores"][name] for row in measurable]) if len(set(labels)) == 2 else None
            counts = {"available_auc": auc}
            for label in KINDS:
                cohort = [row for row in selected if row["kind"] == label]
                resample = [{"template_cluster": row["meeting"], "passed": row["releases"][name]} for row in cohort]
                change = defaultdict(list)
                for row in cohort:
                    change[row["meeting"]].append(int(row["releases"][name]) - int(row["releases"][CONTROL]))
                counts[label] = {"fast_releases": sum(row["passed"] for row in resample), "denominator": len(cohort),
                                 "aligned_scores": sum(row["scores"][name] is not None for row in cohort),
                                 "meeting_bootstrap_95": cluster_interval(resample),
                                 "paired_delta_interval_95": interval(change, 0.95) if name != CONTROL else None}
            outcomes[name] = counts
        results[phase] = outcomes
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "archive", "index", "split", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    prior = json.loads(args.prior.read_text())
    pins = {name: digest(getattr(args, name)) for name in ("archive", "index", "split")}
    if (any(value != prior["inputs"][name] for name, value in pins.items())
            or (prior["fast_commit_ms"], prior["hold_commit_ms"]) != (FIXED_FAST, FIXED_HOLD)
            or prior["false_fast_release_calibration_limit"] != FALSE_RELEASE_LIMIT):
        raise ValueError("the word archive, partitions or release comparison do not match the frozen acoustic fit")
    _, assignments = partitions(args.index, args.split)
    tracks = load_words(args.archive, assignments)
    rows = prior["examples"]
    prefixes = []
    for row in rows:
        if assignments[row["meeting"]] != row["split"] or row["kind"] not in KINDS:
            raise ValueError(f"changed acoustic development event: {row['act_id']}")
        if row["release_logits"][CONTROL] is None:
            prefixes.append(None)
            continue
        start = row["boundary_s"] - LEAD / RATE
        through = row["boundary_s"] + min(row["draft_delay_s"], row["draft_boundary_error_s"])
        name = row["act_id"].rsplit(".dialogueact", 1)[0]
        prefixes.append(draft_words(tracks[name], start, through))
        row["word_cutoff_s"] = through

    args.out.mkdir(mode=0o700)
    control = np.asarray([row["release_logits"][CONTROL] if row["release_logits"][CONTROL] is not None else -np.inf
                          for row in rows])
    scores = {CONTROL: (control, prior["models"][CONTROL]["cutoff"])}
    for name, lexical in (("word_count", False), ("lexical", True)):
        model, values, cutoff = fit(rows, prefixes, lexical)
        joblib.dump({"model": model, "cutoff": cutoff, "max_words": MAX_WORDS}, args.out / f"{name}.joblib")
        scores[name] = (values, cutoff)

    for index, (words, row) in enumerate(zip(prefixes, rows, strict=True)):
        row["complete_words"] = len(words) if words is not None else None
        row["scores"] = {name: float(values[index]) if np.isfinite(values[index]) else None
                         for name, (values, _) in scores.items()}
        row["releases"] = {name: bool(np.isfinite(values[index]) and values[index] >= cutoff)
                           for name, (values, cutoff) in scores.items()}
    write_json(args.out / "result.json", {
        "scope": "Manual words through the offline draft audio cutoff on the reused speaker-disjoint ICSI split",
        "sources": {**pins, "acoustic_fit": digest(args.prior)}, "max_words": MAX_WORDS,
        "calibration_false_fast_release_limit": FALSE_RELEASE_LIMIT,
        "cutoffs": {name: cutoff for name, (_, cutoff) in scores.items()},
        "results": summarize(rows, scores), "rows": rows,
    })


if __name__ == "__main__":
    main()
