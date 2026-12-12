"""Fit acoustic pause detectors on the pinned original Talker waveform."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import wave

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_talker_word_alignment import anchors_on_reference
from probe_native_cadence_pcm import packet_boundaries
from training_suite.sophon_speech import MARKUP
from training_suite.training.sophon_voice.data import transcript_digest


RATE = 24000
HOP = RATE // 100
HISTORY = 12
PACKET_CONTEXT = 6
GUARD = HOP
RMS_LIMIT_DB = -32.
PEAK_LIMIT_DB = -25.
PROTECTED_LIMIT = .001
NONPAUSE_LIMIT = .005
FEATURES = ("rms", "peak", "high_band", "zero_crossing", "recent_rms", "speech_reference_rms",
            "relative_rms", "relative_peak", "recent_slope", "recent_range")
LABELS = ("gap", "speech", "uncertain", "edge")
FUTURE_FEATURES = ("next_rms", "following_rms_max", "following_rms_min", "following_rms_rise")


def acoustic_features(pcm):
    """Each feature row ends at its returned sample and uses only earlier PCM."""
    blocks = pcm[:len(pcm) // HOP * HOP].reshape(-1, HOP).astype(np.float64) / 32768.
    if len(blocks) < HISTORY:
        return np.empty(0, dtype=int), np.empty((0, len(FEATURES)))

    def db(energy):
        return 10 * np.log10(np.maximum(energy, 1e-10))

    rms = db(np.mean(blocks ** 2, axis=1))
    peak = db(np.max(blocks ** 2, axis=1))
    high = db(np.mean(np.diff(blocks, axis=1) ** 2, axis=1)) - rms
    crossings = np.mean(np.diff(np.signbit(blocks), axis=1), axis=1)
    history = np.lib.stride_tricks.sliding_window_view(rms, HISTORY)
    current = history[:, -1]
    reference = np.max(history[:, :-3], axis=1)
    recent = history[:, -3:]
    features = np.column_stack((
        current, peak[HISTORY - 1:], high[HISTORY - 1:], crossings[HISTORY - 1:],
        np.mean(recent, axis=1), reference, current - reference, peak[HISTORY - 1:] - reference,
        current - recent[:, 0], np.ptp(recent, axis=1),
    ))
    return np.arange(HISTORY, len(blocks) + 1) * HOP, features


def packet_context(pcm, ends, edges, current_rms):
    """Read following PCM only inside the packet already containing the edit point."""
    width = PACKET_CONTEXT * HOP
    ready_until = np.asarray(edges)[np.searchsorted(edges, ends, side="left")]
    available = ends + width <= ready_until
    result = np.full((len(ends), len(FUTURE_FEATURES)), np.nan)
    if not available.any():
        return result
    windows = np.lib.stride_tricks.sliding_window_view(pcm, width)[ends[available]]
    blocks = windows.astype(np.float64).reshape(-1, PACKET_CONTEXT, HOP) / 32768.
    rms = 10 * np.log10(np.maximum(np.mean(blocks ** 2, axis=2), 1e-10))
    loudest = np.max(rms, axis=1)
    result[available] = np.column_stack((rms[:, 0], loudest, np.min(rms, axis=1), loudest - current_rms[available]))
    return result


def clock_labels(ends, reference, ctc, whisper):
    """Protect any recognized speech and require agreement on both adjacent words."""
    whisper_spans = [{**span, "word": token, "posterior_mean": 1.}
                     for span in whisper["words"] for token in words(span["word"])]
    ctc_spans = ctc["word_spans"]
    ctc_anchors = anchors_on_reference(reference, ctc)
    whisper_anchors = anchors_on_reference(reference, {"word_spans": whisper_spans})
    shared = ctc_anchors.keys() & whisper_anchors.keys()
    categories = np.full(len(ends), "edge", dtype="<U9")
    gap_ids = np.full(len(ends), -1, dtype=int)
    if len(shared) >= 2:
        first, last = min(shared), max(shared)
        lo = max(ctc_anchors[first]["end_s"], whisper_anchors[first]["end_s"]) * RATE
        hi = min(ctc_anchors[last]["start_s"], whisper_anchors[last]["start_s"]) * RATE
        categories[(ends - HOP >= lo) & (ends <= hi)] = "uncertain"
    gaps = 0
    for index in sorted(shared):
        if index - 1 not in shared:
            continue
        lo = round(max(ctc_anchors[index - 1]["end_s"], whisper_anchors[index - 1]["end_s"]) * RATE)
        hi = round(min(ctc_anchors[index]["start_s"], whisper_anchors[index]["start_s"]) * RATE)
        if hi - lo < 2 * GUARD + HOP:
            continue
        inside = (ends - HOP >= lo + GUARD) & (ends <= hi - GUARD)
        categories[inside] = "gap"
        gap_ids[inside] = index
        gaps += 1
    for span in (*ctc_spans, *whisper_spans):
        # Unmatched words also protect their samples from an edit.
        inside = (ends > round(span["start_s"] * RATE)) & (ends - HOP < round(span["end_s"] * RATE))
        categories[inside] = "speech"
        gap_ids[inside] = -1
    return categories, gap_ids, gaps


def inventory(registration):
    sources, by_script = {}, {}
    for split, keys in registration["groups"].items():
        for key in keys:
            link = registration["links"][key]
            source, script = link["native_reference"], link["text_sha256"]
            identity = (split, script)
            if sources.setdefault(source, identity) != identity or by_script.setdefault(script, source) != source:
                raise ValueError("A generated pause source crosses the pinned script split")
    return sources


def read_pcm(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"Expected 24 kHz mono PCM16: {path}")
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")


def human_observations(plan, ctc, whisper, sources):
    rows = {row["parent"]: row for row in whisper["rows"]}
    clocks = {row["parent"]: row for row in ctc["rows"]}
    expected = {row["parent"] for row in plan["rows"]}
    if rows.keys() != expected or len(rows) != len(whisper["rows"]):
        raise ValueError("Human pause training requires the complete pinned second-clock inventory")
    excluded_scripts = {script for split, script in sources.values() if split != "train"}
    features, labels, scripts = [], [], []
    for row in plan["rows"]:
        key, script = row["parent"], row["script_sha256"]
        reading, timing = rows[key], clocks[key]
        path = Path(row["path"])
        if (reading["status"] != "scored" or script in excluded_scripts or reading["sha256"] != timing["hash"]
                or timing["hash"] != row["playback"]["sha256"] or digest(path) != timing["hash"]):
            raise ValueError(f"Unverified human pause fitting input: {key}")
        pcm = read_pcm(path)
        ends, acoustic = acoustic_features(pcm)
        context = packet_context(pcm, ends, [0, len(pcm)], acoustic[:, 0])
        valid = np.isfinite(context).all(axis=1)
        kinds, _, _ = clock_labels(ends, words(row["annotation"]), timing, reading)
        features.append(np.column_stack((acoustic[valid], context[valid])))
        labels.extend(kinds[valid] == "gap")
        scripts.extend([script] * int(valid.sum()))
    return np.concatenate(features), np.asarray(labels, dtype=bool), np.asarray(scripts)


def observations(registration, stock, ctc, whisper, folder):
    sources = inventory(registration)
    stock_rows = {row["id"]: row for row in stock["rows"]}
    ctc_rows = {row["parent"]: row for row in ctc["rows"]}
    whisper_rows = {row["id"]: row for row in whisper["rows"] if row["role"] == "ordinary"}
    features, following, categories, parents, cohorts, samples, gap_ids = [], [], [], [], [], [], []
    gaps = Counter()
    for done, (source, (split, script)) in enumerate(sources.items(), 1):
        original, ctc_row, whisper_row = stock_rows[source], ctc_rows[source], whisper_rows[source]
        audio = folder / f"{source}.wav"
        spoken = MARKUP.sub("", original["tagged_text"])
        if not (original["native_replay_exact"] and transcript_digest(spoken) == script
                and digest(audio) == original["waveform_sha256"] == ctc_row["hash"] == whisper_row["waveform_sha256"]):
            raise ValueError(f"Pause evidence is detached from the original generated PCM: {source}")
        pcm = read_pcm(audio)
        if len(pcm) != original["replay_samples"]:
            raise ValueError(f"Native replay length changed: {source}")
        ends, vectors = acoustic_features(pcm)
        kinds, ids, gap_count = clock_labels(ends, words(spoken), ctc_row, whisper_row)
        gaps[split] += gap_count
        features.append(vectors)
        following.append(packet_context(pcm, ends, packet_boundaries(original["native_decoder_batches"], len(pcm)),
                                        vectors[:, 0]))
        categories.extend(kinds)
        parents.extend([source] * len(ends))
        cohorts.extend([split] * len(ends))
        samples.extend(ends)
        gap_ids.extend(ids)
        print(f"progress {done}/{len(sources)} {source}", flush=True)
    return (np.concatenate(features), np.concatenate(following), np.asarray(categories), np.asarray(parents), np.asarray(cohorts),
            np.asarray(samples), np.asarray(gap_ids), gaps, sources)


def limit_threshold(scores, negative, limit):
    ordered = np.sort(scores[negative & np.isfinite(scores)])
    allowed = int(negative.sum() * limit)
    if allowed >= len(ordered):
        return -np.inf
    return np.nextafter(ordered[-allowed - 1], np.inf)


def summarize(scores, threshold, kinds, parents, samples, gaps):
    actions = np.flatnonzero(np.isfinite(scores) & (scores >= threshold))
    keys = {(parents[i], int(gaps[i])) for i in np.flatnonzero(kinds == "gap")}
    detected = {(parents[i], int(gaps[i])) for i in actions if kinds[i] == "gap"}
    counts = {label: {"frames": int((kinds == label).sum()), "actions": int((kinds[actions] == label).sum())}
              for label in LABELS}
    events = [i for previous, i in zip(np.r_[-1, actions], actions)
              if previous < 0 or parents[previous] != parents[i] or samples[i] - samples[previous] != HOP]
    return {"categories": counts, "gaps_with_lattice_points": len(keys), "detected_gaps": len(detected),
            "event_starts": {label: sum(bool(kinds[i] == label) for i in events) for label in LABELS},
            "events": [{"source": parents[i], "end_sample": int(samples[i]), "category": kinds[i]} for i in events]}


def compare(features, following, kinds, parents, cohorts, samples, gaps, sources, human=None):
    train, held = (np.flatnonzero(cohorts == name) for name in ("train", "validation"))
    positive = kinds == "gap"
    gate = (features[:, 0] <= RMS_LIMIT_DB) & (features[:, 1] <= PEAK_LIMIT_DB)
    folds = list(GroupKFold(n_splits=4).split(train, groups=parents[train]))
    available = np.isfinite(following).all(axis=1)
    results = {}

    def record(name, raw_train, raw_held, eligible, **details):
        training = np.where(gate[train] & eligible[train], raw_train, -np.inf)
        validation = np.where(gate[held] & eligible[held], raw_held, -np.inf)
        threshold = float(max(limit_threshold(training, kinds[train] == "speech", PROTECTED_LIMIT),
                              limit_threshold(training, ~positive[train], NONPAUSE_LIMIT)))
        splits = {}
        for split, ix, scores in (("training_oof", train, training), ("optimizer_validation", held, validation)):
            splits[split] = {
                **summarize(scores, threshold, kinds[ix], parents[ix], samples[ix], gaps[ix]),
                "acoustically_eligible_frames": {label: int((np.isfinite(scores) & (kinds[ix] == label)).sum())
                                                 for label in LABELS},
            }
        results[name] = {"threshold": threshold if np.isfinite(threshold) else None, "splits": splits, **details}

    def train_model(name, vectors, eligible, extra=None):
        model = LogisticRegression(class_weight="balanced" if extra is None else None, max_iter=500)

        def fit(indices, targets):
            indices = indices[eligible[indices]]
            x, y = vectors[indices], positive[indices]
            weight = None
            if extra is not None:
                human_x, human_y, human_scripts = extra
                held_scripts = {sources[parent][1] for parent in set(parents[targets])}
                keep = ~np.isin(human_scripts, list(held_scripts))
                human_x, human_y = human_x[keep], human_y[keep]
                # Both origins and both labels get equal total weight in this comparison.
                def balanced(values):
                    if not values.any() or values.all():
                        raise ValueError("Each origin must supply both labels in every fit")
                    return np.where(values, .5 / values.sum(), .5 / (~values).sum())

                weight = np.r_[balanced(y), balanced(human_y)] * ((len(y) + len(human_y)) / 2.)
                x, y = np.concatenate((x, human_x)), np.concatenate((y, human_y))
            scaler = StandardScaler().fit(x, sample_weight=weight)
            model.fit(scaler.transform(x), y, sample_weight=weight)
            scores = np.full(len(targets), -np.inf)
            valid = eligible[targets]
            scores[valid] = model.decision_function(scaler.transform(vectors[targets[valid]]))
            return scores, scaler

        oof = np.full(len(train), np.nan)
        for fitting, checking in folds:
            oof[checking], _ = fit(train[fitting], train[checking])
        learned, scaler = fit(train, held)
        record(name, oof, learned, eligible, coefficients=model.coef_[0].tolist(), intercept=float(model.intercept_[0]),
               feature_mean=scaler.mean_.tolist(), feature_scale=scaler.scale_.tolist())

    all_frames = np.ones(len(features), dtype=bool)
    for name, column in (("rms", 0), ("relative_rms", 6)):
        record(name, -features[train, column], -features[held, column], all_frames)
        record("packet_" + name, -features[train, column], -features[held, column], available)
    train_model("acoustic_history", features, all_frames)
    train_model("packet_acoustic_history", features, available)
    packet_vectors = np.column_stack((features, following))
    train_model("packet_context", packet_vectors, available)
    if human is not None:
        train_model("packet_context_human_and_native", packet_vectors, available, human)
    return results


def run(args):
    inputs = {name: read_pinned(getattr(args, name), getattr(args, f"{name}_sha256"))
              for name in ("registration", "stock", "clock", "ctc", "whisper")}
    if (not inputs["clock"]["compatible"]
            or inputs["registration"]["capture_sha256"] != args.stock_sha256
            or inputs["clock"]["stock_sha256"] != args.stock_sha256
            or inputs["whisper"]["voice_sha256"] != inputs["clock"]["voice_sha256"]):
        raise ValueError("Expected the registered stock renders and verified pinned voice")
    features, following, kinds, parents, cohorts, samples, gap_ids, gaps, sources = observations(
        inputs["registration"], inputs["stock"], inputs["ctc"], inputs["whisper"], args.stock.parent)
    human = None
    human_inputs = {}
    human_names = ("human_plan", "human_ctc", "human_whisper")
    human_args = [getattr(args, name + suffix) for name in human_names for suffix in ("", "_sha256")]
    if any(human_args):
        if not all(human_args):
            raise ValueError("Pin the complete human recording plan and its two clocks")
        human_inputs = {name: getattr(args, name + "_sha256") for name in human_names}
        plan, ctc, whisper = (read_pinned(getattr(args, name), human_inputs[name]) for name in human_names)
        if (plan["inputs"]["registration"] != args.registration_sha256
                or plan["inputs"]["ctc"] != human_inputs["human_ctc"]
                or whisper["ctc_sha256"] != human_inputs["human_ctc"]
                or whisper["plan_sha256"] != human_inputs["human_plan"]
                or ctc["aligner_sha256"] != inputs["ctc"]["aligner_sha256"]
                or whisper["asr_sha256"] != inputs["whisper"]["asr_sha256"]
                or whisper["compute_type"] != inputs["whisper"]["compute_type"]):
            raise ValueError("Human timing inputs do not use the frozen script split and recognizers")
        human = human_observations(plan, ctc, whisper, sources)
    results = compare(features, following, kinds, parents, cohorts, samples, gap_ids, sources, human)
    write_json(args.out, {
        "scope": "Original PCM with two-clock labels. Later PCM is read only within the existing decoder packet. No samples were edited.",
        "input_sha256": {name: getattr(args, f"{name}_sha256") for name in inputs},
        "human_input_sha256": human_inputs,
        "human_frames": len(human[1]) if human is not None else 0,
        "human_consensus_frames": int(human[1].sum()) if human is not None else 0,
        "source_sha256": digest(Path(__file__)), "features": FEATURES,
        "packet_context_features": FUTURE_FEATURES, "packet_context_ms": PACKET_CONTEXT * 1000 * HOP / RATE,
        "frame_ms": HOP / RATE * 1000, "history_ms": HOP * HISTORY / RATE * 1000, "guard_samples": GUARD,
        "absolute_rms_db": RMS_LIMIT_DB, "absolute_peak_db": PEAK_LIMIT_DB,
        "training_speech_action_limit": PROTECTED_LIMIT, "training_nonpause_action_limit": NONPAUSE_LIMIT,
        "two_clock_gaps_before_lattice_and_speech_protection": gaps, "sources": sources, "results": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "stock", "clock", "ctc", "whisper"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    for name in ("human-plan", "human-ctc", "human-whisper"):
        parser.add_argument(f"--{name}", type=Path)
        parser.add_argument(f"--{name}-sha256")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
