"""Fit causal completion on publisher-annotated speech and evaluate native transfer."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np
from scipy.special import expit
import soundfile
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_native_endpoint_readout import native_history
from score_native_endpoint_readout import probability
from score_terminal_cue_panel import clocks, index, load_source, load_weights
from training_suite.sophon_speech import MARKUP, POINT_TAGS


@dataclass
class Phrase:
    name: str
    speaker: str
    script: tuple
    terminal_cue: str | None
    samples: np.ndarray
    rate: int
    ticks: np.ndarray
    word_end: float | None
    target: float | None = None

    @property
    def duration(self):
        return len(self.samples) / self.rate


def features(phrase):
    """Use only the samples committed by each candidate emission tick."""
    audio, rate = phrase.samples, phrase.rate
    end = np.rint(phrase.ticks * rate).astype(int).clip(0, len(audio))
    power_sum = np.r_[0., np.cumsum(audio.astype(np.float64) ** 2)]

    def power(endpoints, window_s):
        start = np.maximum(0, endpoints - round(rate * window_s))
        level = (power_sum[endpoints] - power_sum[start]) / np.maximum(1, endpoints - start)
        return 10 * np.log10(np.maximum(level, 1e-12))

    levels = np.column_stack([power(end, seconds) for seconds in (.04, .12, .24, .50)])
    reference_clock = np.arange(0, len(audio) + 1, round(rate * .02))
    peak_so_far = np.maximum.accumulate(power(reference_clock, .12))
    prior_reference = peak_so_far[np.searchsorted(reference_clock, end, side="right") - 1]
    reference = np.maximum(prior_reference, levels[:, 1])
    changes = levels[:, 0] - power(np.maximum(0, end - round(rate * .12)), .12)
    context = np.full(len(end), phrase.terminal_cue is not None)
    return np.column_stack((levels, levels - reference[:, None], changes, context))


def human_groups(plan_path, plan_pin, capture_path, capture_pin):
    plan = read_pinned(plan_path, plan_pin)
    capture = read_pinned(capture_path, capture_pin)
    audio = index(capture["attempts"], "id")
    if capture["plan_sha256"] != plan_pin or audio.keys() != {row["id"] for row in plan["rows"]}:
        raise ValueError("Publisher audio must cover the full speaker-disjoint registration")
    groups = {name: [] for name in ("train", "validation", "heldout")}
    for row in plan["rows"]:
        item = audio[row["id"]]
        path = capture_path.parent / item["wav"]
        if item["status"] != "success" or digest(path) != item["sha256"]:
            raise ValueError(f"Missing verified publisher audio for {row['id']}")
        samples, rate = soundfile.read(path, dtype="float32", always_2d=True)
        start, stop = item["source_samples"]
        if rate != item["sample_rate_hz"] or len(samples) != stop - start:
            raise ValueError(f"Publisher sample clock changed for {row['id']}")
        offset = start / rate
        word_end = row["speech"][-1]["interval_s"][1] - offset
        event = row["event_interval_s"]
        target = max(word_end, event[1] - offset) if event else word_end
        signal = samples.mean(axis=1)
        step = round(rate * .02)
        ticks = np.arange(step, len(signal) + 1, step) / rate
        if not 0 < word_end <= target < ticks[-1]:
            raise ValueError("The annotated phrase end must have original post-event samples")
        cue = row["label"] if event else None
        groups[row["split"]].append(Phrase(row["id"], row["speaker"], tuple(words(row["annotation"])), cue,
                                          signal, rate, ticks, word_end, target))
    speakers, scripts = set(), set()
    for rows in groups.values():
        current_speakers, current_scripts = {row.speaker for row in rows}, {row.script for row in rows}
        if not rows or speakers & current_speakers or scripts & current_scripts:
            raise ValueError("All human splits require disjoint speakers and spoken scripts")
        speakers.update(current_speakers)
        scripts.update(current_scripts)
    return groups


def fit(rows):
    matrices = [features(row) for row in rows]
    labels = np.concatenate([row.ticks >= row.target for row in rows])
    weights = np.concatenate([np.full(len(row.ticks), 1. / len(row.ticks)) for row in rows])
    inputs = np.concatenate(matrices)
    scaler = StandardScaler().fit(inputs, sample_weight=weights)
    model = LogisticRegression(C=.25, class_weight="balanced", max_iter=300).fit(
        scaler.transform(inputs), labels, sample_weight=weights / weights.mean())
    return {"mean": scaler.mean_, "scale": scaler.scale_, "weight": model.coef_, "bias": model.intercept_}


def posterior(phrase, model):
    scaled = (features(phrase) - model["mean"]) / model["scale"]
    return expit(scaled @ model["weight"].T + model["bias"]).ravel()


def calibrate(rows, scores):
    max_early = max(max(values[row.ticks < row.target]) for row, values in zip(rows, scores, strict=True))
    return float(np.nextafter(max_early, np.inf))


def decision(phrase, accepted):
    indices = np.flatnonzero(accepted)
    stop = float(phrase.ticks[indices[0]]) if len(indices) else phrase.duration
    shorten = stop < phrase.duration - 1e-7
    return {"end_s": stop, "shortening_s": phrase.duration - stop if shorten else 0.,
            "before_word_end": phrase.word_end is not None and stop < phrase.word_end,
            "before_annotated_end": phrase.target is not None and stop < phrase.target,
            "shortened_terminal_cue": phrase.terminal_cue is not None and shorten,
            "shortened_with_unconfirmed_words": phrase.word_end is None and shorten}


def summarize(decisions):
    shortened = [row["shortening_s"] for row in decisions if row["shortening_s"] > 0]
    return {"clips": len(decisions), "shortened": len(shortened),
            "median_shortening_s": median(shortened) if shortened else None,
            **{key: sum(row[key] for row in decisions) for key in ("before_word_end", "before_annotated_end",
                                                                  "shortened_terminal_cue",
                                                                  "shortened_with_unconfirmed_words")}}


def final_cue(text):
    return next((match.group()[1:-1] for match in reversed(list(MARKUP.finditer(text)))
                 if match.group() in POINT_TAGS and not words(MARKUP.sub("", text[match.end():]))), None)


def native_transfer(plan_path, pin, model, threshold, human_scripts):
    plan = read_pinned(plan_path, pin)
    source = plan["sources"]
    stock, identity, ctc, whisper = (load_source(source[key]) for key in ("stock", "identity", "ctc", "whisper"))
    if (ctc["input_sha256"] != source["ctc_catalog"]["sha256"]
            or whisper["catalog_sha256"] != source["whisper_catalog"]["sha256"]):
        raise ValueError("Native word clocks must measure the same original comparison")
    native = index(stock["rows"], "id")
    a, b = index(ctc["rows"], "parent"), index(whisper["rows"], "id")
    if native.keys() != a.keys() or native.keys() != b.keys():
        raise ValueError("All original native recordings must remain in the transfer denominator")
    readout_pin = plan["endpoints"]["tail_calibrated"]
    report = load_source(readout_pin)
    if report["voice_sha256"] != identity["voice_sha256"]:
        raise ValueError("The native readout and archive must use the same pinned Talker voice")
    old = load_weights(readout_pin, report, "endpoint-readouts.npz")
    lookahead = report["lookahead"]
    directory = Path(source["stock"]["path"]).parent
    rows = []
    for key, original in native.items():
        path = directory / f"{key}.wav"
        if (not original["native_replay_exact"] or {original["waveform_sha256"], original["replay_sha256"],
                                                    a[key]["hash"], b[key]["input_sha256"]} != {digest(path)}):
            raise ValueError(f"Original capture or word clock changed for {key}")
        text = original["tagged_text"]
        script = tuple(words(MARKUP.sub("", text)))
        if script in human_scripts:
            raise ValueError("Native transfer speakers must read held scripts")
        audio, rate = soundfile.read(path, dtype="float32")
        if audio.ndim != 1 or rate != 24000 or len(audio) != original["replay_samples"]:
            raise ValueError("Expected the archived original 24 kHz waveform")
        limits = [item["end_s"] for item in clocks(list(script), a[key], b[key], len(audio) / rate).values()]
        word_end = max(limits) if None not in limits and max(limits) - min(limits) <= plan["maximum_word_clock_gap_s"] else None
        history = native_history(original, path.with_suffix(".safetensors"), lookahead)
        phrase = Phrase(key, "pinned-clone", script, final_cue(text), audio, rate, history[0], word_end)
        view, old_model = "cursor_and_frames", report["views"]["cursor_and_frames"]
        old_cross = probability(history, old, view) >= old_model["threshold"]
        new_cross = posterior(phrase, model) >= threshold
        rows.append({"id": key, "terminal_cue": phrase.terminal_cue, "duration_s": phrase.duration,
                     "independent_word_end_s": word_end, "old": decision(phrase, old_cross),
                     "human_audio": decision(phrase, new_cross), "concordant": decision(phrase, old_cross & new_cross)})
    return {"voice_sha256": identity["voice_sha256"], "rows": rows,
            "two_clock_clips": sum(row["independent_word_end_s"] is not None for row in rows),
            "summary": {arm: summarize([row[arm] for row in rows]) for arm in ("old", "human_audio", "concordant")}}


def main(args):
    groups = human_groups(args.plan, args.plan_sha256, args.capture, args.capture_sha256)
    model = fit(groups["train"])
    print(f"1/3 Fitted causal audio completion on {len(groups['train'])} publisher-annotated human takes", flush=True)
    scores = {part: [posterior(row, model) for row in rows] for part, rows in groups.items() if part != "train"}
    threshold = calibrate(groups["validation"], scores["validation"])
    args.out.mkdir(mode=0o700)
    checkpoint = args.out / "cue-completion.npz"
    np.savez(checkpoint, threshold=threshold, **model)
    outputs = {}
    for part, probabilities in scores.items():
        decisions = [{"id": row.name, "terminal_cue": row.terminal_cue, "publisher_end_s": row.target,
                      **decision(row, values >= threshold)}
                     for row, values in zip(groups[part], probabilities, strict=True)]
        outputs[part] = {"breakdown": dict(Counter(row.terminal_cue or "plain" for row in groups[part])),
                         "summary": summarize(decisions), "rows": decisions}
    print(f"2/3 Calibrated and sealed {len(groups['heldout'])} disjoint human test takes", flush=True)
    scripts = {row.script for rows in groups.values() for row in rows}
    transfer = native_transfer(args.native, args.native_sha256, model, threshold, scripts)
    write_json(args.out / "comparison.json", {
        "scope": "Causal completion forecasts on original PCM, including publisher-annotated terminal laughter. Native audio remains untouched.",
        "sources": {"human_plan": args.plan_sha256, "human_pcm": args.capture_sha256, "native": args.native_sha256},
        "checkpoint_sha256": digest(checkpoint), "threshold": threshold, "training": len(groups["train"]),
        "human": outputs, "native": transfer,
    })
    print(f"3/3 Scored transfer on {len(transfer['rows'])} archived native Talker takes", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("plan", "capture", "native", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("plan-sha256", "capture-sha256", "native-sha256"):
        parser.add_argument(f"--{name}", required=True)
    main(parser.parse_args())
