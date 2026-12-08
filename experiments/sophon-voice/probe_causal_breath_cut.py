"""Screen a packet-local opening edit on recorded native streams and arrival clocks."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np
import soundfile

from audit_opening_breath import digest, read_pinned, write_json


RATE = 24_000
MAX_PREFIX = 19_200
MIN_PREFIX = 3_840
PACKET_MARGIN = 480
CUT_SAMPLES = 3_840
AFTER_CUT = 2_880
LEXICAL_GUARD = 4_800
FEATURE_WINDOW = 1_920
BANDS = np.array([0, 250, 700, 2_000, 6_000, RATE // 2 + 1])


def features(audio, stop):
    """Use three 80 ms windows ending at the current packet's available boundary."""
    parts = []
    for end in range(stop - 2 * FEATURE_WINDOW, stop + 1, FEATURE_WINDOW):
        window = audio[end - FEATURE_WINDOW:end].astype(np.float64) / 32768
        centered = window - window.mean()
        spectrum = np.abs(np.fft.rfft(centered * np.hanning(FEATURE_WINDOW))) ** 2 + 1e-10
        frequency = np.fft.rfftfreq(FEATURE_WINDOW, 1 / RATE)
        band_power = np.array([spectrum[(frequency >= left) & (frequency < right)].sum()
                               for left, right in zip(BANDS[:-1], BANDS[1:], strict=True)])
        periodicity = np.fft.irfft(np.abs(np.fft.rfft(centered, n=2 * FEATURE_WINDOW)) ** 2)
        parts.extend((np.log(np.mean(window ** 2) + 1e-10), np.mean(np.signbit(window[1:]) != np.signbit(window[:-1])),
                      periodicity[52:344].max() / max(periodicity[0], 1e-10),
                      np.exp(np.log(spectrum).mean()) / spectrum.mean(), *np.log(band_power / band_power.sum())))
    return parts


def opportunities(audio, packets):
    start = 0
    for index, packet in enumerate(packets):
        stop = start + packet["samples"]
        cut_start = start + PACKET_MARGIN
        cut_end = cut_start + CUT_SAMPLES
        if start >= MIN_PREFIX and stop <= MAX_PREFIX and cut_end + AFTER_CUT <= stop:
            # The entire observation is available on this packet arrival.
            yield index, cut_start, cut_end, features(audio, cut_end + AFTER_CUT)
        start = stop


def prepare(panel):
    prepared = []
    for row in panel:
        path = Path(row["waveform"])
        if digest(path) != row["waveform_sha256"]:
            raise ValueError(f"native waveform changed: {row['id']}")
        audio, rate = soundfile.read(path, dtype="int16")
        packets = row["rx"]
        if (rate != RATE or audio.ndim != 1 or sum(packet["samples"] for packet in packets) != len(audio)
                or any(left["seconds"] > right["seconds"] for left, right in zip(packets, packets[1:]))):
            raise ValueError(f"native PCM and packet clocks differ: {row['id']}")
        prepared.append((row, list(opportunities(audio, packets))))
    return prepared


def eligible(row, cut_end):
    word_clock = row["word_emission_s"]
    return word_clock is not None and cut_end <= round(word_clock * RATE) - LEXICAL_GUARD


def propose(prepared, model, threshold, *, static=False):
    result = []
    for row, choices in prepared:
        scores = model.predict_proba([choice[3] for choice in choices])[:, 1].tolist() if choices else []
        # Only the first accepted packet can be edited. Other cues and canceled turns bypass the probe.
        chosen = next(((*choice[:3], probability) for choice, probability in zip(choices, scores, strict=True)
                       if row["role"] == "opening" and (static or probability >= threshold)), None)
        result.append((row, chosen))
    return result


def word_playback(packets, word_sample, chosen, prefill_ms):
    buffered = 0
    arrivals = []
    for index, packet in enumerate(packets):
        count = packet["samples"] - (CUT_SAMPLES if chosen and index == chosen[0] else 0)
        arrivals.append((packet["seconds"], count))
    first_ready = min(arrivals[-1][0], arrivals[0][0] + prefill_ms / 1000)
    for arrival, count in arrivals:
        buffered += count
        if buffered >= prefill_ms * RATE // 1000:
            first_ready = min(first_ready, arrival)
            break
    if chosen and word_sample >= chosen[2]:
        word_sample -= CUT_SAMPLES
    played_at, samples = first_ready, 0
    gap = 0.
    for arrival, count in arrivals:
        gap += max(0., arrival - played_at)
        played_at = max(played_at, arrival)
        if samples <= word_sample < samples + count:
            return played_at + (word_sample - samples) / RATE, gap
        played_at += count / RATE
        samples += count
    return None, None


def score(results, prefill_ms):
    cases = []
    for row, choice in results:
        word = row["word_emission_s"]
        safe = choice is not None and eligible(row, choice[2])
        # The word and packet deadlines are independent estimates. Run the simulation only on
        # cases where the proposed cut leaves the protected lexical region intact.
        advance = extra_gap = None
        if safe:
            sample = round(word * RATE)
            stock, stock_gap = word_playback(row["rx"], sample, None, prefill_ms)
            candidate, gap = word_playback(row["rx"], sample, choice, prefill_ms)
            if stock is not None and candidate is not None:
                advance, extra_gap = stock - candidate, gap - stock_gap
        cases.append({"id": row["id"], "role": row["role"], "word_emission_s": word, "cut": choice,
                      "cut_inside_guard": choice is not None and word is not None and not safe,
                      "cut_without_confirmed_clock": choice is not None and word is None,
                      "modeled_word_advance_s": advance, "modeled_gap_added_s": extra_gap})
    advances = [row["modeled_word_advance_s"] for row in cases if row["modeled_word_advance_s"] is not None]
    return {"cases": len(cases), "cuts": sum(row["cut"] is not None for row in cases),
            "cuts_inside_guard": sum(row["cut_inside_guard"] for row in cases),
            "cuts_without_confirmed_clock": sum(row["cut_without_confirmed_clock"] for row in cases),
            "audible_word_advances_modeled": len(advances), "median_modeled_word_advance_s": median(advances) if advances else None,
            "rows": cases}


def run(args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    trial = {name: read_pinned(getattr(args, name), getattr(args, f"{name}_sha256"))["rows"]
             for name in ("train", "calibration", "holdout")}
    families = [set(row["family"] for row in rows) for rows in trial.values()]
    if len(set.union(*families)) != sum(map(len, families)):
        raise ValueError("training, calibration and held-out spoken content must be disjoint")
    train = prepare(trial["train"])
    samples = [(feature, row["role"] == "opening" and eligible(row, end)) for row, choices in train
               if row["word_emission_s"] is not None for _, _, end, feature in choices]
    x, y = zip(*samples, strict=True)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", random_state=0))
    model.fit(x, y)
    calibration = prepare(trial["calibration"])
    threshold = 1.01
    for value in np.linspace(.5, 1, 51):
        result = score(propose(calibration, model, float(value)), args.prefill_ms)
        if not result["cuts_inside_guard"] and not result["cuts_without_confirmed_clock"]:
            threshold = float(value)
            break
    holdout = prepare(trial["holdout"])
    write_json(args.out, {"scope": "Causal packet-boundary screening on saved PCM with ideal FIFO playout estimates.",
                          "guard_samples": LEXICAL_GUARD, "cut_length_samples": CUT_SAMPLES, "prefill_ms": args.prefill_ms,
                          "training_samples": len(samples), "training_safe": sum(y), "threshold": threshold,
                          "training_hash": args.train_sha256, "calibration_hash": args.calibration_sha256,
                          "holdout_hash": args.holdout_sha256,
                          "calibration": score(propose(calibration, model, threshold), args.prefill_ms),
                          "learned": score(propose(holdout, model, threshold), args.prefill_ms),
                          "fixed": score(propose(holdout, model, 0, static=True), args.prefill_ms)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "calibration", "holdout"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--prefill-ms", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.prefill_ms <= 2000:
        parser.error("playback prefill must be between 0 and 2000 ms")
    run(args)
