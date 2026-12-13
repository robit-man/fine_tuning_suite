"""Fit quiet-caller detection on offline mixtures with a synchronized playback reference."""

from argparse import ArgumentParser
from math import gcd
from pathlib import Path
from statistics import median
import wave

import numpy as np
from scipy.signal import lfilter, resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, read_pinned, write_json
from fit_acoustic_playback_echo import load_capture
from training_suite.sophon_vad import SileroSpeechProbability, SophonVoiceBoundaries


RATE = 16000
FRAME = 512
PACKET = 320
START_FRAME = 32
SIGNAL_FRAMES = 112
GAIN_LIMIT = 24
LEVELS = (8, 16)
MODES = ("quiet", "overlap")


def pcm(values):
    return np.rint(values * 32768).clip(-32768, 32767).astype("<i2").tobytes()


def human_audio(spec):
    source = Path(spec["path"])
    if digest(source) != spec["sha256"]:
        raise ValueError(f"Caller audio changed since registration for {source}")
    with wave.open(str(source), "rb") as track:
        if track.getnchannels() != 1 or track.getsampwidth() != 2:
            raise ValueError(f"Expected mono PCM16 caller audio for {source}")
        rate = track.getframerate()
        samples = np.frombuffer(track.readframes(track.getnframes()), dtype="<i2") / 32768
    factor = gcd(rate, RATE)
    samples = resample_poly(samples, RATE // factor, rate // factor)
    # Use the source region from first detectable energy. Targets use only the clean stem.
    blocks = samples[:len(samples) // FRAME * FRAME].reshape(-1, FRAME)
    rms = np.sqrt(np.mean(blocks ** 2, axis=1))
    active = np.flatnonzero(rms > np.quantile(rms, 0.9) * 0.2)
    if not active.size:
        raise ValueError(f"No clean speech region in {source}")
    start = max(0, active[0] - 1)
    stop = min(active[-1] + 1, start + SIGNAL_FRAMES)
    signal = blocks[start:stop].ravel()
    activity = rms[start:stop] > np.quantile(rms, 0.9) * 0.2
    return signal, activity


def read_features(detector, audio, estimate, *, echo_similarity=False):
    chunks = audio.reshape(-1, FRAME)
    energy = np.mean(chunks ** 2, axis=1)
    # Fixed causal envelope with a slower decay keeps pauses at a consistent gain.
    peak = 0.0
    envelope = []
    for power in energy:
        peak = max(power, 0.9 * peak)
        envelope.append(peak)
    gain = np.clip(0.04 / np.sqrt(np.maximum(envelope, 1e-8)), 1, GAIN_LIMIT)
    detector.reset()
    raw = np.asarray(detector(pcm(audio)))
    detector.reset()
    normalized = np.asarray(detector(pcm((chunks * gain[:, None]).ravel())))
    echo_frames = estimate.reshape(-1, FRAME)
    echo = np.mean(echo_frames ** 2, axis=1)
    odds = [np.log(np.clip(p, 1e-5, 1) / np.clip(1 - p, 1e-5, 1)) for p in (raw, normalized)]
    components = [*odds, np.log10(energy + 1e-9), np.log10(echo + 1e-9), np.log(gain)]
    if echo_similarity:
        similarities = []
        for lag in (-32, -16, 0, 16, 32):
            # Both aligned views are contained in the current acoustic frame.
            residual = chunks[:, max(0, lag):FRAME + min(0, lag)]
            playback = echo_frames[:, max(0, -lag):FRAME - max(0, lag)]
            product = np.linalg.norm(residual, axis=1) * np.linalg.norm(playback, axis=1)
            similarities.append(np.abs(np.sum(residual * playback, axis=1)) / np.maximum(product, 1e-9))
        components.append(np.max(similarities, axis=0))
    return np.column_stack(components), raw


def observations(detector, room, echo, callers, mode, *, echo_similarity=False, adjust_echo=None):
    target_noise = max(np.sqrt(np.mean(room[:FRAME * 8] ** 2)), 1e-4)
    if mode == "quiet":
        room = np.resize(room[:FRAME * 16], room.shape)
        echo = np.zeros_like(echo)
    def extract(microphone):
        estimate = adjust_echo(microphone, echo) if adjust_echo else echo
        return read_features(detector, microphone - estimate, estimate, echo_similarity=echo_similarity)

    features, stock = extract(room)
    yield {"kind": mode, "sample": None, "level_db": None}, features, stock, np.zeros(len(stock), dtype=bool)
    for spec, clean, active in callers:
        for level in LEVELS:
            mixed = room.copy()
            start = START_FRAME * FRAME
            scale = target_noise * 10 ** (level / 20) / np.sqrt(np.mean(clean ** 2))
            mixed[start:start + len(clean)] += clean * scale
            features, stock = extract(mixed)
            labels = np.zeros(len(stock), dtype=bool)
            labels[START_FRAME:START_FRAME + len(active)] = active
            yield {"kind": mode, "sample": spec["id"], "style": spec["style"], "level_db": level}, features, stock, labels


def record_turn(scores, active, *, continuation=None, playback_active=None):
    # Preserve the native 20 ms transport and 32 ms score clocks, with room after the caller ends.
    if (continuation is None) != (playback_active is None):
        raise ValueError("Continuation scoring requires synchronized playback activity")
    pending = 0
    speaking = False

    def speech_state(value):
        nonlocal speaking
        speaking = value

    def probabilities(_):
        nonlocal pending
        pending += PACKET
        frames, pending = divmod(pending, FRAME)
        for _ in range(frames):
            score = next(scores, 0.0)
            if continuation is None:
                yield score
                continue
            supported = next(continuation, False)
            play = next(playback_active, False)
            yield 0.0 if speaking and play and not supported else score

    scores = iter(scores)
    if continuation is not None:
        continuation = iter(continuation)
        playback_active = iter(playback_active)
    policy = SophonVoiceBoundaries(probabilities, on_speech_state=speech_state)
    payload = bytes(PACKET * 2)
    events = [event for seq in range((len(active) * FRAME + RATE) // PACKET) for event in policy.feed(seq, payload)]
    starts = [event.detected_at_seq for event in events if event.kind == "speech_started"]
    commits = [event.through_seq for event in events if event.kind == "commit"]
    expected = np.flatnonzero(active)
    offset_ms = int(expected[0]) * 32 if expected.size else None
    onset_ms = (starts[0] + 1) * 20 - offset_ms if starts and offset_ms is not None else None
    tail_ms = (commits[-1] + 1) * 20 - (int(expected[-1]) + 1) * 32 if commits and expected.size else None
    return {"onsets": len(starts), "commits": len(commits), "onset_after_caller_ms": onset_ms,
            "committed_tail_offset_ms": tail_ms}


def complete(result):
    onset, tail = result["onset_after_caller_ms"], result["committed_tail_offset_ms"]
    return result["commits"] == result["onsets"] == 1 and onset is not None and onset >= 0 and tail is not None and abs(tail) <= 160


def summarize(rows):
    callers = [row for row in rows if row["sample"] is not None]
    controls = [row for row in rows if row["sample"] is None]
    arms = {}
    for arm in ("stock", "candidate"):
        successful = [row[arm] for row in callers if complete(row[arm])]
        arms[arm] = {"complete": len(successful), "no_onset": sum(row[arm]["onsets"] == 0 for row in callers),
                     "multiple_onsets": sum(row[arm]["onsets"] > 1 for row in callers),
                     "control_onsets": sum(row[arm]["onsets"] for row in controls),
                     "median_complete_onset_ms": median([row["onset_after_caller_ms"] for row in successful]) if successful else None}
    return {"callers": len(callers), "controls": len(controls), **arms}


def run(args):
    plan = read_pinned(args.registration, args.sha256)
    assets = plan["assets"]
    echo = read_pinned(Path(assets["echo"]["path"]), assets["echo"]["sha256"])
    echo_root = Path(assets["echo"]["path"]).parent
    weights = Path(assets["weights"]["path"])
    if digest(weights) != assets["weights"]["sha256"]:
        raise ValueError("The registered echo filter changed")
    taps = np.load(weights, allow_pickle=False)
    detector = SileroSpeechProbability(Path(assets["silero"]["path"]), expected_sha256=assets["silero"]["sha256"])

    roles = ("train", "calibration", "held")
    for key in ("speaker", "script", "sha256"):
        groups = [{row[key] for row in plan[role]} for role in roles]
        if not all(groups) or sum(map(len, groups)) != len(set.union(*groups)):
            raise ValueError(f"Register nonempty and disjoint caller roles by {key}")

    def cases(role, takes):
        callers = [(row, *human_audio(row)) for row in plan[role]]
        for take in takes:
            ref, room, _, metadata = load_capture(echo_root, take, echo, len(taps))
            size = len(ref) // FRAME * FRAME
            if metadata["playback_start_sample"] < FRAME * 16 or size < (START_FRAME + SIGNAL_FRAMES) * FRAME:
                raise ValueError("Capture needs a quiet lead-in and enough synchronized audio for the caller")
            estimate = lfilter(taps, [1.0], ref[:size])
            for mode in MODES:
                for info, x, stock, y in observations(detector, room[:size], estimate, callers, mode):
                    yield {**info, "capture_sha256": metadata["capture_sha256"]}, x, stock, y

    fitting = list(cases("train", echo["fit"]))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.4, max_iter=300, class_weight="balanced"))
    model.fit(np.concatenate([x for _, x, _, _ in fitting]), np.concatenate([y for _, _, _, y in fitting]))
    print(f"trained on {len(fitting)} registered offline cases", flush=True)

    def predictions(role, takes):
        return [(info, model.predict_proba(x)[:, 1], stock, y) for info, x, stock, y in cases(role, takes)]

    calibration = predictions("calibration", echo["fit"])
    controls = [item for item in calibration if item[0]["sample"] is None]
    callers = [item for item in calibration if item[0]["sample"] is not None]
    eligible = []
    for threshold in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        if all(record_turn(p >= threshold, y)["onsets"] == 0 for _, p, _, y in controls):
            recovered = sum(complete(record_turn(p >= threshold, y)) for _, p, _, y in callers)
            eligible.append((recovered, threshold))
    if not eligible:
        write_json(args.out, {"registration_sha256": args.sha256, "result": "no eligible calibration threshold"})
        return
    recovered, threshold = max(eligible)
    print(f"calibrated {recovered}/{len(callers)} caller cases at threshold {threshold}", flush=True)
    results = [{**info, "stock": record_turn(stock, y), "candidate": record_turn(p >= threshold, y)}
               for info, p, stock, y in predictions("held", echo["held"])]
    scale, logistic = model.steps[0][1], model.steps[1][1]
    fit = {"center": scale.mean_.tolist(), "scale": scale.scale_.tolist(),
           "coef": logistic.coef_[0].tolist(), "intercept": logistic.intercept_.tolist()}
    write_json(args.out, {"registration_sha256": args.sha256, "threshold": threshold, "fit": fit,
                          "feature_order": ["raw_silero_log_odds", "normalized_silero_log_odds",
                                            "residual_log10_power", "echo_log10_power", "normalization_log_gain"],
                          "fitting_cases": len(fitting), "calibration_cases": len(calibration),
                          "calibration_complete": recovered,
                          "held_summary": {mode: summarize([row for row in results if row["kind"] == mode]) for mode in MODES},
                          "held": results})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
