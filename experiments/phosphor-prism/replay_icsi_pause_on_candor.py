"""Replay a frozen ICSI-trained turn-release policy on every CANDOR v1 waveform."""

import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np

from fit_icsi_causal_pause import FIXED_FAST, FIXED_HOLD, FRAME_BYTES, HISTORY, MODELS, pause_features, sections
from probe_prism_candor_boundaries import FRAME_SECONDS, TRAILING_FRAMES, summarize
from training_suite.sophon_vad import SileroSpeechProbability, SophonVoiceBoundaries


def frozen_head(spec):
    mean, scale, weights = (np.asarray(spec[key]) for key in ("mean", "scale", "weights"))
    intercept, cutoff = spec["intercept"], spec["cutoff"]
    if (mean.shape != scale.shape or mean.shape != weights.shape or (scale <= 0).any()
            or not all(np.isfinite(value).all() for value in (mean, scale, weights, intercept, cutoff))):
        raise ValueError("the fitted boundary head has invalid coefficients")

    def score(data):
        return float(np.dot((data - mean) / scale, weights) + intercept)

    return score, cutoff


def replay(pcm, vad, fitted, *, start_ms=256, fixed_windows=(FIXED_FAST, FIXED_HOLD), speech=None):
    if speech is None:
        speech = SileroSpeechProbability(vad)
    history = deque(maxlen=HISTORY)
    scores = []
    sequence = 0
    decisions = {name: [] for name in fitted}

    def hold(name):
        score, cutoff = fitted[name]

        def decide(activity):
            logit = score(pause_features(history, activity)[name])
            decisions[name].append({"received_frame": sequence, "release_logit": logit, "fast_release": logit >= cutoff})
            return logit < cutoff

        return decide

    detectors = {ms: SophonVoiceBoundaries(lambda _: scores, start_ms=start_ms, commit_silence_ms=ms)
                 for ms in fixed_windows}
    for name in fitted:
        detectors[name] = SophonVoiceBoundaries(lambda _: scores, start_ms=start_ms, commit_silence_ms=FIXED_FAST,
                                               hold_silence_ms=FIXED_HOLD, hold_decision=hold(name))
    observed = {key: {kind: [] for kind in ("commit", "draft", "speech_resumed")} for key in detectors}
    padded = pcm + bytes((-len(pcm)) % FRAME_BYTES + TRAILING_FRAMES * FRAME_BYTES)
    for sequence, frame in enumerate(sections(padded)):
        history.append(frame)
        scores = speech(frame)
        for key, detector in detectors.items():
            for event in detector.feed(sequence, frame):
                if event.kind in observed[key]:
                    observed[key][event.kind].append(round((event.detected_at_seq + 1) * FRAME_SECONDS, 3))
    return observed, decisions


def main():
    from replay_ornith_duplex_v1 import digest, load_cohort, load_recording

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "dataset", "manifest", "vad", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fit-sha256", "manifest-sha256"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    if digest(args.fit) != args.fit_sha256:
        raise ValueError("the ICSI fit differs from its frozen report")
    fit = json.loads(args.fit.read_text())
    vad_sha = digest(args.vad)
    if (fit["schema"] != "phosphor-icsi-causal-pause-v1" or fit["inputs"]["vad"] != vad_sha
            or (fit["fast_commit_ms"], fit["hold_commit_ms"]) != (FIXED_FAST, FIXED_HOLD)):
        raise ValueError("the raw replay needs the fitted policy's original VAD and release windows")
    fitted = {name: frozen_head(fit["models"][name]) for name in MODELS if name in fit["models"]}
    cohort = load_cohort(args.manifest, args.manifest_sha256)
    records = []
    for row in cohort["cases"]:
        _, pcm, labels = load_recording(args.dataset / row["subset"] / str(row["case"]), row)
        observed, decisions = replay(pcm, args.vad, fitted)
        records.append({"subset": row["subset"], "id": row["case"], "input_sha256": row["input_sha256"],
                        "intervals": [label["timestamp"] for label in labels], "policies": observed,
                        "release_decisions": decisions})
    outcomes = summarize(records, (FIXED_FAST, FIXED_HOLD, *fitted))
    report = {"scope": "offline causal boundary decisions on the 335 frozen CANDOR waveforms",
              "manifest_sha256": args.manifest_sha256, "fit_sha256": args.fit_sha256, "vad_sha256": vad_sha,
              "capture_clock": "end of the received PCM frame", "policies": outcomes, "cases": records}
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(outcomes), flush=True)


if __name__ == "__main__":
    main()
