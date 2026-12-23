"""Measure native Silero draft and commit decisions on pinned CANDOR v1 WAVs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from training_suite.sophon_vad import SileroSpeechProbability, SophonVoiceBoundaries


SUBSETS = {
    "candor_pause_handling": ("pause.json", "[PAUSE]", 216),
    "candor_turn_taking": ("turn_taking.json", "[TURN-TAKING]", 119),
}
FRAME_BYTES = 640
FRAME_SECONDS = 0.02
TRAILING_FRAMES = 100
POLICY_MS = (512, 768, 1024, 1280)
SOLO_POLICY = "solo_vad_hold"


def load_cohort(path, expected_hash):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError("the frozen CANDOR cohort changed")
    cohort = json.loads(path.read_text())
    expected = {(subset, number) for subset, (_, _, count) in SUBSETS.items() for number in range(1, count + 1)}
    actual = [(row["subset"], row["case"]) for row in cohort["cases"]]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("CANDOR replay needs the full, unique 335-recording inventory")
    return cohort


def load_recording(folder, row):
    annotation, marker, _ = SUBSETS[row["subset"]]
    audio = folder / "input.wav"
    labels = folder / annotation
    if (hashlib.sha256(audio.read_bytes()).hexdigest() != row["input_sha256"] or
            hashlib.sha256(labels.read_bytes()).hexdigest() != row["annotation_sha256"]):
        raise ValueError(f"the frozen CANDOR input changed for {folder}")
    pcm = subprocess.check_output([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(audio),
        "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
    ])
    annotations = json.loads(labels.read_text())
    if (not pcm or len(pcm) % 2 or not annotations
            or (marker == "[TURN-TAKING]" and len(annotations) != 1)):
        raise ValueError(f"invalid CANDOR recording or annotation count for {folder}")
    for label in annotations:
        start, end = label["timestamp"]
        if label["text"] != marker or not 0 <= start <= end <= len(pcm) / 32_000 + .02:
            raise ValueError(f"invalid CANDOR annotation for {folder}")
    return audio, pcm, annotations


def verified(root, name, inventory):
    data = (root / name).read_bytes()
    identity = inventory[name]
    if len(data) != identity["size"] or hashlib.sha256(data).hexdigest() != identity["sha256"]:
        raise ValueError(f"CANDOR input changed: {name}")
    return data


def load_solo_policy(path, expected_hash):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError("the caller VAD policy digest changed")
    policy = json.loads(data)
    if policy["schema"] != "prism-solo-vad-hold-probe.v1" or policy["window_ms"] != [320, 960, 1920]:
        raise ValueError("unsupported caller VAD policy features")
    mean, scale = (np.asarray(policy[name], dtype=np.float64) for name in ("mean", "scale"))
    first, last = (np.asarray(value, dtype=np.float64) for value in policy["weights"])
    bias, output_bias = (np.asarray(value, dtype=np.float64) for value in policy["biases"])
    threshold = float(policy["minimum_release_probability"])
    if (mean.shape, scale.shape, first.shape, last.shape, bias.shape, output_bias.shape) != (
        (3,), (3,), (3, 64), (64, 1), (64,), (1,),
    ) or any(not np.isfinite(value).all() for value in (mean, scale, first, last, bias, output_bias)):
        raise ValueError("invalid caller VAD policy tensors")
    if (scale <= 0).any() or not 0 < threshold < 1:
        raise ValueError("invalid caller VAD release threshold or scale")
    logit_threshold = np.log(threshold) - np.log1p(-threshold)

    def hold(activity):
        hidden = np.maximum(0, ((np.asarray(activity) - mean) / scale) @ first + bias)
        return bool((hidden @ last + output_bias)[0] < logit_threshold)

    return hold


def measure(pcm, model, hold_decision=None):
    probability = SileroSpeechProbability(model)
    scores = []
    policies = {delay: SophonVoiceBoundaries(lambda _pcm: scores, commit_silence_ms=delay) for delay in POLICY_MS}
    if hold_decision is not None:
        policies[SOLO_POLICY] = SophonVoiceBoundaries(lambda _pcm: scores, hold_decision=hold_decision)
    data = pcm.ljust((len(pcm) + FRAME_BYTES - 1) // FRAME_BYTES * FRAME_BYTES, b"\x00")
    data += bytes(TRAILING_FRAMES * FRAME_BYTES)
    events = {delay: [] for delay in policies}
    for offset in range(0, len(data), FRAME_BYTES):
        frame = data[offset:offset + FRAME_BYTES]
        seq = offset // FRAME_BYTES
        scores = probability(frame)
        for delay, detector in policies.items():
            events[delay].extend(detector.feed(seq, frame))
    return {
        delay: {kind: [round((event.detected_at_seq + 1) * FRAME_SECONDS, 3)
                       for event in boundaries if event.kind == kind]
                for kind in ("commit", "draft", "speech_resumed")}
        for delay, boundaries in events.items()
    }


def scan(root, model, inventory, hold_decision=None):
    results = []
    for subset, (labels, expected, count) in SUBSETS.items():
        names = sorted(name for name in inventory if name.startswith(subset + "/") and name.endswith("/" + labels))
        if len(names) != count:
            raise ValueError(f"incomplete pinned CANDOR subset: {subset}")
        for name in names:
            folder = Path(name).parent
            wav = verified(root, str(folder / "input.wav"), inventory)
            # Match the native duplex replay conversion for float and integer WAV fixtures.
            pcm = subprocess.check_output(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0",
                                           "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"], input=wav)
            if not pcm or len(pcm) % 2:
                raise ValueError(f"invalid decoded audio: {folder}")
            duration = len(pcm) / 32_000
            intervals = []
            for row in json.loads(verified(root, name, inventory)):
                start, stop = row["timestamp"]
                if row["text"] != expected or not 0 <= start <= stop <= duration + FRAME_SECONDS:
                    raise ValueError(f"invalid benchmark annotation: {name}")
                intervals.append((start, stop))
            if not intervals or subset == "candor_turn_taking" and len(intervals) != 1:
                raise ValueError(f"unexpected annotation count: {name}")
            results.append({"subset": subset, "id": folder.name, "intervals": intervals,
                            "recording_duration_s": duration, "policies": measure(pcm, model, hold_decision)})
    return results


def summarize(records, policy_names=POLICY_MS):
    pauses = [row for row in records if row["subset"] == "candor_pause_handling"]
    endings = [row for row in records if row["subset"] == "candor_turn_taking"]
    statistics = {}
    for delay in policy_names:
        premature = [[any(start <= clock < stop for clock in row["policies"][delay]["commit"])
                      for start, stop in row["intervals"]] for row in pauses]
        first_commit = [min(row["policies"][delay]["commit"], default=None) for row in endings]
        timing = [clock - row["intervals"][0][0]
                  for row, clock in zip(endings, first_commit, strict=True) if clock is not None]
        late = [sample for sample in timing if sample >= 0]
        statistics[delay] = {
            "pause_clips": len(pauses), "annotated_pauses": sum(map(len, premature)),
            "pause_clips_with_early_commit": sum(any(row) for row in premature),
            "pause_intervals_with_early_commit": sum(sum(row) for row in premature),
            "clean_turn_clips": len(endings), "turn_clips_without_commit": first_commit.count(None),
            "first_commits_before_annotation": len(timing) - len(late),
            "on_time_or_later_first_commits": len(late),
            "on_time_or_later_latency_p50_ms": round(float(np.median(late) * 1000), 2) if late else None,
            "on_time_or_later_latency_p95_ms": round(float(np.quantile(late, .95) * 1000), 2) if late else None,
        }
    return statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--vad", type=Path, required=True)
    parser.add_argument("--solo-vad-policy", type=Path, help="Optional pinned caller-only hold policy for offline comparison")
    parser.add_argument("--solo-vad-policy-sha256")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.solo_vad_policy) != bool(args.solo_vad_policy_sha256):
        parser.error("the caller-only hold policy and SHA-256 are required together")
    inventory_data = args.inventory.read_bytes()
    receipt = json.loads(inventory_data)
    if receipt["repository"] != "betterup/candor-full-duplex-bench":
        raise ValueError("expected the licensed CANDOR v1 source inventory")
    files = {row["file"]: row for row in receipt["files"]}
    report = {"scope": "offline boundary policy on CANDOR v1 annotated inputs",
              "dataset": receipt["repository"], "revision": receipt["revision"],
              "inventory_sha256": hashlib.sha256(inventory_data).hexdigest(),
              "vad_sha256": hashlib.sha256(args.vad.read_bytes()).hexdigest(),
              "timing_basis": "end of received 20 ms frame, before model dispatch or output",
              "trailing_audio_ms": int(TRAILING_FRAMES * FRAME_SECONDS * 1000)}
    hold = load_solo_policy(args.solo_vad_policy, args.solo_vad_policy_sha256) if args.solo_vad_policy else None
    records = scan(args.root, args.vad, files, hold)
    report["policies"] = summarize(records, (*POLICY_MS, SOLO_POLICY) if hold is not None else POLICY_MS)
    if hold is not None:
        report["solo_vad_policy_sha256"] = args.solo_vad_policy_sha256
        report["solo_vad_hold_ms"] = 1280
    report["cases"] = records
    with args.out.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
