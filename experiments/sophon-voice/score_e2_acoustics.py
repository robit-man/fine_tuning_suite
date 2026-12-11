"""Measure paired speaker similarity, pitch and voicing on E2 oracle audio."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
from statistics import median
import wave

from hift_reference_oracle import SAMPLE_RATE, sha256, verify


def run(args):
    import librosa
    import numpy as np
    import onnxruntime as ort
    import torch
    import torchaudio.compliance.kaldi as kaldi
    from torchaudio.functional import resample

    if torch.cuda.is_available():
        raise RuntimeError("acoustic scoring requires explicitly scoped CPU execution")
    verify(args.speaker_model, args.speaker_model_sha256)
    torch.set_num_threads(3)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    speaker = ort.InferenceSession(str(args.speaker_model), sess_options=options, providers=["CPUExecutionProvider"])
    model_input = speaker.get_inputs()[0].name
    hop = 240

    def describe(path, digest):
        verify(path, digest)
        with wave.open(str(path), "rb") as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                raise ValueError("oracle scoring requires 24 kHz mono PCM16")
            signal = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(np.float32) / 32768
        speech = resample(torch.from_numpy(signal[None]), SAMPLE_RATE, 16_000)
        features = kaldi.fbank(speech, num_mel_bins=80, dither=0, sample_frequency=16_000)
        features -= features.mean(0, keepdim=True)
        vector, = speaker.run(None, {model_input: features[None].numpy()})
        voiceprint = vector.reshape(-1)
        voiceprint /= np.linalg.norm(voiceprint)
        pitch, voiced, _ = librosa.pyin(signal, fmin=65, fmax=500, sr=SAMPLE_RATE, frame_length=1024, hop_length=hop)
        energy = librosa.feature.rms(y=signal, frame_length=1024, hop_length=hop)[0]
        return voiceprint, pitch, voiced, 20 * np.log10(np.maximum(energy, 1e-4))

    def compare(source, render):
        source_vector, source_pitch, source_voiced, source_energy = source
        render_vector, render_pitch, render_voiced, render_energy = render
        frames = min(len(source_pitch), len(render_pitch))
        jointly_voiced = source_voiced[:frames] & render_voiced[:frames]
        union = source_voiced[:frames] | render_voiced[:frames]
        metrics = {
            "speaker_cosine": float(source_vector @ render_vector),
            "voiced_intersection_over_union": None,
            "median_absolute_pitch_semitones": None,
            "median_loudness_contour_error_db": None,
        }
        if union.any():
            metrics["voiced_intersection_over_union"] = float(jointly_voiced.sum() / union.sum())
            source_db, render_db = source_energy[:frames][union], render_energy[:frames][union]
            loudness_error = np.abs((source_db - np.median(source_db)) - (render_db - np.median(render_db)))
            metrics["median_loudness_contour_error_db"] = float(np.median(loudness_error))
        if jointly_voiced.any():
            pitch_error = np.abs(12 * np.log2(render_pitch[:frames][jointly_voiced]
                                             / source_pitch[:frames][jointly_voiced]))
            metrics["median_absolute_pitch_semitones"] = float(np.median(pitch_error))
        return metrics

    def read_renders(path):
        plan = json.loads((path / "run.json").read_bytes())
        rows = [json.loads(line) for line in (path / "waveforms.jsonl").read_text().splitlines()]
        if not (path / "completed").is_file() or [row["id"] for row in rows] != plan["cases"]:
            raise ValueError(f"incomplete render receipt at {path}")
        return {row["id"]: row for row in rows}

    cases = read_renders(args.renders)
    controls = read_renders(args.hift_reference) if args.hift_reference else None
    args.out.mkdir(mode=0o700)
    rows = []
    for row in cases.values():
        inputs = [(args.renders, row["arms"])]
        if controls is not None:
            control = controls[row["id"]]
            if control["source_sha256"] != row["source_sha256"] or control["speaker"] != row["speaker"]:
                raise ValueError("acoustic control speaker or source waveform changed")
            inputs.append((args.hift_reference, control["arms"]))
        reference = describe(Path(row["source"]), row["source_sha256"])
        candidates = {}
        for base, items in inputs:
            for label, item in items.items():
                if Path(item["file"]).name != item["file"] or label in candidates:
                    raise ValueError("unexpected acoustic score filename or duplicate arm")
                candidates[label] = compare(reference, describe(base / item["file"], item["sha256"]))
        rows.append({"id": row["id"], "speaker": row["speaker"], "arms": candidates})
        print(f"{len(rows)}/{len(cases)} {row['id']}", flush=True)
    (args.out / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    arms, valid_cases = {}, {}
    for label, metrics in rows[0]["arms"].items():
        arms[label], valid_cases[label] = {}, {}
        for metric in metrics:
            measured = [value for row in rows if (value := row["arms"][label][metric]) is not None]
            arms[label][metric] = median(measured) if measured else None
            valid_cases[label][metric] = len(measured)
    report = {
        "scope": "matched reconstructed human utterances and same-speaker enrollment probes",
        "cases": len(rows), "device": "CPUExecutionProvider", "speaker_model_sha256": args.speaker_model_sha256,
        "render_ledger_sha256": sha256(args.renders / "waveforms.jsonl"),
        "hift_reference_ledger_sha256": sha256(args.hift_reference / "waveforms.jsonl") if args.hift_reference else None,
        "tools": {name: importlib.metadata.version(name) for name in ("librosa", "onnxruntime", "torchaudio")},
        "pitch_method": {"algorithm": "pYIN", "fmin_hz": 65, "fmax_hz": 500, "hop_samples": hop},
        "median_case_metrics": arms,
        "valid_cases_per_metric": valid_cases,
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("renders", "speaker-model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--hift-reference", type=Path, help="additional paired controls rendered in a separate run")
    parser.add_argument("--speaker-model-sha256", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
