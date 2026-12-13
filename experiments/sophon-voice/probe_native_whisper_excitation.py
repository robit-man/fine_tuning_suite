"""Test a native whisper hypothesis on pinned HiFT inputs and human reference speech."""

from argparse import ArgumentParser
from pathlib import Path
import re
from statistics import median
import wave

import librosa
import numpy as np
import soundfile
import torch

from audit_opening_breath import digest, read_pinned, write_json
from compare_native_vocoder_energy import load_model, vocode
from training_suite.evals.transcription import word_error_rate


RATE = 24000
HOP = 240
ARMS = ("original", "level_only", "without_periodic_pitch")


def active_voicing(samples):
    pitch, voiced, _ = librosa.pyin(samples, sr=RATE, fmin=65, fmax=475, frame_length=1536, hop_length=HOP)
    rms = librosa.feature.rms(y=samples, frame_length=1536, hop_length=HOP)[0]
    active = rms > max(float(np.quantile(rms, .9)) * .1, 1e-5)
    if not active.any():
        raise ValueError("The rendered clip had no measurable speech signal")
    return {"active_fraction_voiced": float(np.mean((voiced & np.isfinite(pitch))[active])),
            "rms_dbfs": float(10 * np.log10(max(np.mean(samples ** 2), 1e-12)))}


def read_audio(path, pin):
    path = Path(path)
    if digest(path) != pin:
        raise ValueError(f"Audio digest changed for {path.name}")
    pcm, rate = soundfile.read(path, dtype="float32")
    if rate != RATE or pcm.ndim != 1 or not np.isfinite(pcm).all():
        raise ValueError("Expect original mono 24 kHz audio")
    return pcm


def render_original(model, source, mel, seed):
    torch.manual_seed(seed)
    waveform, _ = vocode(model, source, mel)
    return waveform


def render_unvoiced(model, source, mel, seed):
    predictor = model.f0_predictor
    previous = predictor.forward

    def without_pitch(*args, **kwargs):
        return torch.zeros_like(previous(*args, **kwargs))

    predictor.forward = without_pitch
    try:
        return render_original(model, source, mel, seed)
    finally:
        predictor.forward = previous


def wav(path, samples):
    pcm = np.rint(np.clip(samples * 32768., -32768, 32767)).astype("<i2")
    with wave.open(str(path), "wb") as sink:
        sink.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        sink.writeframes(pcm.tobytes())
    return pcm.astype(np.float32) / 32768.


def capture(args, config):
    spec = {key: read_pinned(Path(source["path"]), source["sha256"]) for key, source in config["sources"].items()}
    audit = spec["native_audit"]
    archive = spec["vocoder"]
    if spec["mels"]["audit_sha256"] != config["sources"]["native_audit"]["sha256"]:
        raise ValueError("Native mels were generated with a different audit")
    torch.set_num_threads(2)
    model, source = load_model(Path(archive["upstream"]), audit, Path(archive["weights"]), archive["phase_seed"])
    mels = {row["id"]: row for row in spec["mels"]["rows"]}
    human = {row["id"]: row for row in spec["human"]["rows"]}
    args.out.mkdir(mode=0o700)
    mel_dir = Path(config["sources"]["mels"]["path"]).parent
    results = []
    ctc, whisper = [], []
    with torch.inference_mode():
        for index, key in enumerate(config["cases"], 1):
            row, reference = mels[key], human[key]
            if reference["style"] != "whisper" or row["paired_targets"] != [key]:
                raise ValueError(f"Mel record lost its paired whisper target for {key}")
            neutral, directed = (active_voicing(read_audio(reference[arm]["file"], reference[arm]["sha256"]))
                                 for arm in ("neutral", "directed"))
            mel_path = mel_dir / row["mel"]
            if digest(mel_path) != row["mel_sha256"]:
                raise ValueError(f"Original native mels changed for {key}")
            mel = torch.from_numpy(np.load(mel_path, allow_pickle=False)).float()
            if list(mel.shape) != row["mel_shape"] or not torch.isfinite(mel).all():
                raise ValueError(f"Unexpected mel geometry for {key}")
            seed = archive["phase_seed"] + index
            original = render_original(model, source, mel, seed)
            unvoiced = render_unvoiced(model, source, mel, seed)
            restored = render_original(model, source, mel, seed)
            torch.testing.assert_close(original, restored, atol=0, rtol=0)
            rendered = dict(zip(ARMS, (original, original * 10 ** (config["level_control_db"] / 20), unvoiced), strict=True))
            voices = {}
            for arm, samples in rendered.items():
                if samples.numel() != row["pcm_samples"]:
                    raise ValueError(f"Render changed the sample count for {key}/{arm}")
                identifier = f"{key}-{arm}"
                path = args.out / f"{identifier}.wav"
                pcm = wav(path, samples.numpy())
                checksum = digest(path)
                voices[arm] = {**active_voicing(pcm), "waveform_sha256": checksum, "samples": len(pcm)}
                ctc.append({"parent": identifier, "speaker": "stock", "review_stratum": arm, "annotation": reference["text"],
                            "playback": {"file": path.name, "sha256": checksum}})
                whisper.append({"id": identifier, "text": reference["text"], "file": path.name, "waveform_sha256": checksum,
                                "samples": len(pcm), "language": "en", "max_arrival_gap_ms": None})
            results.append({"id": key, "split": reference["split"], "actor": reference["actor"],
                            "reference": reference["text"], "human_neutral": neutral, "human_whisper": directed,
                            "arms": voices, "restoration_exact": True})
            print(f"{index}/{len(config['cases'])} {key}", flush=True)
    write_json(args.out / "ctc.json", {"review": ctc})
    write_json(args.out / "whisper.json", {"cases": whisper})
    write_json(args.out / "capture.json", {"registration_sha256": args.registration_sha256,
                                          "voice_sha256": spec["mels"]["voice_sha256"], "rows": results})


def score(args, config):
    capture_receipt = read_pinned(args.capture, args.capture_sha256)
    if capture_receipt["registration_sha256"] != args.registration_sha256:
        raise ValueError("The compiled audio used a different phonation plan")
    ctc = {row["parent"]: row for row in read_pinned(args.ctc, args.ctc_sha256)["rows"]}
    whisper = {row["id"]: row for row in read_pinned(args.whisper, args.whisper_sha256)["rows"]}
    rows = capture_receipt["rows"]
    expected = {f"{row['id']}-{arm}" for row in rows for arm in ARMS}
    if not ctc.keys() == whisper.keys() == expected or [row["id"] for row in rows] != config["cases"]:
        raise ValueError("Keep all rendered cases in the two-clock phonation comparison")
    for row in rows:
        human = row["human_whisper"]["active_fraction_voiced"] - row["human_neutral"]["active_fraction_voiced"]
        stock = row["arms"]["original"]["active_fraction_voiced"]
        # Use the same tokenization as the suite's word error scorer.
        total = len(re.findall(r"\w+", row["reference"].casefold()))
        for arm, properties in row["arms"].items():
            key = f"{row['id']}-{arm}"
            if properties["waveform_sha256"] != ctc[key]["hash"] or properties["waveform_sha256"] != whisper[key]["input_sha256"]:
                raise ValueError(f"Both word clocks must bind the original rendering for {key}")
            properties.update({"human_delta": human, "native_delta": properties["active_fraction_voiced"] - stock,
                               "ctc_edits": round(total * word_error_rate(row["reference"], ctc[key]["decoded"])),
                               "whisper_edits": round(total * word_error_rate(row["reference"], whisper[key]["transcript"])),
                               "reference_words": total})
    summary = {}
    for group in ("proposal", "transfer"):
        selected = [row for row in rows if row["split"] == group]
        summary[group] = {arm: {"cases": len(selected),
                                "median_native_delta": median(row["arms"][arm]["native_delta"] for row in selected),
                                "median_human_delta": median(row["arms"][arm]["human_delta"] for row in selected),
                                "mean_absolute_delta_error": sum(abs(row["arms"][arm]["native_delta"]
                                                                    - row["arms"][arm]["human_delta"]) for row in selected) / len(selected),
                                **{key: sum(row["arms"][arm][key] for row in selected)
                                   for key in ("ctc_edits", "whisper_edits", "reference_words")}} for arm in ARMS}
    baseline = summary["transfer"]["original"]
    intervention = summary["transfer"]["without_periodic_pitch"]
    advances = (intervention["mean_absolute_delta_error"] < baseline["mean_absolute_delta_error"]
                and all(intervention[name] - baseline[name] <= .015 * baseline["reference_words"]
                        for name in ("ctc_edits", "whisper_edits")))
    write_json(args.out, {"scope": config["scope"], "registration_sha256": args.registration_sha256,
                          "capture_sha256": args.capture_sha256, "ctc_sha256": args.ctc_sha256,
                          "whisper_sha256": args.whisper_sha256, "transfer_screen_pass": advances,
                          "summary": summary, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture_parser = commands.add_parser("capture")
    score_parser = commands.add_parser("score")
    for command in (capture_parser, score_parser):
        command.add_argument("--registration", type=Path, required=True)
        command.add_argument("--registration-sha256", required=True)
        command.add_argument("--out", type=Path, required=True)
    for field in ("capture", "ctc", "whisper"):
        score_parser.add_argument(f"--{field}", type=Path, required=True)
        score_parser.add_argument(f"--{field}-sha256", required=True)
    args = parser.parse_args()
    config = read_pinned(args.registration, args.registration_sha256)
    (capture if args.command == "capture" else score)(args, config)
