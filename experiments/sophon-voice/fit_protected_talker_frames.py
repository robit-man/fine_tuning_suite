"""Evaluate the pinned native frame refinement on the reserved human reconstruction panel."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import soundfile
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from fit_e2_reference_residual import code_conditioning, fit_residual, load_frozen_decoder, render_codes, write_waveform
from fit_talker_code_targets import emit, fit, native_windows
from hift_reference_oracle import HOP, SAMPLE_RATE, sha256, verify
from prepare_talker_codec_alignment import minimum_talker_frames


ARMS = ("source_24k_mels", "matched_code_control", "refined_native")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_inputs(args):
    for line in args.inputs.read_text().splitlines():
        digest, filename = line.split("  ", 1)
        verify(Path(filename), digest)
    corpus = args.panel / "corpus/manifest.json"
    pairs = args.panel / "protected-pairs.json"
    registration = json.loads((args.panel / "registration.json").read_bytes())
    verify(corpus, registration["manifest_sha256"])
    verify(pairs, registration["pairs_sha256"])
    manifest = json.loads(corpus.read_bytes())
    if manifest["voice_mode"] != "oracle" or not all(
        source["license"]["evaluation_only"] for source in manifest["sources"].values()
    ):
        raise ValueError("protected reconstruction requires evaluation-only human audio")
    samples = {row["id"]: row for row in manifest["samples"]}
    features = {row["id"]: row for row in read_jsonl(args.panel / "features/test.jsonl")}
    capture = json.loads((args.panel / "native-capture/capture/summary.json").read_bytes())
    links = json.loads((args.panel / "native-capture/paired-sources.json").read_bytes())
    frozen = json.loads(pairs.read_bytes())
    if not capture["planned"] == capture["completed"] == capture["replay_exact"] == len(links) == len(frozen) == 200:
        raise ValueError("all 200 protected cases must have exact original Talker replay")
    return corpus.parent, samples, features, list(zip(frozen, links, capture["rows"], strict=True))


def checked_features(feature_dir, sample, receipt):
    if (sample["split"] != "test" or sample["id"] != receipt["id"] or sample["audio"]["sha256"] != receipt["wav_sha256"]
            or sample["speaker_id"] != receipt["speaker_id"] or sample["session_id"] != receipt["session_id"]):
        raise ValueError("protected frontend receipt differs from the human sample")
    feature_path = (feature_dir / receipt["feature_file"]).resolve(strict=True)
    if not feature_path.is_relative_to(feature_dir.resolve()):
        raise ValueError("protected feature file escapes the feature directory")
    verify(feature_path, receipt["feature_sha256"])
    return load_file(feature_path, device="cuda")


def run(args):
    corpus, samples, features, cases = read_inputs(args)
    calibration = json.loads(args.calibration.read_bytes())
    adapter, decoder, speaker, hift, config, stream_type, prompt_cache, _ = load_frozen_decoder(args)
    if config["res_cap"] != calibration["residual_cap"]:
        raise ValueError("the original E2 acoustic residual cap changed")
    module = importlib.import_module("vllm_omni.model_executor.models.cosyvoice3.utils")
    verify(Path(module.__file__), args.mel_source_sha256)
    with safe_open(args.snapshot / "talker220/model.safetensors", framework="pt", device="cpu") as tensors:
        scale = tensors.get_tensor("sd").float().cuda()
    if scale.shape != (5120,) or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("invalid pinned Talker normalization")

    args.out.mkdir(mode=0o700, exist_ok=args.resume)
    plan = {"scope": "protected human-audio inverse-fit qualification through the frozen Talker frame interface",
            "cases": [pair["target"] for pair, _, _ in cases], "arms": list(ARMS), "gpu_uuid": args.gpu,
            "inputs_sha256": sha256(args.inputs), "sample_rate_hz": SAMPLE_RATE, "mel_hop_samples": HOP,
            "seed": args.seed, "joint_steps": 36, "refinement_steps": 24, "joint_rate": .055,
            "refinement_rate": .025, "margin": 1., "decoder_steps": 2, "evaluation_only": True}
    if args.code_only:
        plan["arms"].append("native_codes_only")
        plan["qualification_arm"] = "native_codes_only"
    plan_file = args.out / "run.json"
    if args.resume:
        if json.loads(plan_file.read_bytes()) != plan:
            raise ValueError("protected reconstruction resume changed its frozen plan")
    else:
        plan_file.write_text(json.dumps(plan, indent=2) + "\n")

    rows = []
    for index, (pair, link, native) in enumerate(cases, 1):
        key = pair["target"]
        sample = samples[key]
        if (link["id"] != native["id"] or link["source_id"] != key or link["speaker"] != pair["speaker"]
                or not native["native_replay_exact"] or native["text_sha256"] != link["words_sha256"]
                or native["tagged_text"] != sample["text_verbatim"] or pair["references"] != link["enrollment"]):
            raise ValueError(f"stock Talker transcript or enrollment changed for {key}")
        record = args.out / f"{key}.json"
        if args.resume and record.exists():
            row = json.loads(record.read_bytes())
            if row["id"] != key or row["source_sha256"] != sample["audio"]["sha256"]:
                raise ValueError("resumed protected render differs from its input")
            for info in row["arms"].values():
                verify(args.out / info["file"], info["sha256"])
            verify(args.out / f"{key}-refined.safetensors", row["refined_sha256"])
            rows.append(row)
            continue

        path = corpus / sample["audio"]["path"]
        verify(path, sample["audio"]["sha256"])
        seed_file = args.panel / "native-capture/capture" / f"{link['id']}.safetensors"
        verify(seed_file, native["latent_sha256"])
        frames = load_file(seed_file, device="cuda")["frames"].float()
        if list(map(list, native_windows(len(frames), adapter.ad.la))) != native["native_adapter_plans"]:
            raise ValueError("the native adapter scheduler differs from the archived capture")
        feature_dir = args.panel / "features"
        human = checked_features(feature_dir, sample, features[key])
        refs = [samples[ref] for ref in pair["references"]]
        if (len({ref["id"] for ref in refs}) != 3 or any(ref["speaker_id"] != sample["speaker_id"]
                or ref["session_id"] == sample["session_id"] or ref["text_verbatim"] == sample["text_verbatim"] for ref in refs)):
            raise ValueError("protected conditioning requires three same-speaker references from a separate chapter")
        enrollment = [checked_features(feature_dir, ref, features[ref["id"]]) for ref in refs]
        mu, target, codes = code_conditioning(human, adapter)
        prompt, prompt_mel, _ = code_conditioning(enrollment[0], adapter)
        labels = codes.flatten()
        with torch.no_grad():
            vectors = torch.stack([F.normalize(ref["embedding"].float(), dim=-1) for ref in enrollment])
            identity = speaker(F.normalize(vectors.mean(dim=0), dim=-1))

        def stream():
            prompt_cache.clear()
            return stream_type(decoder, prompt, prompt_mel, identity, ch=16, left=12, nt=2, cfg=0)

        arms = {}

        def render(label, mel):
            with torch.no_grad():
                torch.cuda.manual_seed(args.seed + index)
                waveform, _ = hift.inference(mel, finalize=True)
                wav = args.out / f"{key}-{label}.wav"
                arms[label] = {**write_waveform(wav, waveform, mel.shape[-1]),
                               "source_log_mel_mae": (target[..., :mel.shape[-1]] - mel[..., :target.shape[-1]]).abs().mean().item()}

        signal, rate = soundfile.read(path, dtype="int16")
        if rate != SAMPLE_RATE or signal.shape != (sample["audio"]["frames"],):
            raise ValueError("protected PCM geometry changed")
        natural = module.mel_spectrogram(torch.from_numpy(signal).float()[None].cuda() / 32768,
                                         n_fft=1920, num_mels=80, sampling_rate=SAMPLE_RATE, hop_size=HOP,
                                         win_size=1920, fmin=0, fmax=None, center=False)
        render("source_24k_mels", natural)
        render("matched_code_control", render_codes(stream(), mu))
        (args.out / "ready").touch()
        _, residual = fit_residual(stream(), mu, target, cap=config["res_cap"], scale=calibration["native_residual_stats"]["rms"],
                                   steps=8, rate=.04)
        desired = residual.squeeze(0).T.contiguous()
        anchor = F.interpolate(frames.T[None], size=minimum_talker_frames(labels.numel()), mode="linear",
                               align_corners=True)[0].T.contiguous()
        joint = fit(adapter, anchor, scale, labels, desired, 36, .055, 1.)
        refined = fit(adapter, anchor, scale, labels, desired, 24, .025, 0., initial=joint, code_margin=1.)
        with torch.no_grad():
            logits, conditioning, _ = emit(adapter, refined, labels.numel())
            render("refined_native", render_codes(stream(), conditioning.unsqueeze(0)))
            predicted = logits.argmax(-1)
            code_exact = int((predicted == labels).sum())
            if args.code_only:
                predicted_features = {**human, "speech_token": predicted.reshape_as(codes)}
                code_only, _, _ = code_conditioning(predicted_features, adapter)
                render("native_codes_only", render_codes(stream(), code_only))
        checkpoint = args.out / f"{key}-refined.safetensors"
        save_file({"frames": refined.cpu().contiguous()}, checkpoint)
        row = {"id": key, "speaker": sample["speaker_id"], "reference": sample["text_verbatim"], "source": str(path),
               "source_sha256": sample["audio"]["sha256"], "source_samples": sample["audio"]["frames"],
               "refined_sha256": sha256(checkpoint), "code_exact": code_exact, "code_count": labels.numel(), "arms": arms}
        temporary = record.with_suffix(".tmp")
        temporary.write_text(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(record)
        rows.append(row)
        print(f"{index}/{len(cases)} {key} codes {code_exact}/{labels.numel()}", flush=True)

    (args.out / "waveforms.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    (args.out / "completed").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "panel", "upstream", "snapshot", "calibration", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("upstream-revision", "gpu", "mel-source-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--code-only", action="store_true", help="Qualify the predicted codes with the residual removed.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
