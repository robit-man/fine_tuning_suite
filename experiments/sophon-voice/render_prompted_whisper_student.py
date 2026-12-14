"""Exercise the single-pass correction on text-generated speech and native vocoder packets."""

import argparse
import os
from pathlib import Path
import sys
import wave

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_whisper_spectrum import input_file
from fit_paired_whisper_mel import verified_file
from fit_whisper_native_state import load_checkpoint
from fit_whisper_phone_aligned_mels import read_manifest
from native_delivery_pitch import load_engine
from render_native_whisper_packets import load_whisper_profile, whisper_vocoder
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents
from verify_whisper_teacher_packets import CausalCorrection


def student_hooks(native_vocoder, model, strength):
    stream = CausalCorrection(model)
    conditions = None
    corrected = None

    def keep_condition(condition, offset):
        nonlocal conditions
        previous = 0 if conditions is None else conditions.shape[-1]
        if previous != offset:
            raise ValueError("Noncontiguous native conditioning packets")
        conditions = condition.detach().clone() if conditions is None else torch.cat((conditions, condition), dim=-1)
        return condition

    def vocode(hift, windows):
        nonlocal corrected
        render = windows[0][0]
        if any(request[0] is not render for request in windows):
            raise ValueError("A student stream must belong to exactly one utterance")
        current = render.mel_cum
        start = 0 if corrected is None else corrected.shape[-1]
        end = current.shape[-1]
        if conditions is None or conditions.shape[-1] < end or start >= end:
            raise ValueError("Whispered mel output must share the original conditioning clock")
        block = stream.push(current[..., start:end].float(), conditions[..., start:end].float(), strength)
        block = block.to(current)
        corrected = block if corrected is None else torch.cat((corrected, block), dim=-1)
        render.mel_cum = corrected
        try:
            return native_vocoder(hift, windows)
        finally:
            render.mel_cum = current

    return keep_condition, vocode


def run(args):
    config = read_pinned(args.registration, args.registration_sha256)
    profile = read_pinned(args.profile, config["profile_sha256"])
    audit = input_file(profile["native_audit"])
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("Require the original audited Talker and vocoder source")
    verify_speech_assets(args.model, audit)
    capture = read_manifest(args.source / "native/summary.json", args.source / "capture-evidence.sha256")
    origin = read_manifest(args.source / "native/source.json", args.source / "capture-evidence.sha256")
    fit = read_manifest(args.fit / "fit/fit.json", args.fit / "fit-evidence.sha256")
    if (digest(args.fit / "fit/fit.json") != config["student_fit_sha256"]
            or digest(args.source / "native/summary.json") != config["generated_summary_sha256"]
            or capture["replay_exact"] != capture["planned"] or origin["voice_sha256"] != audit["conditioning"]["sha256"]
            or origin["audit_sha256"] != profile["native_audit"]["sha256"]
            or origin["waveform_seed"] != "run_seed_plus_zero_based_panel_index"):
        raise ValueError("Verify the frozen generated source, its original voice, and the student fit")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise ValueError("Prompted comparison requires the exact broker-scoped CUDA device")
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("The CUDA budget must fit the broker-scoped device")
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.manual_seed(origin["seed"])
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)
    weights, plan, guard, opening, phonation = load_whisper_profile(profile)
    cases = {row["id"]: row for row in config["cases"]}
    if cases.keys() != {row["id"] for row in capture["rows"]} or len(cases) != 22:
        raise ValueError("Use all 22 registered fitting prompts exactly once")
    audio_dir = args.out / "audio"
    audio_dir.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "pid": os.getpid()})
    rows = []
    with torch.inference_mode():
        for index, item in enumerate(capture["rows"]):
            key = item["id"]
            case = cases[key]
            fold = fit["folds"][case["fold"]]
            held = {row["id"] for row in fold["held"]}
            if case["source_case"] not in held or case["source_case"] in fold["training"]:
                raise ValueError(f"Chosen student fold has seen the source case for {key}")
            checkpoint = fold["checkpoint"]
            model = load_checkpoint(verified_file(args.fit / "fit", checkpoint["file"], checkpoint["sha256"])).cuda()
            latent = verified_file(args.source / "native", f"{key}.safetensors", item["latent_sha256"])
            original = verified_file(args.source / "native", f"{key}.wav", item["waveform_sha256"])
            frames = load_file(latent, device="cuda")["frames"]
            with wave.open(str(original), "rb") as stream:
                stock_pcm = stream.readframes(stream.getnframes())
            variants = {}
            for arm, whisper_strength, student_strength in (
                ("stock", 0., 0.), ("existing_half", profile["strengths"]["half"], 0.),
                ("existing_full", profile["strengths"]["unit"], 0.),
                ("student_half", profile["strengths"]["half"], .5), ("student_full", profile["strengths"]["unit"], 1.),
            ):
                torch.manual_seed(origin["seed"] + index)
                condition, vocoder = student_hooks(engine.EN._hift_batch, model, student_strength) if student_strength else (
                    None, engine.EN._hift_batch
                )
                voiced = whisper_vocoder(vocoder, weights, whisper_strength, plan, guard, opening, phonation) if whisper_strength else None
                pcm = replay_latents(core, engine, item["language"], frames, item["native_adapter_plans"],
                                     item["native_decoder_batches"], condition=condition, vocode=voiced)
                if len(pcm) != len(stock_pcm) or (arm == "stock" and pcm != stock_pcm):
                    raise ValueError(f"Prompted native PCM or timing changed for {key}/{arm}")
                target = audio_dir / f"{key}-{arm}.wav"
                _wav(target, pcm)
                variants[arm] = {"file": f"audio/{target.name}", "sha256": digest(target), "samples": len(pcm) // 2}
            rows.append({"id": key, "text": item["tagged_text"], "fold": case["fold"], "arms": variants})
            print(f"Prompted whisper student {index + 1}/22", flush=True)
    write_json(args.out / "rendered.json", {"scope": "Fully prompted original native student development comparison",
                                           "rows": rows, "gpu": args.gpu,
                                           "registration_sha256": args.registration_sha256})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registration", "profile", "source", "fit", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
