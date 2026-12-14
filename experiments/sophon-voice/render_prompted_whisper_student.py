"""Exercise the single-pass correction on text-generated speech and native vocoder packets."""

import argparse
from functools import partial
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
from whisper_speaker_projection import SpeakerProjection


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


def registered_cases(config, capture, origin, fit, source):
    independent = config.get("cohort") == "independent"
    cases = {row["id"]: row for row in config["cases"]}
    captured = {row["id"]: row for row in capture["rows"]}
    if (not cases or len(cases) != len(config["cases"]) or len(captured) != len(capture["rows"])
            or len(cases) != capture["planned"] or cases.keys() != captured.keys()):
        raise ValueError("Use every registered native prompt exactly once")
    if independent:
        if (origin["panel_sha256"] != config["panel_sha256"]
                or any(captured[key]["tagged_text"] != case["text"] for key, case in cases.items())):
            raise ValueError("Independent capture must come from the exact frozen prompted panel")
    elif (digest(source / "native/summary.json") != config["generated_summary_sha256"] or len(cases) != 22):
        raise ValueError("Use all 22 registered development prompts and their original generation")
    if independent and "candidate_lock_sha256" in config:
        if any(case["fold"] is not None for case in cases.values()):
            raise ValueError("The supplemental projection does not use a student checkpoint")
        return cases
    for case in cases.values():
        fold = fit["folds"][case["fold"]]
        held = {row["id"] for row in fold["held"]}
        if (case["source_case"] in fold["training"] or (not independent and case["source_case"] not in held)
                or (independent and fold["checkpoint"]["sha256"] != config["student_checkpoint_sha256"])):
            raise ValueError(f"Registered checkpoint or source split changed for {case['id']}")
    return cases


def projection_controls(args, config, profile):
    plan = read_pinned(args.projection_registration, args.projection_registration_sha256)
    strengths = [profile["strengths"][name] for name in ("stock", "half", "unit")]
    if config.get("cohort") == "independent":
        if (config["candidate_lock_sha256"] != args.projection_registration_sha256
                or config["source_registration_sha256"] != plan["supplemental_source_registration"]["sha256"]
                or config["profile_sha256"] != plan["spectral_profile"]["sha256"]
                or config["native_arms"] != plan["native_arms"]
                or strengths != plan["strengths"] or profile["gates"] != plan["gates"]):
            raise ValueError("Use the frozen supplemental candidate and profile")
        projection = SpeakerProjection.load(args.projection_axes, plan["basis"]["sha256"], plan["cap"])
        return projection, plan["scope"], (("projected_norm", True),)
    preflight = read_pinned(args.projection_registration.parent / "projection-preflight.json", plan["numerical_preflight_sha256"])
    if (config.get("cohort", "development") != "development"
            or plan["source_registration_sha256"] != args.registration_sha256
            or plan["spectral_profile_sha256"] != config["profile_sha256"]
            or plan["profile_strengths"] != strengths
            or preflight["axes_sha256"] != plan["speaker_axes_sha256"]
            or preflight["profile_sha256"] != config["profile_sha256"]
            or preflight["checks"] != 4 * len(config["cases"])
            or preflight["variants"] != plan["variants"]
            or preflight["norm_match_cap"] != plan["norm_match_cap"]):
        raise ValueError("Projection comparison requires the frozen development plan and matching numerical preflight")
    projection = SpeakerProjection.load(args.projection_axes, plan["speaker_axes_sha256"], plan["norm_match_cap"])
    return projection, plan["scope"], (("projected", False), ("projected_norm", True))


def run(args):
    config = read_pinned(args.registration, args.registration_sha256)
    profile = read_pinned(args.profile, config["profile_sha256"])
    audit = input_file(profile["native_audit"])
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("Require the original audited Talker and vocoder source")
    verify_speech_assets(args.model, audit)
    capture = read_manifest(args.source / "native/summary.json", args.source / "capture-evidence.sha256")
    origin = read_manifest(args.source / "native/source.json", args.source / "capture-evidence.sha256")
    fit = None
    if "candidate_lock_sha256" not in config:
        fit_path = args.fit / "fit/fit.json"
        fit = read_manifest(fit_path, args.fit / "fit-evidence.sha256")
        if digest(fit_path) != config["student_fit_sha256"]:
            raise ValueError("Use the frozen student fitting receipt")
    elif not args.projection_registration:
        raise ValueError("The supplemental capture requires its frozen projection registration")
    if (capture["replay_exact"] != capture["planned"] or origin["voice_sha256"] != audit["conditioning"]["sha256"]
            or origin["audit_sha256"] != profile["native_audit"]["sha256"]
            or origin["waveform_seed"] != "run_seed_plus_zero_based_panel_index"):
        raise ValueError("Verify the frozen generated source and original voice")
    cases = registered_cases(config, capture, origin, fit, args.source)
    projection = None
    scope = config.get("scope", "Prompted native student comparison")
    if args.projection_registration:
        projection, scope, variants = projection_controls(args, config, profile)
    half, full = (profile["strengths"][name] for name in ("half", "unit"))
    arms = [("stock", 0., 0., None), ("existing_half", half, 0., None), ("existing_full", full, 0., None)]
    if projection is None:
        arms.extend((("student_half", half, .5, None), ("student_full", full, 1., None)))
    else:
        for label, match_norm in variants:
            postprocess = partial(projection, match_norm=match_norm)
            arms.extend(((f"{label}_half", half, 0., postprocess), (f"{label}_full", full, 0., postprocess)))
    if "native_arms" in config and [arm[0] for arm in arms] != config["native_arms"]:
        raise ValueError("Rendered arms must match the frozen comparison")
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
    audio_dir = args.out / "audio"
    audio_dir.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "pid": os.getpid()})
    rows = []
    models = {}
    with torch.inference_mode():
        for index, item in enumerate(capture["rows"]):
            key = item["id"]
            case = cases[key]
            fold = case["fold"]
            if projection is None and fold not in models:
                checkpoint = fit["folds"][fold]["checkpoint"]
                model_path = verified_file(args.fit / "fit", checkpoint["file"], checkpoint["sha256"])
                models[fold] = load_checkpoint(model_path).cuda()
            latent = verified_file(args.source / "native", f"{key}.safetensors", item["latent_sha256"])
            original = verified_file(args.source / "native", f"{key}.wav", item["waveform_sha256"])
            frames = load_file(latent, device="cuda")["frames"]
            with wave.open(str(original), "rb") as stream:
                stock_pcm = stream.readframes(stream.getnframes())
            variants = {}
            for arm, whisper_strength, student_strength, postprocess in arms:
                torch.manual_seed(origin["seed"] + index)
                vocoder = engine.EN._hift_batch
                condition = None
                if student_strength:
                    condition, vocoder = student_hooks(vocoder, models[fold], student_strength)
                voiced = (whisper_vocoder(vocoder, weights, whisper_strength, plan, guard, opening, phonation,
                                          postprocess=postprocess) if whisper_strength else None)
                pcm = replay_latents(core, engine, item["language"], frames, item["native_adapter_plans"],
                                     item["native_decoder_batches"], condition=condition, vocode=voiced)
                if len(pcm) != len(stock_pcm) or (arm == "stock" and pcm != stock_pcm):
                    raise ValueError(f"Prompted native PCM or timing changed for {key}/{arm}")
                target = audio_dir / f"{key}-{arm}.wav"
                _wav(target, pcm)
                variants[arm] = {"file": f"audio/{target.name}", "sha256": digest(target), "samples": len(pcm) // 2}
            rows.append({"id": key, "text": item["tagged_text"], "fold": fold, "arms": variants})
            print(f"Prompted whisper replay {index + 1}/{len(cases)}", flush=True)
    receipt = {"scope": scope, "rows": rows, "gpu": args.gpu, "registration_sha256": args.registration_sha256}
    if projection is not None:
        receipt["projection_registration_sha256"] = args.projection_registration_sha256
    write_json(args.out / "rendered.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registration", "profile", "source", "fit", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--projection-registration", type=Path)
    parser.add_argument("--projection-registration-sha256")
    parser.add_argument("--projection-axes", type=Path)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    args = parser.parse_args()
    if sum(bool(option) for option in (args.projection_registration, args.projection_registration_sha256, args.projection_axes)) not in (0, 3):
        parser.error("supply the projection registration, its digest and the speaker axes together")
    run(args)
