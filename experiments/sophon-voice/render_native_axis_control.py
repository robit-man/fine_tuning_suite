"""Render signed local pitch and level probes through the original streaming HiFT."""

from argparse import ArgumentParser
from collections import defaultdict
import importlib
import math
import os
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


PROBES = {"stock": (0., 0.), "energy-down": (-3., 0.), "energy-up": (3., 0.),
          "pitch-down": (0., -3.), "pitch-up": (0., 3.)}
HARMONIC_PROBES = {"stock": (0., 0.)}
PITCH_MODES = {"stock": "none"}
for mode in ("excitation", "mel", "coupled"):
    for direction, shift in (("down", -3.), ("up", 3.)):
        key = f"{mode}-{direction}"
        HARMONIC_PROBES[key] = (0., shift)
        PITCH_MODES[key] = mode
FRAME_SECONDS = .020
RAMP_SECONDS = .040


def voiced_pitch_mask(f0, weight, floor_hz, classifier=None, stock_mel=None):
    if f0.ndim != 2 or f0.shape[0] != weight.shape[0] or f0.shape[-1] > weight.shape[-1]:
        raise ValueError("Original HiFT pitch has a different frame clock from its mel window")
    active = torch.zeros_like(weight, dtype=torch.bool)
    observed = (f0 > floor_hz) & (weight[:, :f0.shape[-1]] > 0)
    if classifier is not None:
        observed &= classifier(f0, stock_mel)
    active[:, :f0.shape[-1]] = observed
    return active


def signed_vocoder(native_batch, window, energy_db, pitch_semitones, *, mel_pitch=None, shift_excitation=True,
                   voiced_pitch_floor_hz=None, voicing_classifier=None, protect_stock_excitation=True,
                   pitch_synchronous=False):
    """Keep native batching and phase history while conditioning each absolute frame."""
    if not energy_db and not pitch_semitones:
        return native_batch
    start, stop = window
    if not all(map(math.isfinite, (*window, energy_db, pitch_semitones))) or not 0 <= start < stop:
        raise ValueError("Signed vocal controls require a finite window and finite amounts")
    if voiced_pitch_floor_hz is not None and (not math.isfinite(voiced_pitch_floor_hz) or voiced_pitch_floor_hz < 0
                                              or shift_excitation or energy_db or mel_pitch is None):
        raise ValueError("Voiced-frame protection requires a valid floor and a mel-only signed pitch command")
    if (voicing_classifier is not None or pitch_synchronous) and voiced_pitch_floor_hz is None:
        raise ValueError("Voicing classification and pitch-synchronous mel require the original excitation floor")
    ramp = min(RAMP_SECONDS, (stop - start) / 2)

    def batch(hift, requests):
        groups = defaultdict(list)
        for render, offset, final in requests:
            groups[render.mel_cum.shape[-1] - offset, bool(final)].append(offset)
        offsets = iter(groups.values())
        original_inference = hift.inference
        predictor = hift.f0_predictor
        original_pitch = predictor.forward
        voiced_floor = hift.m_source.l_sin_gen.voiced_threshold

        def inference(speech_feat, finalize):
            batch_offsets = next(offsets)
            if len(batch_offsets) != len(speech_feat):
                raise RuntimeError("HiFT grouped the signed-control requests differently from the native schedule")
            if not any(offset * FRAME_SECONDS < stop and (offset + speech_feat.shape[-1]) * FRAME_SECONDS > start
                       for offset in batch_offsets):
                return original_inference(speech_feat=speech_feat, finalize=finalize)
            starts = speech_feat.new_tensor(batch_offsets)
            frames = (starts[:, None] + torch.arange(speech_feat.shape[-1], device=speech_feat.device) + .5) * FRAME_SECONDS
            edge = torch.minimum(frames - start, stop - frames).div(ramp).clamp(0, 1)
            weight = .5 - .5 * torch.cos(torch.pi * edge)
            original_f0 = None
            if voiced_pitch_floor_hz is not None:
                predictor.to(dtype=torch.float64)
                original_f0 = original_pitch(speech_feat.to(dtype=torch.float64), finalize=finalize)
                active = voiced_pitch_mask(original_f0, weight, max(voiced_floor, voiced_pitch_floor_hz),
                                           voicing_classifier, speech_feat)
                weight = weight * active
            semitones = weight * pitch_semitones
            if pitch_synchronous:
                ready = original_f0.shape[-1]
                transformed = mel_pitch(speech_feat[..., :ready], semitones[..., :ready], pitch_hz=original_f0)
                spectral_mel = torch.cat((transformed, speech_feat[..., ready:]), dim=-1)
            else:
                spectral_mel = mel_pitch(speech_feat, semitones) if mel_pitch else speech_feat
            if original_f0 is not None:
                spectral_mel = torch.where(active[:, None], spectral_mel, speech_feat)
            controlled_mel = spectral_mel
            if energy_db:
                controlled_mel = controlled_mel + weight[:, None] * (energy_db * math.log(10) / 20)
            if not shift_excitation and not energy_db and (original_f0 is None or not protect_stock_excitation):
                return original_inference(speech_feat=controlled_mel, finalize=finalize)

            def pitch_forward(features, finalize):
                if original_f0 is not None:
                    changed = original_pitch(features, finalize=finalize).clamp_min(voiced_floor + .001)
                    return torch.where(active[:, :original_f0.shape[-1]], changed, original_f0)
                pitch_input = speech_feat if shift_excitation else spectral_mel
                stock_f0 = original_pitch(pitch_input.to(features), finalize=finalize)
                if not shift_excitation or not pitch_semitones:
                    return stock_f0
                control = weight[:, :stock_f0.shape[-1]].to(stock_f0)
                shifted = stock_f0 * torch.exp2(control * (pitch_semitones / 12))
                return torch.where((stock_f0 > voiced_floor) & (control > 0), shifted.clamp_min(voiced_floor + .001), stock_f0)

            predictor.forward = pitch_forward
            try:
                return original_inference(speech_feat=controlled_mel, finalize=finalize)
            finally:
                predictor.forward = original_pitch

        hift.inference = inference
        try:
            return native_batch(hift, requests)
        finally:
            hift.inference = original_inference

    return batch


def render(args):
    labels = read_pinned(args.labels, args.labels_sha256)
    split = read_pinned(args.split, args.split_sha256)
    audit_sha256 = digest(args.audit)
    audit = read_pinned(args.audit, audit_sha256)
    if (split["clocks_sha256"] != args.labels_sha256
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("Signed calibration requires the original pinned Talker, capture and optimizer split")
    sources, indexed, pins, seeds = {}, {}, {}, set()
    for directory, source_sha, summary_sha in args.stock:
        folder = Path(directory)
        stock = read_pinned(folder / "source.json", source_sha)
        capture = read_pinned(folder / "summary.json", summary_sha)
        if (folder.name in sources or stock["audit_sha256"] != audit_sha256 or stock["arm"] != "stock"
                or stock["voice_sha256"] != audit["conditioning"]["sha256"] or stock["decoder_steps"] != 2
                or stock["sample_rate_hz"] != 24000 or stock["waveform_seed"] != "run_seed_plus_zero_based_panel_index"):
            raise ValueError(f"Stock capture differs from the original native renderer in {folder.name}")
        sources[folder.name] = folder
        pins[folder.name] = {"source_sha256": source_sha, "summary_sha256": summary_sha}
        indexed.update({(folder.name, row["id"]): (index, row) for index, row in enumerate(capture["rows"])})
        seeds.add(stock["seed"])
    if len(seeds) != 1:
        raise ValueError("Capture seeds must agree for a single native vocoder instance")
    seed, = seeds
    held = set(split["optimizer_check_scripts"])
    selections = [label for label in labels["rows"] if args.cohort == "all"
                  or (label["script_sha256"] in held) == (args.cohort == "check")]
    if args.limit is not None and not 0 < args.limit <= len(selections):
        raise ValueError("The pilot size must fit the registered optimizer cases")
    selections = selections[:args.limit]
    if any((item.parent.name, item.name) not in indexed or len(item.parts) != 2
           for item in (Path(label["directed"]) for label in selections)):
        raise ValueError("A word clock refers to an unregistered native capture")
    calibration = None
    if args.pitch_calibration:
        calibration = read_pinned(args.pitch_calibration, args.pitch_calibration_sha256)
        bindings = calibration["bindings"]
        if (not args.harmonic_pitch_probes or args.cohort != "check" or len(selections) != calibration["check_cases"]
                or args.labels_sha256 != bindings["clocks_sha256"] or args.split_sha256 != bindings["split_sha256"]
                or bindings["mel_pitch_source_sha256"] != digest(Path(__file__).with_name("native_mel_pitch.py"))):
            raise ValueError("The compensated check requires the complete held-script panel and frozen pitch fit")
    verify_speech_assets(args.model, audit)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise ValueError("Signed replay needs exactly the broker-scoped CUDA device")
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("Memory cap must fit the broker GPU")
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.manual_seed(seed)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model), S220_SLOTS="1", S220_NT="2", S220_KVC_WARM="0",
                      S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0", S220_AHEAD="0",
                      S220_HIFT_FOLD="1", S220_E2B_ALL="1", E2V2_CFG="0", E2V2_KVC="1", E2V2_OUT_GAIN="0.5",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    core = engine.Core()
    with core.cv:
        core.stop = True
        core.cv.notify_all()
    core.th.join()

    probes = HARMONIC_PROBES if args.harmonic_pitch_probes else PROBES
    pitch_modes = PITCH_MODES if args.harmonic_pitch_probes else dict.fromkeys(probes, "excitation")
    mel_pitch = normalized_pitch = None
    if args.harmonic_pitch_probes:
        from native_mel_pitch import MelPitch

        mel_pitch = MelPitch("cuda")
    if calibration:
        if mel_pitch.filter_sha256 != bindings["mel_filter_sha256"]:
            raise ValueError("The compensated check uses a different mel filterbank from the fit")
        probes = calibration["arms"]
        if power := calibration.get("power_normalization"):
            from native_mel_power import PowerNormalizedPitch

            power_source = Path(__file__).with_name("native_mel_power.py")
            pitch_modes = calibration["pitch_modes"]
            if (digest(power_source) != power["source_sha256"] or set(pitch_modes) != set(probes)
                    or any(mode not in (*PITCH_MODES.values(), "compensated", "power-normalized") for mode in pitch_modes.values())):
                raise ValueError("Power normalization experiments require a frozen implementation and probe modes")
            normalized_pitch = PowerNormalizedPitch(mel_pitch, power["max_correction_db"])
        else:
            pitch_modes = {arm: ("compensated" if arm.startswith("compensated-") else PITCH_MODES[arm]) for arm in probes}
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    rows = []
    completed, total = 0, len(selections) * len(probes)
    for label in selections:
        registered = Path(label["directed"])
        name = registered.name
        bundle = registered.parent.name
        index, stock_row = indexed[bundle, name]
        tensor = sources[bundle] / f"{name}.safetensors"
        if (not stock_row["native_replay_exact"]
                or stock_row["tagged_text"] != label["tagged_text"] or stock_row["language"] != "en"
                or stock_row["replay_samples"] != label["pcm_samples"]
                or stock_row["waveform_sha256"] != label["waveform_sha256"]
                or digest(tensor) != stock_row["latent_sha256"] or stock_row["latent_sha256"] != label["latent_sha256"]):
            raise ValueError(f"Native training capture or word timing changed for {registered}")
        frames = load_file(tensor, device="cuda")["frames"]
        settings = (core, engine, stock_row["language"], frames, stock_row["native_adapter_plans"],
                    stock_row["native_decoder_batches"])
        case = {"id": name, "optimizer_check": label["script_sha256"] in held,
                "spans": label["word_clocks"]["directed"], "focus": label["target_indices"],
                "pcm_samples": label["pcm_samples"], "arms": {}}
        for arm, (energy, pitch) in probes.items():
            torch.manual_seed(seed + index)
            mode = pitch_modes[arm]
            mechanism = calibration["selected_mode"] if mode == "compensated" else mode
            transform = {"mel": mel_pitch, "coupled": mel_pitch, "power-normalized": normalized_pitch}.get(mechanism)
            vocode = signed_vocoder(engine.EN._hift_batch, label["word_seconds"], energy, pitch,
                                    mel_pitch=transform, shift_excitation=mechanism not in ("mel", "power-normalized"))
            pcm = replay_latents(*settings, vocode=vocode)
            if len(pcm) != 2 * case["pcm_samples"]:
                raise RuntimeError(f"Signed control changed native duration for {name}/{arm}")
            path = args.out / f"{name}-{arm}.wav"
            _wav(path, pcm)
            checksum = digest(path)
            if arm == "stock" and checksum != label["waveform_sha256"]:
                raise RuntimeError(f"Zero-strength control did not reproduce archived PCM for {name}")
            case["arms"][arm] = {"file": path.name, "sha256": checksum}
            completed += 1
            print(f"progress {completed}/{total} {name}/{arm}", flush=True)
        rows.append(case)
    receipt = {"source_sha256": digest(Path(__file__)), "audit_sha256": audit_sha256, "stock_receipts": pins,
               "clocks_sha256": args.labels_sha256, "split_sha256": args.split_sha256,
               "probe_controls": probes, "ramp_seconds": RAMP_SECONDS, "cohort": args.cohort,
               "archived_pairs": len(labels["rows"]), "rows": rows}
    if mel_pitch is not None:
        receipt.update(pitch_modes=pitch_modes, mel_filter_sha256=mel_pitch.filter_sha256,
                       mel_pitch_source_sha256=digest(Path(__file__).with_name("native_mel_pitch.py")))
    if calibration:
        receipt["compensation_sha256"] = args.pitch_calibration_sha256
        if normalized_pitch is not None:
            receipt["power_normalization"] = calibration["power_normalization"]
    write_json(args.out / "summary.json", receipt)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("audit", "labels", "split", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--stock", nargs=3, action="append", metavar=("DIRECTORY", "SOURCE_SHA256", "SUMMARY_SHA256"), required=True)
    for name in ("labels-sha256", "split-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", required=True, type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cohort", choices=("all", "fit", "check"), default="all")
    parser.add_argument("--harmonic-pitch-probes", action="store_true")
    parser.add_argument("--pitch-calibration", type=Path)
    parser.add_argument("--pitch-calibration-sha256")
    render(parser.parse_args())
