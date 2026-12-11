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
FRAME_SECONDS = .020
RAMP_SECONDS = .040


def signed_vocoder(native_batch, window, energy_db, pitch_semitones):
    """Keep native batching and phase history while conditioning each absolute frame."""
    if not energy_db and not pitch_semitones:
        return native_batch
    start, stop = window
    if not all(map(math.isfinite, (*window, energy_db, pitch_semitones))) or not 0 <= start < stop:
        raise ValueError("Signed vocal controls require a finite window and finite amounts")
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
            starts = speech_feat.new_tensor(next(offsets))
            if len(starts) != len(speech_feat):
                raise RuntimeError("HiFT grouped the signed-control requests differently from the native schedule")
            frames = (starts[:, None] + torch.arange(speech_feat.shape[-1], device=speech_feat.device) + .5) * FRAME_SECONDS
            edge = torch.minimum(frames - start, stop - frames).div(ramp).clamp(0, 1)
            weight = .5 - .5 * torch.cos(torch.pi * edge)

            def pitch_forward(features, finalize):
                stock_f0 = original_pitch(speech_feat.to(features), finalize=finalize)
                if not pitch_semitones:
                    return stock_f0
                control = weight[:, :stock_f0.shape[-1]].to(stock_f0)
                shifted = stock_f0 * torch.exp2(control * (pitch_semitones / 12))
                return torch.where((stock_f0 > voiced_floor) & (control > 0), shifted.clamp_min(voiced_floor + .001), stock_f0)

            controlled_mel = speech_feat + weight[:, None] * (energy_db * math.log(10) / 20) if energy_db else speech_feat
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
    if args.limit is not None and not 0 < args.limit <= len(labels["rows"]):
        raise ValueError("The pilot size must fit the registered optimizer cases")
    selections = labels["rows"] if args.limit is None else labels["rows"][:args.limit]
    if any((item.parent.name, item.name) not in indexed or len(item.parts) != 2
           for item in (Path(label["directed"]) for label in selections)):
        raise ValueError("A word clock refers to an unregistered native capture")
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

    held = set(split["optimizer_check_scripts"])
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    rows = []
    completed, total = 0, len(selections) * len(PROBES)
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
        for arm, (energy, pitch) in PROBES.items():
            torch.manual_seed(seed + index)
            vocode = signed_vocoder(engine.EN._hift_batch, label["word_seconds"], energy, pitch)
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
    write_json(args.out / "summary.json", {"source_sha256": digest(Path(__file__)), "audit_sha256": audit_sha256,
                                           "stock_receipts": pins,
                                           "clocks_sha256": args.labels_sha256, "split_sha256": args.split_sha256,
                                           "probe_controls": PROBES, "ramp_seconds": RAMP_SECONDS,
                                           "archived_pairs": len(labels["rows"]), "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("audit", "labels", "split", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--stock", nargs=3, action="append", metavar=("DIRECTORY", "SOURCE_SHA256", "SUMMARY_SHA256"), required=True)
    for name in ("labels-sha256", "split-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", required=True, type=int)
    parser.add_argument("--limit", type=int)
    render(parser.parse_args())
