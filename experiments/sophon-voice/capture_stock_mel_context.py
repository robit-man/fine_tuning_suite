"""Capture the original mel prefix ready at the first controlled vocoder call."""

from argparse import ArgumentParser
import importlib
import math
import os
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from audit_whisper_native_clock import predict_word_window
from render_native_axis_control import FRAME_SECONDS
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def ready_mels(native_batch, window, observation):
    first = math.floor(window[0] / FRAME_SECONDS - .5) + 1
    end = math.ceil(window[1] / FRAME_SECONDS - .5)

    def batch(hift, requests):
        if not observation:
            for render, offset, _ in requests:
                ready = render.mel_cum.shape[-1]
                if max(first, offset) < min(end, ready):
                    observation.update(mel=render.mel_cum[0].float().cpu().numpy().copy(),
                                       output_samples=render.off, vocoder_offset=offset, first_control_frame=first,
                                       control_end_frame=end, ready_frames=ready)
                    break
        return native_batch(hift, requests)

    return batch


def capture(args):
    labels = read_pinned(args.labels, args.labels_sha256)
    split = read_pinned(args.split, args.split_sha256)
    clock = read_pinned(args.clock, args.clock_sha256)
    recognition = read_pinned(args.clock_recognition, clock["recognition_sha256"])
    clock_weights = args.clock.with_name("parameters.npz")
    audit = read_pinned(args.audit, args.audit_sha256)
    clock_source = Path(__file__).with_name("fit_whisper_native_word_clock.py")
    if (split["clocks_sha256"] != args.labels_sha256 or recognition["marked_clock_sha256"] != args.labels_sha256
            or clock["split_sha256"] != args.split_sha256 or digest(clock_weights) != clock["weights_sha256"]
            or digest(clock_source) != clock["fit_source_sha256"]
            or clock["selected"] not in ("whisper_text", "whisper_text_and_prefix")
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("Mel observation requires original Talker and the frozen training clock and script split")

    stocks, pins, by_name, seeds = {}, {}, {}, set()
    for path, source_sha, summary_sha in args.stock:
        folder = Path(path)
        stock = read_pinned(folder / "source.json", source_sha)
        capture = read_pinned(folder / "summary.json", summary_sha)
        if (folder.name in stocks or stock["audit_sha256"] != args.audit_sha256 or stock["arm"] != "stock"
                or stock["decoder_steps"] != 2 or stock["sample_rate_hz"] != 24000
                or stock["voice_sha256"] != audit["conditioning"]["sha256"]
                or stock["waveform_seed"] != "run_seed_plus_zero_based_panel_index"):
            raise ValueError(f"Original stock replay assumptions changed for {folder.name}")
        stocks[folder.name] = folder
        pins[folder.name] = {"source_sha256": source_sha, "summary_sha256": summary_sha}
        seeds.add(stock["seed"])
        by_name.update({f"{folder.name}/{row['id']}": (index, row) for index, row in enumerate(capture["rows"])})
    if len(seeds) != 1 or len({row["directed"] for row in labels["rows"]}) != len(labels["rows"]):
        raise ValueError("Require one original seed base and unique registered marked cases")
    seed, = seeds
    verify_speech_assets(args.model, audit)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise ValueError("Mel capture requires the broker-scoped CUDA device")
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

    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    rows = []
    scratch = args.out / "verify-stock.wav"
    held_scripts = set(split["optimizer_check_scripts"])
    with np.load(clock_weights, allow_pickle=False) as weights:
        for completed, label in enumerate(labels["rows"], 1):
            qualified = label["directed"]
            index, row = by_name[qualified]
            folder = stocks[qualified.split("/", 1)[0]]
            tensor = folder / f"{row['id']}.safetensors"
            if (not row["native_replay_exact"] or row["language"] != "en" or row["tagged_text"] != label["tagged_text"]
                    or row["replay_samples"] != label["pcm_samples"]
                    or row["waveform_sha256"] != row["replay_sha256"] or row["waveform_sha256"] != label["waveform_sha256"]
                    or digest(tensor) != row["latent_sha256"] or row["latent_sha256"] != label["latent_sha256"]
                    or row["text_alignment"] != label["text_alignment"]):
                raise ValueError(f"Original training capture differs from the registered case {qualified}")
            frames = load_file(tensor)["frames"]
            _, earliest, window = predict_word_window(row, label["marked_tokens"], frames.float().numpy(), weights,
                                                       clock["selected"] == "whisper_text_and_prefix")
            observed = {}
            torch.manual_seed(seed + index)
            pcm = replay_latents(core, engine, row["language"], frames.to("cuda"), row["native_adapter_plans"],
                                 row["native_decoder_batches"],
                                 vocode=ready_mels(engine.EN._hift_batch, window, observed) if window else None)
            _wav(scratch, pcm)
            if len(pcm) != 2 * label["pcm_samples"] or digest(scratch) != label["waveform_sha256"]:
                raise RuntimeError(f"Stock mel observation altered original PCM for {qualified}")
            scratch.unlink()
            result = {"id": qualified, "optimizer_check": label["script_sha256"] in held_scripts,
                      "waveform_sha256": label["waveform_sha256"], "window_s": window, "readiness_lower_s": earliest}
            if observed:
                file = args.out / f"{completed:03d}.npy"
                np.save(file, observed.pop("mel"), allow_pickle=False)
                result.update(observed, mel=file.name, mel_sha256=digest(file))
            rows.append(result)
            print(f"progress {completed}/{len(labels['rows'])} ready mels for {qualified}", flush=True)
    write_json(args.out / "summary.json", {"scope": "Original renderer mel prefix before the first changed vocoder input",
                                           "capture_source_sha256": digest(Path(__file__)), "audit_sha256": args.audit_sha256,
                                           "clock_sha256": args.clock_sha256, "labels_sha256": args.labels_sha256,
                                           "split_sha256": args.split_sha256, "stock_receipts": pins,
                                           "replay_exact": len(rows), "available": sum("mel" in row for row in rows), "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("audit", "labels", "split", "clock", "clock-recognition", "model", "upstream", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("audit-sha256", "labels-sha256", "split-sha256", "clock-sha256", "gpu"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--stock", nargs=3, action="append", metavar=("DIRECTORY", "SOURCE_SHA256", "SUMMARY_SHA256"), required=True)
    cli.add_argument("--memory-mib", required=True, type=int)
    capture(cli.parse_args())
