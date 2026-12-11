"""Collect word-level stock energy targets from the broad original Talker panel."""

from argparse import ArgumentParser
import importlib
import os
from pathlib import Path
import sys
import wave

import numpy as np
from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from audit_whisper_native_clock import schedule_word_window
from capture_stock_mel_context import ready_mels
from fit_stock_mel_level import mel_features
from fit_whisper_native_word_clock import matched_words, native_seconds
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def word_power(directory, row, matched):
    path = directory / f"{row['id']}.wav"
    if digest(path) != row["waveform_sha256"]:
        raise ValueError(f"Stock audio changed for {row['id']}")
    with wave.open(str(path), "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes()) != (
                1, 2, 24000, row["replay_samples"]):
            raise ValueError("Ordinary label measurement requires original 24 kHz mono PCM")
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float64) / 32767
    power = {}
    for key, (start, end) in matched.items():
        chunk = pcm[round(start * 24000):round(end * 24000)]
        if len(chunk):
            power[key] = np.square(chunk).sum(), len(chunk)
    return power


def register(args, broad, capture, recognition, clock, split):
    stock_words = {}
    for word in broad["word_rows"]:
        stock_words.setdefault(word["reference"], []).append(word)
    records = {row["id"]: row for row in recognition["rows"] if row["role"] == "ordinary"}
    held_broad, held_marked = set(broad["check_scripts"]), set(split["optimizer_check_scripts"])
    windows = []
    weights_file = args.clock.with_name("parameters.npz")
    if digest(weights_file) != clock["weights_sha256"] or clock["selected"] not in ("whisper_text", "whisper_text_and_prefix"):
        raise ValueError("Require the frozen trained clock and selected feature route")
    with np.load(weights_file, allow_pickle=False) as weights:
        for index, row in enumerate(capture["rows"]):
            name, text = row["id"], row["tagged_text"].strip()
            if (not row["native_replay_exact"] or row["waveform_sha256"] != row["replay_sha256"]
                    or row["language"] != "en" or row["waveform_sha256"] != records[name]["waveform_sha256"]):
                raise ValueError(f"Ordinary clock requires matching stock audio for {name}")
            tensor = args.stock / f"{name}.safetensors"
            if digest(tensor) != row["latent_sha256"]:
                raise ValueError(f"Original Talker frames changed for {name}")
            frames = load_file(tensor)["frames"].float().numpy()
            tokens, found = matched_words(text, records[name])
            power = word_power(args.stock, row, found)
            total_power, total_length = map(sum, zip(*power.values())) if power else (0., 0)
            cursors = row["text_alignment"]["pre_step_cursors"]
            tick_at = {round(native_seconds(tick), 9): tick for tick in range(len(cursors))}
            for item in stock_words.get(name, []):
                if item["waveform_sha256"] != row["waveform_sha256"] or item["script"] in held_marked - held_broad:
                    raise ValueError(f"Unaligned or leaked ordinary stock target for {name}")
                ordinal = item["ordinal"]
                target = {"id": name, "ordinal": ordinal, "script": item["script"], "panel_index": index,
                          "optimizer_check": item["script"] in held_broad, "waveform_sha256": row["waveform_sha256"]}
                if ordinal not in power or len(power) < 2:
                    target["unavailable"] = "Word and context lack matching release recognition"
                else:
                    tick = tick_at[round(item["start_cursor_s"], 9)]
                    _, _, window = schedule_word_window(row, text, tokens[ordinal].span(), tick, item["features"], frames, weights,
                                                        marked=False, prefix_enabled=clock["selected"] == "whisper_text_and_prefix")
                    focus_power, focus_n = power[ordinal]
                    focus_db = 10 * np.log10(max(1e-12, focus_power / focus_n))
                    rest_db = 10 * np.log10(max(1e-12, (total_power - focus_power) / (total_length - focus_n)))
                    target.update(window_s=window, stock_relative_db=float(focus_db - rest_db))
                    if not window:
                        target["unavailable"] = "Predicted word window misses the available PCM"
                windows.append(target)
    if len(windows) != len(broad["word_rows"]):
        raise ValueError("Ordinary target registration lost cases")
    return windows


def capture(args):
    clock = read_pinned(args.clock, args.clock_sha256)
    recognition = read_pinned(args.recognition, clock["recognition_sha256"])
    broad = read_pinned(args.broad_clocks, recognition["broad_clock_sha256"])
    split = read_pinned(args.split, clock["split_sha256"])
    audit = read_pinned(args.audit, args.audit_sha256)
    stock = read_pinned(args.stock / "source.json", args.stock_source_sha256)
    capture_index = read_pinned(args.stock / "summary.json", broad["capture_sha256"])
    if (stock["arm"] != "stock" or stock["voice_sha256"] != audit["conditioning"]["sha256"]
            or stock["audit_sha256"] != args.audit_sha256 or stock["decoder_steps"] != 2 or stock["sample_rate_hz"] != 24000
            or stock["waveform_seed"] != "run_seed_plus_zero_based_panel_index"
            or capture_index["replay_exact"] != len(capture_index["rows"])
            or digest(Path(__file__).with_name("fit_whisper_native_word_clock.py")) != clock["fit_source_sha256"]
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("Ordinary stock observations require the original renderer and registered voice, clock, and frames")
    windows = register(args, broad, capture_index, recognition, clock, split)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "registration.json", {"clock_sha256": args.clock_sha256,
                                                "stock_source_sha256": args.stock_source_sha256,
                                                "stock_index_sha256": broad["capture_sha256"],
                                                "broad_clock_sha256": recognition["broad_clock_sha256"],
                                                "independent_exclusion_sha256": recognition["independent_exclusion_sha256"],
                                                "split_sha256": clock["split_sha256"], "rows": windows})
    verify_speech_assets(args.model, audit)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise ValueError("Ordinary mel capture requires the exact scoped GPU")
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("Memory cap must fit the broker GPU")
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.manual_seed(stock["seed"])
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
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    by_name = {}
    for row in windows:
        if "unavailable" not in row:
            by_name.setdefault(row["id"], []).append(row)
    scratch = args.out / "verify-stock.wav"
    for index, row in enumerate(capture_index["rows"]):
        name = row["id"]
        probes = [(word, {}) for word in by_name.get(name, [])]
        batch = engine.EN._hift_batch
        for word, seen in probes:
            batch = ready_mels(batch, word["window_s"], seen)
        torch.manual_seed(stock["seed"] + index)
        frames = load_file(args.stock / f"{name}.safetensors", device="cuda")["frames"]
        pcm = replay_latents(core, engine, row["language"], frames, row["native_adapter_plans"],
                             row["native_decoder_batches"], vocode=batch)
        _wav(scratch, pcm)
        if len(pcm) != 2 * row["replay_samples"] or digest(scratch) != row["waveform_sha256"]:
            raise RuntimeError(f"Measuring ordinary stock controls changed PCM in {name}")
        scratch.unlink()
        for word, seen in probes:
            if seen:
                word["features"] = mel_features(seen.pop("mel"), seen["first_control_frame"], seen["control_end_frame"])
                word["ready"] = seen
            else:
                word["unavailable"] = "No vocoder input overlaps the word window"
        print(f"progress {index + 1}/{len(capture_index['rows'])} ordinary native stock {name}", flush=True)
    write_json(args.out / "summary.json", {"scope": "Ordinary stock word level and first affected native vocoder input",
                                           "capture_source_sha256": digest(Path(__file__)),
                                           "feature_source_sha256": digest(Path(__file__).with_name("fit_stock_mel_level.py")),
                                           "registration_sha256": digest(args.out / "registration.json"),
                                           "clock_sha256": args.clock_sha256, "split_sha256": clock["split_sha256"],
                                           "replay_exact": len(capture_index["rows"]),
                                           "registered": len(windows), "observed": sum("features" in row for row in windows),
                                           "rows": windows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("audit", "stock", "broad-clocks", "clock", "recognition", "split", "model", "upstream", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("audit-sha256", "stock-source-sha256", "clock-sha256", "gpu"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--memory-mib", required=True, type=int)
    capture(cli.parse_args())
