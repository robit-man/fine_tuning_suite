"""Compare native latent continuity with separately decoded cue and speech PCM."""

import argparse
from hashlib import sha256
import importlib
import os
from pathlib import Path
from shutil import copyfile
from statistics import median
import sys
import wave

import numpy as np
import torch

from audit_opening_breath import digest, read_pinned, write_json
from evaluate_respiro_breath import HOP, RATE, reference_rows


FADE_SAMPLES = RATE // 100
SEAM_PAUSE_SAMPLES = RATE * 32 // 1000
STOCK, PLAIN, SHORT = "native-cue", "plain", "latent-reset"
ISOLATED, DELAYED, PREFIX = "isolated-cue", "matched-delay", "cue-only"
RAW_CUE = "unscaled-cue"


def positive_rms(audio):
    return np.sqrt(np.mean(audio.astype(np.float64) ** 2))


def calibrate(args):
    sources = read_pinned(args.respiro_pins, args.respiro_pins_sha256)
    fitted = read_pinned(args.respiro_result, args.respiro_result_sha256)
    if fitted["input_sha256"] != args.respiro_pins_sha256:
        raise ValueError("breath target archives must match their speaker partition")
    for name in ("dev_audio", "dev_annotation"):
        if digest(Path(sources[name]["path"])) != sources[name]["sha256"]:
            raise ValueError("human reference assets changed")
    fit_ids = {row["id"] for row in fitted["rows"] if row["partition"] == "fit"}
    used, levels, durations = [], [], []
    for key, speaker, audio, pcm_sha, events in reference_rows(sources["dev_audio"]["path"],
                                                             Path(sources["dev_annotation"]["path"])):
        if key not in fit_ids:
            continue
        for index, (start, end) in enumerate(events):
            following = events[index + 1][0] if index + 1 < len(events) else len(audio) // HOP
            speech_start, speech_end = end + 10, end + 50
            if speech_end > following:
                continue
            breath_rms = positive_rms(audio[start * HOP:end * HOP])
            phrase = audio[speech_start * HOP:speech_end * HOP]
            frames = phrase.reshape(-1, HOP)
            speech_rms = float(np.quantile(np.sqrt(np.mean(frames ** 2, axis=1)), .75))
            if min(breath_rms, speech_rms) <= .001:
                continue
            ratio = float(20 * np.log10(breath_rms / speech_rms))
            levels.append(ratio)
            durations.append((end - start) * 10)
            used.append({"id": key, "speaker": speaker, "wav_sha256": pcm_sha,
                         "breath_10ms": [start, end], "nearby_reference_10ms": [speech_start, speech_end],
                         "relative_rms_db": ratio})
    if len(used) < 50 or len({row["speaker"] for row in used}) < 10:
        raise ValueError("insufficient labeled human breaths survived level screening")
    write_json(args.out, {"source": "Manually annotated breaths and nearby 400 ms rms reference from fitting speakers only",
                          "respiro_pins_sha256": args.respiro_pins_sha256,
                          "respiro_result_sha256": args.respiro_result_sha256,
                          "count": len(used), "speakers": len({row["speaker"] for row in used}),
                          "median_db": median(levels), "median_ms": median(durations), "examples": used})


def read_pcm(path, expected):
    if digest(path) != expected["sha256"]:
        raise ValueError(f"archived waveform changed: {path}")
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth(), source.getnframes()) != (
                RATE, 1, 2, expected["samples"]):
            raise ValueError(f"unexpected original PCM contract: {path}")
        return source.readframes(expected["samples"])


def join_cue(cue, speech, target_db):
    """Set a quiet cue envelope and append the complete unmodified speech payload."""
    prefix = np.frombuffer(cue, dtype="<i2").astype(np.float64)
    word = np.frombuffer(speech, dtype="<i2").astype(np.float64)
    if min(len(prefix), len(word)) < HOP or not np.isfinite(target_db):
        raise ValueError("the isolation comparison needs complete native audio and a finite level reference")
    extent = min(80 * HOP, len(word)) // HOP * HOP
    speech_rms = float(np.quantile(np.sqrt(np.mean(word[:extent].reshape(-1, HOP) ** 2, axis=1)), .75))
    if speech_rms == 0:
        raise ValueError("the plain reference contains no measurable speech energy")
    fade = min(FADE_SAMPLES, len(prefix) // 2)
    envelope = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2
    prefix[:fade] *= envelope
    prefix[-fade:] *= envelope[::-1]
    input_rms = positive_rms(prefix)
    level = min(1.0, speech_rms * 10 ** (target_db / 20) / max(1, input_rms))
    conditioned = np.round(prefix * level).astype("<i2").tobytes()
    padding = bytes(SEAM_PAUSE_SAMPLES * 2)
    return conditioned + padding + speech, bytes(len(conditioned)) + padding + speech, level


def render_comparison(args):
    from replay_native_breath_codec import load_frames, load_inputs
    from replay_saved_talker_frames import prime_renderer, render
    from training_suite.training.sophon_voice.latent_targets import _wav

    panel, captured, references, timing = load_inputs(args)
    calibration = read_pinned(args.calibration, args.calibration_sha256)
    target_db = calibration["median_db"]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("native acoustic replay requires the exact broker-scoped CUDA device")
    fraction = args.memory_mib * (1024 ** 2) / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("allocator cap must fit the reserved device")
    torch.cuda.set_per_process_memory_fraction(fraction)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model.resolve()), S220_SLOTS="1", S220_NT="2", S220_AHEAD="0",
                      S220_KVC_WARM="0", S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0",
                      S220_HIFT_FOLD="1", S220_E2B_ALL="1", S220_RENDER_EVERY="2", E2V2_OUT_GAIN="0.5",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    torch.manual_seed(captured["seed"])
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    args.out.mkdir(mode=0o700)
    core = prime_renderer(engine)
    (args.out / "ready").touch()
    rows, tick = [], 0
    try:
        for index, case in enumerate(panel):
            key = case["id"]
            source = references[key]
            case_tick = tick
            tick += captured["rows"][key]["stock"]["frames"] + 1
            if source["role"] != "breath":
                continue
            plain = references[key.removesuffix("-breath") + "-plain"]
            if source["text"].removeprefix("[breath] ") != plain["text"] or plain["role"] != "plain":
                raise ValueError(f"case {key} lacks a matched plain lexical stream")
            source_arms = {STOCK: source["arms"]["stock"], PLAIN: plain["arms"]["stock"],
                           SHORT: source["arms"]["reset-after-short-breath"]}
            arms = {}
            for label, recorded in source_arms.items():
                path = args.reset / recorded["file"]
                read_pcm(path, recorded)
                output = args.out / f"{key}-{label}.wav"
                copyfile(path, output)
                if digest(output) != recorded["sha256"]:
                    raise ValueError(f"original waveform changed while copying {key}/{label}")
                arms[label] = {"file": output.name, "sha256": recorded["sha256"], "samples": recorded["samples"]}
            prefix_frames = source["short_breath_frames"]
            frames = load_frames(args.frames, captured["rows"], key)
            if not 0 < prefix_frames <= timing["short_prefix_frames"] or prefix_frames >= len(frames):
                raise ValueError(f"invalid registered isolated cue length for {key}")
            cue, plan, batches = render(engine, core, case, frames[:prefix_frames], case_tick, captured["seed"] + index)
            speech = read_pcm(args.reset / source_arms[PLAIN]["file"], source_arms[PLAIN])
            composite, delayed, level = join_cue(cue, speech, target_db)
            sample = (len(composite) - len(speech)) // 2
            for label, pcm in ((RAW_CUE, cue), (PREFIX, composite[:2 * sample]), (ISOLATED, composite), (DELAYED, delayed)):
                output = args.out / f"{key}-{label}.wav"
                _wav(output, pcm)
                arms[label] = {"file": output.name, "sha256": digest(output), "samples": len(pcm) // 2}
                if label in (ISOLATED, DELAYED):
                    retained = read_pcm(output, arms[label])[2 * sample:]
                    if retained != speech:
                        raise ValueError("candidate changed the matched lexical sample sequence")
            rows.append({"id": key, "partition": source["partition"], "role": source["role"], "reference": source["reference"],
                         "language": case["language"], "lexical_start_sample": sample,
                         "lexical_pcm_sha256": sha256(speech).hexdigest(), "prefix_frames": prefix_frames,
                         "cue_level_scale": level, "cue_adapter_plans": plan, "cue_decoder_batches": batches, "arms": arms})
            print(key, f"isolated {prefix_frames} Talker frames", flush=True)
    finally:
        with core.cv:
            core.stop = True
            core.cv.notify_all()
        core.th.join(timeout=3)
    write_json(args.out / "manifest.json", {
        "scope": "Offline original Talker frame replay and sample-exact lexical PCM. Separate E2 and HiFT sessions for cue and words.",
        "frame_manifest_sha256": args.frames_sha256, "stock_pcm_archive_sha256": args.reset_sha256,
        "calibration_sha256": args.calibration_sha256, "calibrated_gain_db": target_db,
        "voice_sha256": captured["voice_sha256"], "fade_samples": FADE_SAMPLES, "pause_samples": SEAM_PAUSE_SAMPLES,
        "rows": rows,
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(required=True)
    cal = stages.add_parser("calibrate")
    for name in ("respiro-pins", "respiro-result", "out"):
        cal.add_argument(f"--{name}", required=True, type=Path)
    for name in ("respiro-pins-sha256", "respiro-result-sha256"):
        cal.add_argument(f"--{name}", required=True)
    cal.set_defaults(run=calibrate)
    replay = stages.add_parser("render")
    for name in ("frames", "audio", "reset", "audit", "panel", "model", "upstream", "out", "calibration"):
        replay.add_argument(f"--{name}", required=True, type=Path)
    for name in ("frames-sha256", "audio-sha256", "reset-sha256", "audit-sha256", "calibration-sha256", "gpu"):
        replay.add_argument(f"--{name}", required=True)
    replay.add_argument("--memory-mib", required=True, type=int)
    replay.set_defaults(run=render_comparison)
    args = cli.parse_args()
    args.run(args)
