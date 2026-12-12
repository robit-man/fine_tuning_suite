"""Observe original HiFT pitch at each native vocoder boundary without changing PCM."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys
import wave

import torch
from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json
from prepare_delivery_word_pitch import index
from register_native_pitch_support import HOP, SAMPLE_RATE, word_frames


def observe_pitch(native_batch, calls, *, spectral=False):
    def batch(hift, requests):
        groups = defaultdict(list)
        for render, offset, final in requests:
            groups[render.mel_cum.shape[-1] - offset, bool(final)].append((render, offset))
        ordered = iter(groups.items())

        def record(_model, _arguments, pitch):
            (width, final), group = next(ordered)
            if pitch.ndim != 2 or len(group) != len(pitch) or pitch.shape[-1] > width:
                raise ValueError("the original HiFT pitch calls no longer match native batching")
            if not torch.isfinite(pitch).all():
                raise ValueError("the original HiFT returned nonfinite pitch")
            features = None
            if spectral and pitch.shape[-1]:
                from native_voicing import spectral_voicing_features

                features = spectral_voicing_features(_arguments[0], pitch.shape[-1]).tolist()
            for slot, ((render, offset), values) in enumerate(zip(group, pitch.tolist(), strict=True)):
                row = {"offset_frame": offset, "ready_mel_frames": offset + width, "final": final,
                       "committed_samples": render.off, "pitch_hz": values}
                if features is not None:
                    row["spectral_features"] = features[slot]
                calls.append(row)

        with hift.f0_predictor.register_forward_hook(record):
            audio = native_batch(hift, requests)
        if next(ordered, None) is not None:
            raise ValueError("the original HiFT left an unobserved pitch call")
        return audio

    return batch


def group_coverage(windows, frames, calls):
    left, focus, right = [word_frames([window], frames) for window in windows]
    earlier = set()
    if not focus:
        return {"status": "no_focus_frames"}
    for position, call in enumerate(calls):
        offset = call["offset_frame"]
        committed = (call["committed_samples"] + HOP - 1) // HOP
        ready = set(range(offset, offset + len(call["pitch_hz"])))
        if mutable := focus & ready.intersection(range(committed, frames)):
            return {"status": "full_focus" if mutable == focus else "partial_focus", "call": position,
                    "focus_frames": len(focus), "mutable_focus_frames": len(mutable),
                    "left_frames_ready": len(left & (earlier | ready)), "left_frames": len(left),
                    "right_frames_ready": len(right & ready), "right_frames": len(right)}
        earlier.update(ready)
    return {"status": "no_mutable_focus", "focus_frames": len(focus)}


def run(args):
    from native_delivery_pitch import load_engine
    from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
    from training_suite.training.sophon_voice.latent_targets import replay_latents

    audit = read_pinned(args.audit, args.audit_sha256)
    plan = read_pinned(args.trajectories, args.trajectories_sha256)
    stock = read_pinned(args.stock, plan["sources"]["stock"])
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("pitch observation must use the pinned original Talker renderer")
    verify_speech_assets(args.model, audit)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or not args.gpu.startswith("GPU-") or torch.cuda.device_count() != 1:
        raise ValueError("pitch observation requires its exact broker scope")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(20261211)
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()

    captures = index(stock["rows"], "id")
    result, coverage = {}, {}
    counts = defaultdict(Counter)
    for completed, (name, source) in enumerate(plan["trajectories"].items(), 1):
        path = Path(source["path"])
        wav_path = path.with_suffix(".wav")
        capture = captures[name]
        if (digest(path) != source["latent_sha256"] or digest(wav_path) != source["waveform_sha256"]
                or source["waveform_sha256"] != capture["waveform_sha256"] or source["samples"] != capture["replay_samples"]):
            raise ValueError(f"native stock source changed: {name}")
        with wave.open(str(wav_path), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                raise ValueError(f"native stock waveform geometry changed: {name}")
            archived = wav.readframes(wav.getnframes())
        calls = []
        frames = load_file(path, device="cuda")["frames"]
        pcm = replay_latents(core, engine, capture["language"], frames, capture["native_adapter_plans"],
                             capture["native_decoder_batches"], vocode=observe_pitch(engine.EN._hift_batch, calls, spectral=args.spectral))
        if pcm != archived or len(pcm) != 2 * source["samples"] or not calls:
            raise ValueError(f"the original pitch observation changed emitted PCM: {name}")
        result[name] = {"waveform_sha256": source["waveform_sha256"], "calls": calls}
        print(f"progress {completed}/{len(plan['trajectories'])} exact stock {name}", flush=True)

    for key, example in plan["examples"].items():
        name = example["trajectory"]
        frame_count = plan["trajectories"][name]["samples"] // HOP
        coverage[key] = {position: group_coverage(row["windows_s"], frame_count, result[name]["calls"])
                         for position, row in example["contexts"].items()}
        counts[example["cohort"]].update(row["status"] for row in coverage[key].values())
    if {cohort: sum(values.values()) for cohort, values in counts.items()} != plan["contexts"]:
        raise ValueError("native pitch observations must retain every registered word context")
    write_json(args.out / "observation.json", {
        "scope": "Original HiFT pitch predictions ready at stock replay vocoder boundaries and registered word coverage.",
        "source_sha256": digest(Path(__file__)), "trajectories_sha256": args.trajectories_sha256,
        "audit_sha256": args.audit_sha256, "voice_sha256": audit["conditioning"]["sha256"], "hop_samples": HOP,
        "sample_rate_hz": SAMPLE_RATE, "voiced_floor_hz": float(core.hift.m_source.l_sin_gen.voiced_threshold),
        "native_pcm_exact": len(result), "counts": counts, "coverage": coverage, "trajectories": result,
        "spectral_feature_source_sha256": digest(Path(__file__).with_name("native_voicing.py")) if args.spectral else None,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("audit", "trajectories", "stock", "model", "upstream", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audit-sha256", "trajectories-sha256", "gpu"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    cli.add_argument("--spectral", action="store_true")
    run(cli.parse_args())
