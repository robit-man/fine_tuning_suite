"""Compare neutral guidance on either side of the original whispered E2 decode."""

import argparse
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_reference_residual import load_frozen_decoder, render_codes, write_waveform
from fit_paired_whisper_mel import HOP_SECONDS, verified_file
from fit_whisper_phone_aligned_mels import read_manifest
from fit_whisper_waveform_words import anchors
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets


STRENGTHS = (("half", .5), ("full", 1.))


def warp_grid(source_frames, target_frames, marks):
    """Map word midpoints and clip endpoints on the same native 20 ms clock."""
    source_stop, target_stop = source_frames * HOP_SECONDS, target_frames * HOP_SECONDS
    source_marks, target_marks = [0.], [0.]
    for mark in marks:
        neutral, directed = mark["neutral"], mark["directed"]
        before = (neutral["start_s"] + neutral["end_s"]) / 2
        after = (directed["start_s"] + directed["end_s"]) / 2
        if not (math.isfinite(before) and math.isfinite(after)
                and source_marks[-1] < before < source_stop and target_marks[-1] < after < target_stop):
            raise ValueError("Original paired word midpoints must be strictly monotone and inside the clips")
        source_marks.append(before)
        target_marks.append(after)
    source_marks.append(source_stop)
    target_marks.append(target_stop)
    sample_times = (np.arange(target_frames) + .5) * HOP_SECONDS
    warped = np.interp(sample_times, target_marks, source_marks) / HOP_SECONDS - .5
    return np.clip(warped, 0, source_frames - 1)


def warp(features, indices):
    positions = torch.as_tensor(indices, dtype=features.dtype, device=features.device)
    start, stop = positions.floor().long(), positions.ceil().long()
    return torch.lerp(features[..., start], features[..., stop], positions - start)


def selected_pair(item, short, longer, roots):
    key = item["pair"]
    if item["bank"] == "short":
        rows = (short[key, "neutral"], short[key, "whisper"])
        paths = [(row["e2_targets"], row["e2_targets_sha256"]) for row in rows]
        refs = {style: row["arms"]["code_only"] for style, row in zip(("neutral", "whisper"), rows, strict=True)}
    else:
        rows = (longer[key, "neutral"], longer[key, "directed"])
        paths = [(row["latents"], row["latents_sha256"]) for row in rows]
        refs = {style: row["waveform"] for style, row in zip(("neutral", "whisper"), rows, strict=True)}
    base = roots[item["bank"]]
    if any(row["actor"] != item["actor"] for row in rows):
        raise ValueError(f"Matched native voice changed for {key}")
    for ref in refs.values():
        verified_file(base, ref["file"], ref["sha256"])
    return rows[1]["seed"], refs, [load_file(verified_file(base, *path), device="cuda") for path in paths]


def render(args):
    short = read_manifest(args.root / "rendered.json", args.root / "render-evidence.sha256")
    long = read_manifest(args.extended / "native.json", args.extended / "native-evidence.sha256")
    registration = read_pinned(args.root / "registration.json", short["registration_sha256"])
    assets = registration["assets"]
    audit = read_pinned(Path(assets["audit"]["path"]), assets["audit"]["sha256"])
    if not (short["voice_sha256"] == long["voice_sha256"] == assets["voice_sha256"] == audit["conditioning"]["sha256"]):
        raise ValueError("Expected the same pinned original baked conditioning voice")
    selection = read_pinned(args.selection, args.selection_sha256)
    if len(selection) != 42 or len({row["id"] for row in selection}) != len(selection):
        raise ValueError("Expected the frozen 42-case fitting-only panel")
    support = anchors(args.root, args.extended, args.ears)
    options = SimpleNamespace(upstream=Path(assets["upstream"]), snapshot=Path(assets["model"]), gpu=args.gpu,
                              upstream_revision=assets["revision"], memory_mib=args.memory_mib,
                              seed=registration["seed"])
    verify_speech_assets(options.snapshot, audit)
    if _verified_sources(options.upstream, options.upstream_revision) != audit["upstream_sources"]:
        raise ValueError("Original E2 decoder sources changed since the speech audit")
    _, decoder, speaker, hift, _, stream_type, cache, _ = load_frozen_decoder(options)
    voice = load_file(options.snapshot / "voices/chelsie.safetensors", device="cuda")
    identity = speaker(voice["spk.en"].float())
    short_rows = {(row["case"], row["style"]): row for row in short["rows"]}
    long_rows = {(row["pair"], row["role"]): row for row in long["rows"]}
    roots = {"short": args.root, "long": args.extended}
    audio_dir = args.out / "rendered"
    audio_dir.mkdir(mode=0o700)
    proof_dir = args.out / "stock-verify"
    proof_dir.mkdir(mode=0o700)

    def decode(condition, seed):
        torch.cuda.manual_seed(seed)
        cache.clear()
        stream = stream_type(decoder, voice["prompt_mu.en"], voice["prompt_mel.en"], identity,
                             ch=16, left=12, nt=2, cfg=0)
        return render_codes(stream, condition)

    def record(mel, seed, path):
        torch.cuda.manual_seed(seed)
        pcm, _ = hift.inference(mel, finalize=True)
        return write_waveform(path, pcm, mel.shape[-1])

    rows, proven = [], set()
    with torch.inference_mode():
        for item in selection:
            key, actor = item["id"], item["actor"]
            seed, refs, (neutral, directed) = selected_pair(item, short_rows, long_rows, roots)
            condition, stock = directed["e2_condition"], directed["code_only_mel"]
            grid = warp_grid(neutral["code_only_mel"].shape[-1], stock.shape[-1], support[key])
            if actor not in proven:
                reproduced = decode(condition, seed)
                torch.testing.assert_close(reproduced, stock, atol=0, rtol=0)
                proof = record(reproduced, seed, proof_dir / f"{key}.wav")
                if proof["sha256"] != refs["whisper"]["sha256"]:
                    raise ValueError(f"Exact original code-only PCM changed for {key}")
                proven.add(actor)
            neutral_condition = warp(neutral["e2_condition"], grid)
            neutral_mel = warp(neutral["code_only_mel"], grid)
            arms = {}
            for label, strength in STRENGTHS:
                before = decode(torch.lerp(condition, neutral_condition, strength), seed)
                after = torch.lerp(stock, neutral_mel, strength)
                for path, mel in (("conditioning", before), ("mel", after)):
                    name = f"{path}_{label}"
                    proof = record(mel, seed, audio_dir / f"{key}-{name}.wav")
                    arms[name] = {**proof, "file": f"rendered/{proof['file']}"}
            rows.append({**item, "seed": seed, "reference": refs, "arms": arms,
                         "warp_word_anchors": len(support[key]),
                         "warped_source_seconds": (neutral["code_only_mel"].shape[-1] * HOP_SECONDS),
                         "target_seconds": stock.shape[-1] * HOP_SECONDS})
            if len(rows) == 1:
                write_json(args.out / "ready.json", {"pid": os.getpid(), "gpu": args.gpu,
                                                     "first_sha256": arms["conditioning_full"]["sha256"]})
            print(f"Matched code path arms {len(rows) * 4}/168", flush=True)
    write_json(args.out / "rendered.json", {"scope": "Matched source diagnostic before and after original E2",
                                           "rows": rows, "voice_sha256": assets["voice_sha256"], "gpu": args.gpu,
                                           "stock_reproduced_exact_actors": sorted(proven),
                                           "registered_selection_sha256": digest(args.selection)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "extended", "out", "selection"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--ears", nargs=2, type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    render(parser.parse_args())
