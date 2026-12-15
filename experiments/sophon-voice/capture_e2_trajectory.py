"""Capture paired frozen E2 blocks or a whole-utterance teacher for trajectory learning."""

import os
import sys
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, words, write_json
from e2_context import CommittedContext, render_blocks
from native_delivery_pitch import load_engine
from safetensors.torch import load_file

from training_suite.sophon_speech import MARKUP
from training_suite.training.sophon_voice.audit import (
    _verified_sources,
    verify_speech_assets,
)
from training_suite.training.sophon_voice.latent_targets import _wav


def run(a):
    receipt = read_pinned(a.receipt, a.receipt_sha256)
    audit = read_pinned(a.audit, a.audit_sha256)
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != a.gpu
        or not a.gpu.startswith("GPU-")
        or "," in a.gpu
        or torch.cuda.device_count() != 1
    ):
        raise ValueError("Use the scoped GPU")
    source = read_pinned(a.origin / "source.json", a.identity_sha256)
    if (
        _verified_sources(a.upstream, audit["source_revision"]) != audit["upstream_sources"]
        or source["voice_sha256"] != audit["conditioning"]["sha256"]
        or source["decoder_steps"] != 2
        or source["upstream_commit"] != audit["source_revision"]
    ):
        raise ValueError("The original engine and voice must match the audit")
    verify_speech_assets(a.model, audit)
    rows = read_pinned(a.origin / "summary.json", receipt["capture_sha256"])["rows"]
    selected = {row["id"]: row for row in receipt["rows"]}
    rows = {row["id"]: row for row in rows if row["id"] in selected}
    if (
        len(rows) != len(selected)
        or not selected
        or len(selected) != len(receipt["rows"])
        or len({r["script_sha256"] for r in selected.values()}) != len(selected)
    ):
        raise ValueError("Expected distinct scripts in the frozen panel")
    for key, row in rows.items():
        normalized = " ".join(words(MARKUP.sub("", row["tagged_text"])))
        if (
            sha256(normalized.encode()).hexdigest() != selected[key]["script_sha256"]
            or row["language"] != "en"
            or Path(key).name != key
        ):
            raise ValueError(f"Unexpected script or capture key {key}")
    if a.mode == "context":
        rows = {key: row for key, row in rows.items() if selected[key]["split"] == "development"}
    count = len(rows) * {"context": 6, "stock": 2, "whole": 1}[a.mode]
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(
        a.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    )
    os.environ.update(
        E2V2_OUT_GAIN="0.5", S220_EVTOK="1", S220_EVCAP_AT="20", S220_EVCAP_NEXT="20", S220_EVCAP_END="10"
    )
    sys.path.insert(0, str(a.upstream / "sophon_expressive"))
    engine, core = load_engine(a.model, replay=False)

    class Overlap(CommittedContext, engine.Stream):
        pass

    a.root.mkdir(mode=0o700)
    (a.root / "ready").touch()
    results = []
    with torch.no_grad():
        for key, row in rows.items():
            path = a.origin / f"{key}.safetensors"
            if digest(path) != row["latent_sha256"]:
                raise ValueError("Changed Talker frames")
            frames = load_file(path, device="cuda")["frames"]
            features = engine.Render(core, row["language"])
            for plan in row["native_adapter_plans"]:
                offset, end, _, _ = plan
                pre = engine.ad_batch(core, [frames[None, offset:end].float()])[0]
                features.ad_apply(pre, plan)
            target = features.pend
            mur, mr = core.prompts[row["language"]]
            spk = core.aff(core.spk[row["language"]])
            for width in (target.shape[-1],) if a.mode == "whole" else (16, 20):
                for right in (0, 1, 4) if a.mode == "context" else (0,):
                    torch.manual_seed(20261215)
                    render = engine.Render(core, row["language"])
                    stream = Overlap(core.dec, mur, mr, spk, ch=width, left=12, nt=2, cfg=0)
                    stream.use_graph = False
                    parts = list(render_blocks(stream, target, right))
                    mel = torch.cat(parts, dim=-1)
                    render.mel_cum = mel
                    (wave,) = engine.EN._hift_batch(core.hift, [(render, 0, True)])
                    pcm = (np.clip(render.after_wav(wave, 0), -1, 1) * 32767).astype("<i2").tobytes()
                    if len(pcm) != 2 * row["replay_samples"]:
                        raise ValueError("The replay duration changed")
                    dest = a.root / f"{key}-block-{width}-r{right}.wav"
                    _wav(dest, pcm)
                    source = a.root / f"{key}-block-{width}-r{right}.npy"
                    np.save(source, mel[0].cpu().numpy(), allow_pickle=False)
                    results.append(
                        {
                            "id": key,
                            "width": width,
                            "right": right,
                            "text": row["tagged_text"],
                            "file": dest.name,
                            "sha256": digest(dest),
                            "mel": source.name,
                            "mel_sha256": digest(source),
                            "samples": len(pcm) // 2,
                        }
                    )
                    print(f"{len(results)}/{count} {key} {width} {right}", flush=True)
    write_json(
        a.root / "blocks.json",
        {
            "scope": "Same native Talker frames and sample count, original seed and speaker, bounded eager context, one original HiFT pass. Eager evaluation sibling arms.",
            "source_sha256": a.receipt_sha256,
            "mode": a.mode,
            "identity_sha256": a.identity_sha256,
            "audit_sha256": a.audit_sha256,
            "rows": results,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("root", "model", "upstream", "audit", "receipt", "origin"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    cli.add_argument("--receipt-sha256", required=True)
    cli.add_argument("--audit-sha256", required=True)
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--memory-mib", required=True, type=int)
    cli.add_argument("--mode", choices=("context", "whole", "stock"), required=True)
    cli.add_argument("--identity-sha256", required=True)
    run(cli.parse_args())
