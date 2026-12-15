"""Factor out shared flow initialization on the native schedule without changing voice or tokens."""

import os
import sys
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_opening_frames import describe, waveform
from fit_opening_codes import reserve_device
from safetensors.torch import load_file

from training_suite.sophon_speech import MARKUP
from training_suite.training.sophon_voice.audit import (
    _verified_sources,
    verify_speech_assets,
)
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def replace_initial_noise(stream, offset, blocks):
    """Select a replacement slice from the same fixed noise table. Preserve the cached prompt state."""
    start = stream.P
    end = start + stream.ch
    source = start + offset
    if (
        offset < 0
        or offset % stream.ch
        or end + offset > stream.noise.shape[-1]
        or start + (blocks + 1) * stream.ch >= stream.noise.shape[-1]
    ):
        raise ValueError("Unusable or wrapped decoder noise window")
    if offset:
        noise = stream.noise.clone()
        noise[:, :, start:end] = stream.noise[:, :, source : source + stream.ch]
        stream.noise = noise


def render_probe(engine, core, frames, row, offset, seed):
    from hashlib import sha256

    record = {}

    def tensor_hash(tensor):
        return sha256(tensor.float().contiguous().cpu().numpy().tobytes()).hexdigest()

    class Render(engine.Render):
        def __init__(self, core, lang):
            super().__init__(core, lang)
            stream = self.v2
            replace_initial_noise(stream, offset, sum(row["native_decoder_batches"]))
            record["first_noise"] = tensor_hash(stream.noise[:, :, stream.P : stream.P + stream.ch])
            record["prompt_mel"] = tensor_hash(stream.mr)
            record["prompt_final_log_mel"] = float(stream.mr[:, :, -2:].mean())

        def after_mel(self, mel, fin):
            if self.mel_cum is None:
                record["first_log_mel"] = float(mel[:, :, :2].mean())
                record["next_log_mel"] = float(mel[:, :, 2:4].mean())
            return super().after_mel(mel, fin)

    def pitch(_module, _args, result):
        if "initial_hz" not in record:
            record["initial_hz"] = result.flatten()[:4].float().tolist()

    def condition(features, start):
        if not start:
            record["conditioning"] = tensor_hash(features)
        return features

    backend = SimpleNamespace(Render=Render, ad_batch=engine.ad_batch, EN=engine.EN, e2b_all=engine.e2b_all)
    torch.manual_seed(seed)
    hook = core.hift.f0_predictor.register_forward_hook(pitch)
    try:
        pcm = replay_latents(
            core,
            backend,
            row["language"],
            frames,
            row["native_adapter_plans"],
            row["native_decoder_batches"],
            condition=condition,
        )
    finally:
        hook.remove()
    return pcm, record


def run(args):
    from native_delivery_pitch import load_engine

    reserve_device(args.gpu, args.memory_mib)
    plan = read_pinned(args.plan, args.plan_sha256)
    audit = read_pinned(args.audit, plan["audit"])
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("Engine source changed")
    verify_speech_assets(args.model, audit)
    capture = plan["panel"]
    root = Path(capture["path"])
    source = read_pinned(root / "source.json", capture["source"])
    if (
        source["arm"] != "stock"
        or source["voice_sha256"] != audit["conditioning"]["sha256"]
        or source["upstream_commit"] != audit["source_revision"]
        or source["decoder_steps"] != 2
    ):
        raise ValueError("Expected original voice and decoder")
    plain = {}
    for row in read_pinned(root / "summary.json", capture["summary"])["rows"]:
        if not MARKUP.search(row["tagged_text"]):
            plain.setdefault(row["waveform_sha256"], row)
    offsets = plan["offsets"]
    if len(plain) != plan["unique_plain"] or offsets[0] != 0 or len(set(offsets)) != len(offsets):
        raise ValueError("Unexpected probe geometry")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    os.environ.update(
        E2V2_OUT_GAIN="0.5", S220_EVTOK="1", S220_EVCAP_AT="20", S220_EVCAP_NEXT="20", S220_EVCAP_END="10"
    )
    engine, core = load_engine(args.model, replay=True)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    records = []
    takes = {offset: [] for offset in offsets}
    for key, row in plain.items():
        ident = row["id"]
        path = root / (ident + ".safetensors")
        if (
            digest(path) != row["latent_sha256"]
            or not row["native_replay_exact"]
            or key != row["replay_sha256"]
            or digest(root / (ident + ".wav")) != key
        ):
            raise ValueError("Changed native input")
        frames = load_file(path, device="cuda")["frames"]
        entries = []
        for offset in offsets:
            pcm, meta = render_probe(engine, core, frames, row, offset, plan["seed"])
            dest = args.out / f"{ident}-{offset}.wav"
            _wav(dest, pcm)
            pin = digest(dest)
            if (not offset and pin != key) or len(pcm) != row["replay_samples"] * 2:
                raise ValueError("Unmatched stock audio or duration")
            entries.append({**meta, "offset": offset, "file": dest.name, "sha256": pin})
            takes[offset].append({"id": ident, "first": words(row["tagged_text"])[0], "pcm": waveform(dest, pin)})
            print(
                f"{len(records) * len(offsets) + len(entries)}/{len(plain) * len(offsets)} {ident} {offset}",
                flush=True,
            )
        if (
            len({e["first_noise"] for e in entries}) != len(offsets)
            or len({(e["conditioning"], e["prompt_mel"]) for e in entries}) != 1
        ):
            raise ValueError("Failed to isolate first-block noise")
        records.append({"id": ident, "arms": entries})
    summaries = {}
    for i, offset in enumerate(offsets):
        entries = [row["arms"][i] for row in records]
        profile = describe(takes[offset])
        pitch = np.array([e["initial_hz"] for e in entries])
        summaries[str(offset)] = {
            "profile": profile,
            "pitch_median_hz": np.median(pitch, axis=0).tolist(),
            "voiced_first_frames": int((pitch[:, 0] > 10).sum()),
            "initial_log_mel": float(np.median([e["first_log_mel"] for e in entries])),
            "next_log_mel": float(np.median([e["next_log_mel"] for e in entries])),
        }
    write_json(
        args.out / "renders.json", {"plan_sha256": args.plan_sha256, "rows": records, "summaries": summaries}
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("audit", "model", "plan", "upstream", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    cli.add_argument("--plan-sha256", required=True)
    run(cli.parse_args())
