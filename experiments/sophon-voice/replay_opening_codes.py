"""Isolate the contribution of the first Talker vector and first acoustic code to native PCM."""

import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import torch
from audit_opening_breath import digest, read_pinned, write_json
from fit_opening_codes import reserve_device, shift
from native_delivery_pitch import load_engine
from safetensors.torch import load_file

from training_suite.training.sophon_voice.audit import (
    _verified_sources,
    verify_speech_assets,
)
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def localized(original, start, learned):
    """One 40 ms code corresponds to two 20 ms conditioning columns."""
    if start:
        return original
    if original.ndim != 3 or original.shape[-1] < 2 or learned.shape != original[:, :, :2].shape:
        raise ValueError("Incompatible first decoder block")
    return torch.cat((learned, original[:, :, 2:]), dim=2)


def initial_event(text):
    """Preserve an explicitly requested nonverbal opening."""
    return text.lstrip().startswith("[")


@torch.no_grad()
def run(args):
    reserve_device(args.gpu, args.memory_mib)
    plan = read_pinned(args.plan, args.plan_sha256)
    fit = read_pinned(args.fit / "fit.json", args.fit_sha256)
    audit = read_pinned(args.audit, plan["audit"])
    weights = args.fit / "offset.safetensors"
    if (
        fit["plan_sha256"] != args.plan_sha256
        or digest(weights) != fit["weights"]
        or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]
    ):
        raise ValueError("Changed source or fit")
    verify_speech_assets(args.model, audit)
    offset = load_file(weights, device="cuda")["offset"]
    if offset.shape != (5120,) or not offset.isfinite().all():
        raise ValueError("Invalid opening offset")
    panel = plan["panel"]
    folder = Path(panel["path"])
    source = read_pinned(folder / "source.json", panel["source"])
    data = read_pinned(folder / "summary.json", panel["summary"])
    if (
        source["voice_sha256"] != audit["conditioning"]["sha256"]
        or source["upstream_commit"] != audit["source_revision"]
        or source["arm"] != "stock"
        or source["sample_rate_hz"] != 24000
        or source["decoder_steps"] != 2
        or not len(data["rows"]) == data["planned"] == data["replay_exact"]
        or plan["arms"] != ["stock", "zero", "vector", "localized"]
    ):
        raise ValueError("Changed native controls")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    os.environ.update(
        E2V2_OUT_GAIN="0.5", S220_EVTOK="1", S220_EVCAP_AT="20", S220_EVCAP_NEXT="20", S220_EVCAP_END="10"
    )
    engine, core = load_engine(args.model, replay=True)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    rows = []
    for i, row in enumerate(data["rows"]):
        key = row["id"]
        path = folder / (key + ".safetensors")
        if (
            Path(key).name != key
            or not row["native_replay_exact"]
            or digest(path) != row["latent_sha256"]
            or row["waveform_sha256"] != row["replay_sha256"]
            or digest(folder / (key + ".wav")) != row["waveform_sha256"]
            or row["native_adapter_plans"][0] != [0, 3, 0, 2]
        ):
            raise ValueError("Invalid native adapter window or original audio")
        frames = load_file(path, device="cuda")["frames"]
        protected = initial_event(row["tagged_text"])
        adjusted = shift(frames[None], offset * 0 if protected else offset)[0]
        zero = shift(frames[None], offset * 0)[0]
        if not torch.equal(frames, zero) or not torch.equal(frames[1:], adjusted[1:]):
            raise ValueError("Changed unselected Talker frames")
        old_mu, new_mu = (engine.ad_batch(core, [v[None, :3].float()])[0][:, :, :2] for v in (zero, adjusted))
        outputs = {}
        for name in plan["arms"]:
            torch.manual_seed(plan["seed"])
            signal = adjusted if name == "vector" else frames
            condition = None
            if name in ("zero", "localized"):
                learned = old_mu if name == "zero" else new_mu

                def condition(block, start, learned=learned):
                    return localized(block, start, learned)

            pcm = replay_latents(
                core,
                engine,
                row["language"],
                signal,
                row["native_adapter_plans"],
                row["native_decoder_batches"],
                condition=condition,
            )
            dest = args.out / f"{key}-{name}.wav"
            _wav(dest, pcm)
            checksum = digest(dest)
            if len(pcm) != 2 * row["replay_samples"] or (
                (name in ("stock", "zero") or protected) and checksum != row["replay_sha256"]
            ):
                raise ValueError(f"Clock or control mismatch for {key} {name}")
            outputs[name] = {"file": dest.name, "sha256": checksum}
            print(f"{4 * i + len(outputs)}/{4 * len(data['rows'])} {key} {name}", flush=True)
        rows.append(
            {
                "id": key,
                "text": row["tagged_text"],
                "language": row["language"],
                "samples": row["replay_samples"],
                "width": 16,
                "stock_sha256": row["waveform_sha256"],
                "protected": protected,
                "arms": outputs,
            }
        )
    write_json(
        args.out / "renders.json",
        {
            "rows": rows,
            "arms": plan["arms"],
            "plan_sha256": args.plan_sha256,
            "fit_sha256": args.fit_sha256,
            "replay_sha256": digest(Path(__file__)),
            "voice_sha256": source["voice_sha256"],
            "scope": "Stored native Talker frames through the original KV decoder and scheduled HiFT. Same voice and seed.",
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for field in ("audit", "model", "plan", "fit", "upstream", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--fit-sha256", required=True)
    run(cli.parse_args())
