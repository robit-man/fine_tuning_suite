"""Capture the native E2 solve with identical features and staggered packet origins."""

from argparse import ArgumentParser
from pathlib import Path

from safetensors.torch import save_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from render_e2_packet_lookahead import projected_features


PACKET = 16
HISTORY = 192


def packet_spans(total, origin):
    if total <= 0 or not 0 <= origin < PACKET:
        raise ValueError("Use a nonempty sequence and one interior packet offset")
    first = min(origin or PACKET, total)
    yield 0, first
    for start in range(first, total, PACKET):
        yield start, min(start + PACKET, total)


def trim_history(kvc, stream):
    """Keep exactly the same acoustic history duration at either clock origin."""
    excess = sum(mu.shape[-1] for _, mu in stream.chunks) - HISTORY
    while excess > 0:
        signals, mu = stream.chunks[0]
        size = mu.shape[-1]
        if size <= excess:
            stream.chunks.pop(0)
            excess -= size
        else:
            cropped = kvc.SL(signal[..., excess:].contiguous() for signal in signals)
            cropped.kv = [value[:, :, :, excess:].contiguous() for value in signals.kv]
            stream.chunks[0] = cropped, mu[..., excess:].contiguous()
            return


@torch.no_grad()
def trace_origin(kvc, stream, features, origin):
    total = features.shape[-1]
    if stream.ch != PACKET or total + PACKET >= stream.noise.shape[-1] - stream.P:
        raise ValueError("Packet-origin comparisons require the original, unwrapped E2 noise timeline")
    stream.left = HISTORY // PACKET + 2
    output, history, velocities = [], [], []
    projection = stream.est.proj_out
    intercepted = []

    def collect(_module, values):
        intercepted.append(values[0].detach())

    with projection.register_forward_pre_hook(collect):
        for start, stop in packet_spans(total, origin):
            trim_history(kvc, stream)
            stream.noff = start - stream.n * PACKET
            execution = kvc.start(stream, features[..., start:stop])
            noise = stream.noise[..., stream.P + start:stream.P + stop].float()
            if not torch.equal(noise, execution["x"]):
                raise ValueError("Absolute E2 noise changed with packet position")
            hidden_steps, velocity_steps = [], []
            for step in range(stream.nt):
                intercepted.clear()
                signal, mu, cond, spk, cache, width = kvc.inputs(stream, execution, step)
                velocity, keys = kvc.est_new(
                    stream.est, signal, mu, cond, spk, stream.ts[step:step + 1], execution["L"], cache, width,
                )
                hidden, = intercepted
                combined = kvc.comb(stream, velocity)
                dt = stream.ts[step + 1] - stream.ts[step]
                execution["x"] = execution["x"] + dt * combined
                execution["states"].append(execution["x"])
                execution["states"].kv.append(keys)
                # Record the unconditional decoder projection inputs, which use the released CFG=0 path.
                hidden_steps.append(hidden[0].float().cpu())
                velocity_steps.append(combined[0].transpose(0, 1).float().cpu())
            output.append(kvc.finish(stream, execution)[0].float().cpu())
            history.append(torch.stack(hidden_steps))
            velocities.append(torch.stack(velocity_steps))
    return {
        "mel": torch.cat(output, dim=-1).contiguous(),
        "hidden": torch.cat(history, dim=1).contiguous(),
        "velocity": torch.cat(velocities, dim=1).contiguous(),
    }


@torch.inference_mode()
def run(args):
    target = read_pinned(args.root / "context/summary.json", args.target_sha256)
    panel = read_pinned(args.root / "panel.json", target["panel_sha256"])
    identity = read_pinned(args.root / "render/source.json", target["source_sha256"])
    capture = read_pinned(args.root / "render/summary.json", target["capture_sha256"])
    if target["split"] != "fit" or capture["completed"] != capture["replay_exact"]:
        raise ValueError("Use the exact development capture")
    optimize = {row["id"]: row for row in panel if row["split"] == "fit" and row["partition"] == "optimize"}
    captured = {row["id"]: row for row in capture["rows"]}
    if not optimize or optimize.keys() - captured.keys():
        raise ValueError("Every optimizer script needs an original captured waveform")
    engine, core = load_audited_engine(args, identity)
    import e2v2_kvc as kvc

    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    rows = []
    for index, (name, item) in enumerate(optimize.items(), 1):
        row = captured[name]
        original = args.root / "render" / f"{name}.wav"
        if (digest(original) != row["waveform_sha256"] or row["tagged_text"] != item["tagged"]
                or digest(original.with_suffix(".safetensors")) != row["latent_sha256"]):
            raise ValueError("An original optimizer waveform or its native frames changed")
        features = projected_features(engine, core, original, row)
        saved = {}
        for origin in (0, 8):
            stream = engine.Render(core, row["language"]).v2
            if stream.cfg != 0:
                raise ValueError("The projection traces require the original direct E2 path without CFG")
            saved.update({f"{key}_{origin}": value for key, value in trace_origin(kvc, stream, features, origin).items()})
        name_s = f"{name}.safetensors"
        save_file(saved, args.out / name_s)
        rows.append({"id": name, "file": name_s, "sha256": digest(args.out / name_s),
                     "waveform_sha256": row["waveform_sha256"], "frames": features.shape[-1],
                     "hidden_width": saved["hidden_0"].shape[-1]})
        print(f"complete {index}/{len(optimize)}", flush=True)
    write_json(args.out / "summary.json", {
        "scope": "Original E2 KVC eager solves at two origins with identical absolute noise IDs and acoustic history length",
        "origins": [0, 8], "packet_frames": PACKET, "history_frames": HISTORY,
        "source_sha256": target["source_sha256"], "capture_sha256": target["capture_sha256"],
        "panel_sha256": target["panel_sha256"], "target_sha256": args.target_sha256, "rows": rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "model", "audit", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("gpu", "target-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
