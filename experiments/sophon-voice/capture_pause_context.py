"""Observe incoming features on native scheduled speech and attach verified word clocks."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from fit_emitted_pause_boundary import HOP, clock_labels
from fit_opening_acoustics import engine_for
from fit_opening_codes import reserve_device
from native_pause_support import bound_clocks
from safetensors.torch import load_file

from training_suite.training.sophon_voice.latent_targets import replay_latents


def clocks(plan):
    counts = {"train": 64, "validation": 32, "held": 32}
    if plan["kind"] != "pause_context_v1" or set(plan["sets"]) != counts.keys():
        raise ValueError("Missing comparison group")
    seen, ids = set(), set()
    for split, n in counts.items():
        spec = plan["sets"][split]
        root = Path(spec["path"])
        params = SimpleNamespace(
            registration=root / "freeze/registration.json",
            stock=root / "stock/summary.json",
            whisper_plan=root / "whisper-plan.json",
            whisper=root / "whisper/summary.json",
            ctc=root / "ctc/summary.json",
            split="train" if split == "train" else "holdout",
            voice_sha256=plan["voice"],
            **{k + "_sha256": v for k, v in spec["pins"].items()},
        )
        _, rows, _, asr, ctc = bound_clocks(params)
        source = read_pinned(root / "stock/source.json", params.source_sha256)
        if (
            len(rows) != n
            or source["audit_sha256"] != plan["audit"]
            or source["seed"] != plan["seed"]
            or source["decoder_steps"] != 2
        ):
            raise ValueError("Different Talker or script count")
        for key, row in rows.items():
            text = tuple(words(row["tagged_text"]))
            if text in seen or key in ids or Path(key).name != key:
                raise ValueError("Duplicate or invalid script")
            seen.add(text)
            ids.add(key)
            path = root / "stock" / (key + ".safetensors")
            if digest(path) != row["latent_sha256"] or row["replay_samples"] % 480:
                raise ValueError("Changed latent or incomplete frame")
            ends = np.arange(HOP, row["replay_samples"] + 1, HOP)
            label, sites, _ = clock_labels(ends, list(text), ctc[key], asr[key])
            yield split, root / "stock", row, label, sites


def observer(vocode, trace):
    """Collect the entire incoming mel and only the pitch frames that drove emitted samples."""

    def call(hift, windows):
        groups = {}
        for i, (r, off, fin) in enumerate(windows):
            groups.setdefault((r.mel_cum.shape[-1] - off, bool(fin)), []).append(i)
        pitch = {}

        def hook(module, args, kwargs, result):
            key = (args[0].shape[-1], bool(kwargs.get("finalize", True)))
            for ix, curve in zip(groups.pop(key), result, strict=True):
                pitch[ix] = curve.detach().flatten()

        with hift.f0_predictor.register_forward_hook(hook, with_kwargs=True):
            audio = vocode(hift, windows)
        if groups or len(pitch) != len(windows):
            raise ValueError("Missing native pitch traces")
        for i, ((r, off, fin), wave) in enumerate(zip(windows, audio, strict=True)):
            start = trace["end"]
            stop = off * 480 + wave.shape[-1]
            if start % 480 or stop % 480 or start < off * 480 or stop < start:
                raise ValueError("Misaligned output window")
            selected = pitch[i][start // 480 - off : stop // 480 - off]
            if selected.numel() != (stop - start) // 480:
                raise ValueError("Pitch and scheduled PCM disagree")
            trace["pitch"].append(selected)
            trace["end"] = stop
            trace["mel"] = r.mel_cum
            trace["windows"].append([off, r.mel_cum.shape[-1], start // 480, stop // 480, int(fin)])
        return audio

    return call


def blocks(x):
    if not len(x) or any(t.ndim != 3 or t.shape[0] != 1 for t in x):
        raise ValueError("No native features")
    return torch.cat(x, dim=2)[0].float().cpu().numpy()


@torch.no_grad()
def capture(args):
    reserve_device(args.gpu, args.memory_mib)
    plan = read_pinned(args.plan, args.plan_sha256)
    audit = read_pinned(args.audit, plan["audit"])
    if plan["voice"] != audit["conditioning"]["sha256"]:
        raise ValueError("Unexpected voice")
    torch.manual_seed(plan["seed"])
    engine, core = engine_for(args, audit)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    records = []
    for split, folder, row, labels, sites in clocks(plan):
        key = row["id"]
        frames = load_file(folder / (key + ".safetensors"), device="cuda")["frames"]
        incoming = []

        def condition(features, offset, incoming=incoming):
            incoming.append(features.clone())
            return features

        trace = {"windows": [], "end": 0, "pitch": []}
        torch.manual_seed(plan["seed"])
        pcm = replay_latents(
            core,
            engine,
            row["language"],
            frames,
            row["native_adapter_plans"],
            row["native_decoder_batches"],
            condition=condition,
            vocode=observer(engine.EN._hift_batch, trace),
        )
        wave = pcm16(folder / (key + ".wav"), row["waveform_sha256"])
        if trace["end"] != row["replay_samples"] or not np.array_equal(
            np.frombuffer(pcm, dtype="<i2"), wave * 32768
        ):
            raise ValueError(f"Original sample mismatch for {key}")
        mel = blocks([trace["mel"]])
        features = blocks(incoming)
        pitch = torch.cat(trace["pitch"]).float().cpu().numpy()
        count = len(wave) // 480
        if (
            mel.shape != (80, count)
            or features.shape[-1] != count
            or len(labels) != 2 * count
            or pitch.shape != (count,)
            or not all(np.isfinite(a).all() for a in [features, mel, pitch])
        ):
            raise ValueError(f"Changed geometry for {key} {mel.shape} {features.shape} {pitch.shape} {count}")
        dest = args.out / (key + ".npz")
        np.savez_compressed(
            dest,
            mel=mel,
            features=features,
            pitch=pitch,
            windows=np.array(trace["windows"]),
            labels=labels,
            sites=sites,
        )
        records.append(
            {
                "id": key,
                "split": split,
                "frames": count,
                "file": str(folder / (key + ".wav")),
                "waveform_sha256": row["waveform_sha256"],
                "sha256": digest(dest),
                "first": words(row["tagged_text"])[0],
            }
        )
        print(f"{len(records)}/128 {key} original PCM exact", flush=True)
    write_json(
        args.out / "summary.json",
        {
            "plan_sha256": args.plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "records": records,
            "exact": len(records),
            "scope": plan["scope"],
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("plan", "model", "audit", "upstream", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    capture(cli.parse_args())
