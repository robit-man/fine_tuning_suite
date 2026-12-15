"""Train a bounded acoustic correction through the frozen, phase-preserving native HiFT decoder."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import fit_pause_cursor
import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, write_json
from audit_pause_context import read_clip
from fit_opening_acoustics import engine_for
from fit_opening_codes import reserve_device
from fit_pause_context import evidence, reference
from fit_pause_cursor import inputs, predict, rows_for, tokenizer_for
from pause_selection import PhaseDetector
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

HOP = 480


class PauseSpectrum(nn.Module):
    """Frame-local decoder adjustment driven by the frozen acoustic and cursor classifier."""

    def __init__(self, channels):
        super().__init__()
        if channels not in (3, 8):
            raise ValueError("Unexpected frequency range")
        self.channels = channels
        self.net = nn.Sequential(nn.Linear(80, 32), nn.SiLU(), nn.Linear(32, channels))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, active, strength=1.0):
        if (
            x.ndim != 3
            or x.shape[1] != 80
            or active.shape != (len(x), x.shape[2])
            or active.dtype != torch.bool
            or not 0 <= strength <= 1
        ):
            raise ValueError("Invalid mel, selection or strength")
        if not strength:
            return x
        delta = self.net((x.transpose(1, 2) + 5.0) / 4.0).transpose(1, 2).tanh() * 5
        low = x[:, : self.channels]
        return torch.cat((torch.where(active[:, None], low + delta * strength, low), x[:, self.channels :]), dim=1)


def detector(root, plan):
    if plan["kind"] == "pause_spectrum_v2":
        return PhaseDetector(root, plan)
    cursor = read_pinned(root / "cursor-plan.json", plan["detector_plan"])
    fit = read_pinned(root / "cursor/fit.json", plan["detector_fit"])
    path = root / "cursor/joint.npz"
    stats = read_pinned(root / "stats.json", plan["stats"])
    if (
        fit["plan_sha256"] != plan["detector_plan"]
        or digest(path) != fit["weights"]["joint"]
        or fit["code_sha256"] != digest(Path(fit_pause_cursor.__file__))
        or not all(fit["validation"]["joint"]["checks"].values())
        or any(cursor[k] != plan[k] for k in ("summary", "capture", "source_plan", "tokenizer_sha256"))
        or stats["groups"]["human"]["core"]["low"][1] != plan["level"]
        or plan["kind"] != "pause_spectrum_v1"
        or plan["primary"] != "low"
        or plan["channels"] != {"low": 3, "wide": 8}
    ):
        raise ValueError("Different trained detector or target")
    with np.load(path) as f:
        return tokenizer_for(cursor), dict(f), fit["cutoffs"]["joint"]


def select(clip, row, det, *, training=False):
    if isinstance(det, PhaseDetector):
        return det.select(clip, row, training=training)
    tokenizer, state, threshold = det
    return predict(state, inputs(clip, row, tokenizer, True)) > threshold


def metrics(audio):
    # Full windows on the original clock, using the same Hann and frequency bins as the audit.
    blocks = audio.unfold(1, 960, HOP)
    window = torch.hann_window(960, periodic=False, device=audio.device)
    power = torch.fft.rfft(blocks * window).abs().square() * (2.0 / (960 * window.square().sum()))

    def level(x):
        return 10 * x.sum(-1).clamp_min(1e-12).log10()

    return level(power[:, :, 1:6]), level(power[:, :, 6:161]), level(power[:, :, 161:-1])


def loss_for(audio, teacher, positive, speech, target):
    # A valid center at frame j is surrounded by samples [j-0.5, j+1.5).
    # Use half-hop padding at each training crop edge. Score complete waveforms separately.
    pred = metrics(F.pad(audio, (HOP // 2, HOP // 2), mode="reflect"))
    truth = metrics(F.pad(teacher, (HOP // 2, HOP // 2), mode="reflect"))
    wanted = positive
    guard = speech
    error = ((pred[0] - target) / 12).square()
    loss = (error * wanted).sum() / wanted.sum().clamp_min(1)
    weight = 1 + guard.float() * 4
    for i in range(3):
        keep = weight * (~wanted) if i == 0 else weight
        distance = F.smooth_l1_loss(pred[i].clamp_min(-80) / 4, truth[i].clamp_min(-80) / 4, reduction="none")
        loss = loss + (keep * distance).sum() / keep.sum().clamp_min(1)
    return loss


def training_windows(engine, core, clip, wave, row, active, ref):
    """Save the true oscillator input for each native training window. Verify the whole utterance."""
    renderer = SimpleNamespace(mel_cum=None, off=0)
    mel = torch.from_numpy(clip["mel"]).cuda().unsqueeze(0)
    windows = iter(clip["windows"].tolist())
    parts = []
    examples = []
    for count in row["native_decoder_batches"]:
        info = [next(windows) for _ in range(count)]
        stop = info[0][1]
        if any(entry[1] != stop for entry in info):
            raise ValueError("Inconsistent decoder batch")
        renderer.mel_cum = mel[:, :, :stop]
        batch = [(renderer, entry[0], bool(entry[4])) for entry in info]
        collect = len(info) == 1 and info[0][4] == 0 and stop - info[0][0] == 56
        signals = []

        def hook(module, args, output, signals=signals):
            signals.append(output[0].transpose(1, 2))

        with core.hift.m_source.register_forward_hook(hook):
            result = engine.EN._hift_batch(core.hift, batch)
        for (offset, end, start, finish, final), wav in zip(info, result, strict=True):
            if renderer.off != start * HOP:
                raise ValueError("Original clock changed")
            pcm = engine.Render.after_wav(renderer, wav, offset)
            parts.append((np.clip(pcm, -1, 1) * 32767).astype("<i2"))
            if not collect or not active[start:finish].any():
                continue
            if start - offset != 32 or finish - start != 16 or len(signals) != 1:
                raise ValueError("Different training schedule")
            positive = ref["target"] & active
            examples.append(
                (
                    mel[0, :, offset:end],
                    signals[0][0],
                    torch.from_numpy(active[offset:end]),
                    torch.from_numpy(positive[start:finish]),
                    torch.from_numpy(ref["speech"][start:finish]),
                    wav[0, -16 * HOP :].float() * 0.5,
                )
            )
    if next(windows, None) is not None or not np.array_equal(np.concatenate(parts), wave * 32768):
        raise ValueError("Cached incoming features did not reconstruct the entire original recording")
    return examples


def decode(hift, mel, source):
    padding = hift.f0_predictor.condnet[0].causal_padding
    return hift.decode(mel[:, :, :-padding], source, finalize=False)[:, -16 * HOP :] * 0.5


@torch.no_grad()
def collect(engine, core, plan, split, det):
    pooled = []
    active_sites = 0
    rows = rows_for(plan, split)
    for i, record in enumerate(evidence(plan, split), 1):
        clip, wave = read_clip(Path(plan["capture"]), record)
        row = rows[record["id"]]
        active = select(clip, row, det, training=split == "train")
        ref = reference(clip, wave)
        chunks = training_windows(engine, core, clip, wave, row, active, ref)
        pooled.extend(chunks)
        active_sites += int((active & ref["target"]).sum())
        print(f"capture {split} {i}/{len(rows)} {row['id']} exact", flush=True)
    packed = tuple(torch.stack(values).cuda() for values in zip(*pooled, strict=True))
    if len(packed) != 6 or not active_sites or int(packed[3].sum()) != active_sites:
        raise ValueError("Missing registered target frames")
    if isinstance(det, PhaseDetector):
        expected = det.expected["crossfit" if split == "train" else split]
        if active_sites != expected["correct"]:
            raise ValueError("Changed target count")
    return packed


@torch.no_grad()
def validation(hift, packed, models):
    mel, source, active, positive, _guard, _teacher = packed

    def levels(x):
        return metrics(F.pad(x, (HOP // 2, HOP // 2), mode="reflect"))[0]

    result = {}
    for name, model in {"stock": None, **models}.items():
        values = mel if model is None else model(mel, active)
        audio = torch.cat([decode(hift, a, b) for a, b in zip(values.split(6), source.split(6), strict=True)])
        if not torch.isfinite(audio).all():
            raise ValueError("Invalid output audio")
        if model is None:
            baseline = levels(audio)
        scores = levels(audio)
        mask = positive
        result[name] = {
            "selected": int(positive.sum()),
            "measured": int(mask.sum()),
            "median_low_dbfs": float(scores[mask].quantile(0.5)),
            "median_drop_db": float((baseline - scores)[mask].quantile(0.5)),
        }
    return result


def run(args):
    reserve_device(args.gpu, args.memory_mib)
    plan = read_pinned(args.plan, args.plan_sha256)
    det = detector(args.plan.parent, plan)
    torch.manual_seed(plan["seed"])
    engine, core = engine_for(args, read_pinned(args.audit, plan["audit"]))
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    x = collect(engine, core, plan, "train", det)
    hift = core.hift
    with torch.no_grad():
        if not torch.equal(decode(hift, x[0][:1], x[1][:1]), x[-1][:1]):
            raise ValueError("Differentiable reference diverged from original native decoder")
    torch.manual_seed(plan["seed"])
    models = {k: PauseSpectrum(n).cuda() for k, n in plan["channels"].items()}
    optimizer = torch.optim.Adam([p for m in models.values() for p in m.parameters()], lr=plan["lr"])
    for step in range(1, plan["steps"] + 1):
        ids = torch.randperm(len(x[0]), device="cuda")[: plan["batch"]]
        mel, source, active, positive, speech, teacher = [a[ids] for a in x]
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for model in models.values():
            changed = model(mel, active)
            predicted = decode(hift, changed, source)
            loss = loss_for(predicted, teacher, positive, speech, plan["level"])
            if not loss.isfinite():
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            losses.append(float(loss.detach()))
        optimizer.step()
        print(f"{step}/{plan['steps']} low={losses[0]:.5f} wide={losses[1]:.5f}", flush=True)
    weights = {}
    for name, model in models.items():
        path = args.out / (name + ".safetensors")
        save_file(model.eval().cpu().state_dict(), path)
        weights[name] = digest(path)
        model.cuda()
    print("validation started", flush=True)
    val = collect(engine, core, plan, "validation", det)
    stats = validation(hift, val, models)
    write_json(
        args.out / "fit.json",
        {
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "weights": weights,
            "stats": stats,
            "training_windows": len(x[0]),
            "training_targets": int(x[3].sum()),
            "validation_windows": len(val[0]),
            "exact_sources": 96,
            "scope": "Diagnostic 320 ms native windows with reflected STFT edges. Full waveform controls required.",
        },
    )
    print("validation complete", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("model", "upstream", "plan", "audit", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    cli.add_argument("--gpu", required=True)
    run(cli.parse_args())
