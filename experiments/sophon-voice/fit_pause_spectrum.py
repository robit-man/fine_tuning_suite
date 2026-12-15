"""Train a bounded acoustic correction through the frozen, phase-preserving native HiFT decoder."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import fit_pause_cursor
import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, words, write_json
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


def joined_wave(audio):
    """24 centers from three adjacent emissions. No padding at a packet boundary."""
    if audio.ndim != 2 or audio.shape[1] != 48 * HOP:
        raise ValueError("Expected three consecutive native outputs")
    # Match the native output soft limiter. The inputs already have the original 0.5 gain.
    amplitude = audio.abs()
    emitted = torch.where(amplitude <= 0.6, audio, audio.sign() * (0.6 + 0.4 * torch.tanh((amplitude - 0.6) / 0.4)))
    return emitted[:, 12 * HOP - HOP // 2 : 36 * HOP + HOP // 2]


def joined_levels(audio):
    return metrics(joined_wave(audio))


def relative_error(prediction, teacher, speech, original_db):
    """Bound the speech-band residual, including phase, relative to each protected frame."""
    residual_db = metrics(prediction - teacher)[1]
    # Use -55 dBFS as a denominator floor so quiet frames cannot dominate the fit.
    ratio = 10 ** ((residual_db - original_db.clamp_min(-55)) / 10)
    return (ratio * speech).amax(dim=1).mean()


def paired_reduction(plan):
    """Estimate typical excess over a paired speaker's own speech level on training only."""
    source = plan["paired_gaps"]
    data = read_pinned(Path(source["labels"]), source["sha256"])
    if not plan.get("joined") or not plan.get("relative_speech"):
        raise ValueError("Paired targets require the full speech guard")
    reserved = {
        tuple(words(r["tagged_text"]))
        for split in ("validation", "held")
        for r in rows_for(plan, split).values()
    }
    values = []
    for r in data["rows"]:
        if tuple(words(r["text"])) in reserved:
            raise ValueError("Paired gap text overlaps the evaluation")
        if [g["index"] for g in r["contrasts"]] != sorted(set(r["shared"])):
            raise ValueError("Unpaired response")
        values.extend(g["difference"]["low"] for g in r["contrasts"])
    if len(values) != source["sites"] or not values or not np.isfinite(values).all():
        raise ValueError("Missing paired spectral measurements")
    quantile = source.get("quantile", 0.5)
    if quantile not in (0.5, 0.75):
        raise ValueError("Unsupported paired training quantile")
    delta = float(np.quantile(values, quantile))
    if not 0 < delta <= 30:
        raise ValueError("Invalid paired gap difference")
    return delta


def reduction_target(original, floor, reduction_db):
    """Reduce only excess energy. Never raise quiet frames to the training reference."""
    return original - (original - floor).clamp(0, reduction_db)


def pooled_gap_error(predicted, target, mask):
    """Match summed low-band power, so a few strong pulses cannot hide among quiet frames."""
    def db_total(levels):
        power = torch.pow(10.0, levels / 10)
        return 10 * (power * mask).sum(dim=1).clamp_min(1e-12).log10()

    active = mask.any(dim=1)
    error = ((db_total(predicted) - db_total(target)) / 12).square()
    return (error * active).sum() / active.sum().clamp_min(1)


def loss_for(audio, teacher, positive, speech, target, *, joined=False, relative_speech=False,
             reduction_db=None, pooled=False):
    if relative_speech and not joined:
        raise ValueError("Relative waveform loss needs adjacent emissions")
    if joined:
        predicted_wave = joined_wave(audio)
        reference_wave = joined_wave(teacher)
        full = metrics(predicted_wave)
        original = metrics(reference_wave)
        pred = [a[:, 4:-4] for a in full]
        truth = [a[:, 4:-4] for a in original]
        # Penalize each window's worst local change. Neighboring speech can be
        # affected even when the corresponding mel frame was left untouched.
        penalty = audio.new_zeros(())
        for band in (1, 2):
            protected = speech & (original[band] >= -55)
            excess = ((full[band] - original[band]).abs() - 2).relu()
            penalty = penalty + ((excess * protected).amax(dim=1) / 3).square().mean()
        if relative_speech:
            penalty = penalty + relative_error(predicted_wave, reference_wave, speech, original[1])
        speech = speech[:, 4:-4]
    else:
        pred = metrics(F.pad(audio, (HOP // 2, HOP // 2), mode="reflect"))
        truth = metrics(F.pad(teacher, (HOP // 2, HOP // 2), mode="reflect"))
        penalty = audio.new_zeros(())
    wanted = positive
    guard = speech
    if reduction_db is not None:
        target = reduction_target(truth[0], target, reduction_db)
    error = ((pred[0] - target) / 12).square()
    loss = (error * wanted).sum() / wanted.sum().clamp_min(1)
    if pooled:
        if reduction_db is None or not joined or not relative_speech:
            raise ValueError("The power objective requires paired targets and protected speech")
        loss = loss + pooled_gap_error(pred[0], target, wanted)
    weight = 1 + guard.float() * 4
    for i in range(3):
        keep = weight * (~wanted) if i == 0 else weight
        distance = F.smooth_l1_loss(pred[i].clamp_min(-80) / 4, truth[i].clamp_min(-80) / 4, reduction="none")
        loss = loss + (keep * distance).sum() / keep.sum().clamp_min(1)
    return loss + penalty


def neighbors(examples, active):
    groups = []
    for start, center in examples.items():
        if not active[start : start + 16].any():
            continue
        if start - 16 not in examples or start + 16 not in examples:
            raise ValueError("Missing neighboring native output")
        adjacent = [examples[start + i] for i in (-16, 0, 16)]
        mel, source, mask, _, guard, audio = zip(*adjacent, strict=True)
        groups.append(
            (
                torch.stack(mel),
                torch.stack(source),
                torch.stack(mask),
                center[3],
                torch.cat(guard)[12:36],
                torch.cat(audio),
            )
        )
    if sum(int(row[2][1, 32:48].sum()) for row in groups) != int(active.sum()):
        raise ValueError("Partial native windows contain active frames")
    return groups


def training_windows(engine, core, clip, wave, row, active, ref, *, joined=False):
    """Save the true oscillator input for each native training window. Verify the whole utterance."""
    renderer = SimpleNamespace(mel_cum=None, off=0)
    mel = torch.from_numpy(clip["mel"]).cuda().unsqueeze(0)
    windows = iter(clip["windows"].tolist())
    parts = []
    examples = {}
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
            if not collect or (not joined and not active[start:finish].any()):
                continue
            if start - offset != 32 or finish - start != 16 or len(signals) != 1:
                raise ValueError("Different training schedule")
            positive = ref["target"] & active
            examples[start] = (
                mel[0, :, offset:end],
                signals[0][0],
                torch.from_numpy(active[offset:end]),
                torch.from_numpy(positive[start:finish]),
                torch.from_numpy(ref["speech"][start:finish]),
                wav[0, -16 * HOP :].float() * 0.5,
            )
    if next(windows, None) is not None or not np.array_equal(np.concatenate(parts), wave * 32768):
        raise ValueError("Cached incoming features did not reconstruct the entire original recording")
    return neighbors(examples, active) if joined else list(examples.values())


def modify(model, mel, active):
    if mel.ndim == 4:
        return model(mel.flatten(0, 1), active.flatten(0, 1)).reshape_as(mel)
    return model(mel, active)


def decode(hift, mel, source):
    if mel.ndim == 4:
        return decode(hift, mel.flatten(0, 1), source.flatten(0, 1)).reshape(len(mel), -1)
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
        chunks = training_windows(engine, core, clip, wave, row, active, ref, joined=plan.get("joined", False))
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
        if mel.ndim == 4:
            return joined_levels(x)[0][:, 4:-4]
        return metrics(F.pad(x, (HOP // 2, HOP // 2), mode="reflect"))[0]

    result = {}
    for name, model in {"stock": None, **models}.items():
        values = mel if model is None else modify(model, mel, active)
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
    reduction_db = paired_reduction(plan) if "paired_gaps" in plan else None
    torch.manual_seed(plan["seed"])
    engine, core = engine_for(args, read_pinned(args.audit, plan["audit"]))
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    x = collect(engine, core, plan, "train", det)
    hift = core.hift
    with torch.no_grad():
        joined = plan.get("joined", False)
        if joined:
            original = torch.cat(
                [decode(hift, m[None], a[None]) for m, a in zip(x[0][0], x[1][0], strict=True)], dim=1
            )
        else:
            original = decode(hift, x[0][:1], x[1][:1])
        if not torch.equal(original, x[-1][:1]):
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
            changed = modify(model, mel, active)
            predicted = decode(hift, changed, source)
            loss = loss_for(
                predicted,
                teacher,
                positive,
                speech,
                plan["level"],
                joined=joined,
                relative_speech=plan.get("relative_speech", False),
                reduction_db=reduction_db,
                pooled=plan.get("pooled_power", False),
            )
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
            "paired_reduction_db": reduction_db,
            "training_targets": int(x[3].sum()),
            "validation_windows": len(val[0]),
            "exact_sources": 96,
            "scope": "Three consecutive outputs with real neighboring context. Full waveform controls required."
            if joined
            else "Diagnostic 320 ms native windows with reflected STFT edges. Full waveform controls required.",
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
