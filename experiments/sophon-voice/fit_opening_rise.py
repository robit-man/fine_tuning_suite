"""Train the native transition into speech against measured quiet envelopes."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, write_json
from fit_opening_acoustics import capture, db, engine_for
from fit_opening_codes import admitted, reserve_device
from probe_startup_response import decode, excitation_for, quiet_waveforms
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

BIN = 120
BINS = 16


class OpeningRise(nn.Module):
    """Use the already buffered acoustic context, without access to text or timing labels."""

    prefix_frames = 3

    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(160, 48), nn.SiLU(), nn.Linear(48, 240))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, mel, strength=1.0):
        if mel.ndim != 3 or mel.shape[1] != 80 or not 0 <= strength <= 1:
            raise ValueError("Invalid opening geometry or strength")
        if not strength or mel.shape[-1] < 8:
            return mel
        x = mel[:, :, :8].reshape(len(mel), 20, 4, 8).mean(dim=2)
        delta = self.project((x.flatten(1) + 6) / 4).reshape(len(mel), 80, 3)
        return torch.cat((mel[:, :, :3] + strength * 7 * delta.tanh(), mel[:, :, 3:]), dim=2)


def speech_guard(start_s):
    # Leave one entire mel hop ahead of the first aligned native word.
    if not np.isfinite(start_s) or start_s < 0.06:
        raise ValueError("No verified lead-in")
    return min(BINS, round(start_s * 200) - 4)


def measure(wave):
    x = np.asarray(wave[: BIN * BINS], dtype=np.float64).reshape(BINS, BIN)
    bands = np.fft.rfft(x * np.hanning(BIN), axis=1)[:, 1:]
    powers = (np.abs(bands.reshape(BINS, 6, 10)) ** 2).mean(-1)
    return np.column_stack(((x**2).mean(-1), powers))


def targets(waves, codes):
    # Equal speaker mass and equal family mass per speaker in each supported bin.
    banks = [defaultdict(lambda: defaultdict(list)) for _ in range(BINS)]
    for row in codes["rows"]:
        if not row["eligible"]:
            continue
        power = measure(waves[row["id"]])
        for i in range(speech_guard(row["first_word"]["start_s"])):
            if power[i, 0] <= 1e-5:
                banks[i][row["speaker"]][row["family"]].append(power[i])
    averages, counts = [], []
    for bank in banks:
        if len(bank) < 2:
            raise ValueError("Insufficient quiet coverage")
        speakers = []
        for families in bank.values():
            speakers.append(np.mean([np.mean(v, axis=0) for v in families.values()], axis=0))
        averages.append(np.mean(speakers, axis=0))
        counts.append(sum(len(v) for families in bank.values() for v in families.values()))
    return 10 * np.log10(np.maximum(1e-12, averages)), counts


def rise_loss(audio, teacher, target, guard, *, joint):
    if audio.shape != teacher.shape or guard.shape != (len(audio),) or target.shape != (BINS, 7):
        raise ValueError("Incompatible supervision")
    truth = teacher.detach().unfold(1, BIN, BIN)
    pred = audio.unfold(1, BIN, BIN)
    index = torch.arange(pred.shape[1], device=audio.device)
    speech = index[None, :] >= guard[:, None]
    quiet = ~speech[:, :BINS]
    level = db(pred)
    envelope = ((level[:, :BINS] - target[None, :, 0]) / 12).square()
    loss = (envelope * quiet).sum() / quiet.sum()

    def bands(windows):
        return torch.fft.rfft(windows * torch.hann_window(BIN, periodic=False, device=audio.device)).abs()[:, :, 1:]

    spectrum, ref = bands(pred), bands(truth)
    if joint:
        spectral_db = db(spectrum[:, :BINS].reshape(len(audio), BINS, 6, 10))
        error = ((spectral_db - target[None, :, 1:]) / 15).square().mean(-1)
        loss = loss + 0.45 * (error * quiet).sum() / quiet.sum()
    # Upweight early speech bins so a long unchanged suffix cannot hide an erased consonant.
    protect = speech * (1 + 4 * (index[None, :] < 28))
    energy = F.smooth_l1_loss(level / 3, db(truth) / 3, reduction="none")
    detail = F.smooth_l1_loss((spectrum * 50).log1p(), (ref * 50).log1p(), reduction="none").mean(-1)
    return loss + (protect * (2 * energy + 2 * detail)).sum() / protect.sum()


def guards(register, groups):
    result = {}
    for row in register["qualified"]:
        onset = row["anchors"][0]
        if onset["word_index"] != 0:
            continue
        key = row["native_reference"]
        g = speech_guard(onset["native"]["start_s"])
        if result.setdefault(key, g) != g:
            raise ValueError("Inconsistent first word timing")
    return {name: [result[key] for key in group] for name, group in groups.items()}


@torch.no_grad()
def evaluate(engine, hift, x, models, guard):
    source = excitation_for(engine, hift, x)
    rows = {}
    for name, model in {"stock": None, **models}.items():
        mel = x if model is None else model(x)
        if not torch.equal(mel[:, :, 3:], x[:, :, 3:]):
            raise ValueError("Unbounded correction")
        audio = 0.5 * decode(hift, mel, source)
        if not torch.isfinite(audio).all():
            raise ValueError("Nonfinite validation")
        bins = db(audio.unfold(1, BIN, BIN))
        if name == "stock":
            original = bins
        speech = torch.arange(bins.shape[1], device=x.device)[None, :] >= guard[:, None]
        first = db(audio[:, :960])
        rows[name] = {
            "level_dbfs": first.tolist(),
            "median_dbfs": float(first.quantile(0.5)),
            "second_median_dbfs": float(db(audio[:, 960:1920]).quantile(0.5)),
            "protected_mae_db": float((bins - original)[speech].abs().mean()),
            "median_5ms": bins.quantile(0.5, dim=0).tolist(),
        }
    return rows


def run(args):
    reserve_device(args.gpu, args.memory_mib)
    plan = read_pinned(args.plan, args.plan_sha256)
    audit = read_pinned(args.audit, plan["audit"])
    codes = read_pinned(args.codes, plan["targets"])
    groups = admitted(plan, codes, read_pinned(args.exclude, plan["exclude"]), audit)
    if (
        plan["kind"] != "opening_rise_v1"
        or plan["prefix_frames"] != 3
        or plan["guard_lead_ms"] != 20
        or plan["protect_ms"] != 80
        or {k: len(v) for k, v in groups.items()} != {"train": 40, "validation": 32}
    ):
        raise ValueError("Different geometry or split")
    register = read_pinned(Path(plan["train"]["path"]).parent / "registered-word-targets.json", plan["cadence"])
    timing = guards(register, groups)
    waves = quiet_waveforms(Path(plan["corpus"]), plan["takes"], codes)
    reference, counts = targets(waves, codes)
    torch.manual_seed(plan["seed"])
    engine, core = engine_for(args, audit)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    data = capture(engine, core, groups, plan)
    x, hift = data["train"], core.hift
    guard = {k: torch.tensor(v, device=x.device) for k, v in timing.items()}
    target = torch.tensor(reference, device=x.device, dtype=torch.float32)
    with torch.no_grad():
        source = excitation_for(engine, hift, x)
        teacher = 0.5 * decode(hift, x, source)
    torch.manual_seed(plan["seed"])
    models = {name: OpeningRise().cuda() for name in ("level", "joint")}
    models["joint"].load_state_dict(models["level"].state_dict())
    optimizer = torch.optim.Adam([p for m in models.values() for p in m.parameters()], lr=plan["learning_rate"])
    for step in range(1, plan["steps"] + 1):
        idx = torch.randperm(len(x), device=x.device)[: plan["batch"]]
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for name, model in models.items():
            mel = model(x[idx])
            audio = 0.5 * decode(hift, mel, source[idx])
            loss = rise_loss(audio, teacher[idx], target, guard["train"][idx], joint=name == "joint")
            loss = loss + 0.002 * (mel[:, :, :3] - x[idx, :, :3]).square().mean()
            if not loss.isfinite():
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            losses.append(float(loss.detach()))
        optimizer.step()
        print(f"{step}/{plan['steps']} level={losses[0]:.6f} joint={losses[1]:.6f}", flush=True)
    weights = {}
    for name, model in models.items():
        path = args.out / (name + ".safetensors")
        save_file(model.eval().cpu().state_dict(), path)
        model.cuda()
        weights[name] = digest(path)
    print("validation started", flush=True)
    stats = {key: evaluate(engine, hift, mel, models, guard[key]) for key, mel in data.items()}
    write_json(
        args.out / "fit.json",
        {
            "scope": plan["scope"],
            "plan_sha256": args.plan_sha256,
            "weights": weights,
            "stats": stats,
            "training_code_sha256": digest(Path(__file__)),
            "decoder_code_sha256": digest(Path(__file__).with_name("probe_startup_response.py")),
            "target_db": reference.tolist(),
            "target_counts": counts,
            "quiet_rows": len(waves),
            "provider_rows": len(codes["rows"]),
            "reference_ids": {k: list(g) for k, g in groups.items()},
            "guard_bins": timing,
            "exact_start_windows": sum(map(len, groups.values())),
        },
    )
    print("validation complete", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("plan", "audit", "codes", "exclude", "model", "upstream", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    run(cli.parse_args())
