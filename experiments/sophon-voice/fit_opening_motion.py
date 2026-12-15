"""Study first-word motion using same-script human rises and the frozen provider opening targets."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from audit_opening_frames import similarities
from fit_opening_acoustics import capture, db, engine_for
from fit_opening_codes import admitted, reserve_device
from fit_opening_rise import BIN, OpeningRise, quiet_waveforms, speech_guard, targets
from probe_startup_response import decode, excitation_for
from safetensors.torch import load_file, save_file
from torch.nn import functional as F


def motion(wave, start_s):
    # Positive movement of the measured log envelope from 40 ms before to 20 ms after CTC.
    center = round(start_s * 24000)
    x = wave[center - 9 * BIN : center + 5 * BIN]
    if center < 9 * BIN or len(x) != 14 * BIN or not np.isfinite(x).all():
        raise ValueError("Missing first-word context")
    power = (x.reshape(14, BIN) ** 2).mean(1)
    smooth = np.convolve(power, [0.25, 0.5, 0.25], mode="valid")
    levels = 10 * np.log10(np.maximum(1e-12, smooth))
    # A small uniform prior prevents any frame getting all the movement.
    weights = np.maximum(0, np.diff(levels)) + 2
    return np.cumsum(weights) / weights.sum()


def labels(plan):
    parent = Path(plan["train"]["path"]).parent
    register = read_pinned(parent / "registered-word-targets.json", plan["cadence"])
    human = read_pinned(parent / "human-clock/recognition/summary.json", register["input_sha256"]["human"])
    sources = {r["parent"]: r for r in human["rows"]}
    result = {}
    for item in register["qualified"]:
        word = item["anchors"][0]
        if word["word_index"] != 0:
            continue
        row = sources[item["neutral"]]
        anchor = word["human_neutral"]
        key = item["native_reference"]
        if (
            word["native"]["word"] != anchor["word"]
            or anchor["word"] != word["word"]
            or row["speaker"] != item["speaker_id"]
            or row["label"] != "default"
            or item["split"] != "train"
        ):
            raise ValueError("Unmatched speech anchor")
        if key in result:
            if row["hash"] != result[key]["sha256"] or anchor["start_s"] != result[key]["start_s"]:
                raise ValueError("Ambiguous training pair")
            continue
        signal = pcm16(parent / "human-clock" / row["file"], row["hash"])
        result[key] = {
            "word": word["word"],
            "speaker": item["speaker_id"],
            "sha256": row["hash"],
            "start_s": anchor["start_s"],
            "guard": speech_guard(word["native"]["start_s"]),
            "motion": motion(signal, anchor["start_s"]).tolist(),
        }
        print(f"matched {len(result)}/72 {key} verified", flush=True)
    if Counter(r["speaker"] for r in result.values()) != {
        plan["split"]["train"]: 40,
        plan["split"]["validation"]: 32,
    }:
        raise ValueError("Changed reference split")
    return result


def transition(teacher, floor, records):
    """Map each human's relative rise to native levels. Only the training loss sees this curve."""
    bins = db(teacher.detach().unfold(1, BIN, BIN))
    desired = bins.clone()
    mask = torch.zeros_like(bins, dtype=torch.bool)
    for i, r in enumerate(records):
        end = r["guard"]
        curve = np.array([0.0, *r["motion"]])
        if (
            not 8 <= end <= 16
            or curve.shape != (12,)
            or not np.all(np.diff(curve) > 0)
            or not np.isclose(curve[-1], 1)
        ):
            raise ValueError("Invalid onset progression")
        mask[i, :end] = True
        desired[i, :8] = floor[:8]
        if end > 8:
            t = np.arange(1, end - 7) / (end - 7)
            w = bins.new_tensor(np.interp(t, np.linspace(0, 1, len(curve)), curve))
            desired[i, 8:end] = floor[7] + w * (bins[i, end] - floor[7])
    return desired, mask


def objective(audio, teacher, levels, mask, *, motion_loss):
    pred = audio.unfold(1, BIN, BIN)
    ref = teacher.unfold(1, BIN, BIN)
    energy = db(pred)
    quiet = ((energy - levels) / 12).square()
    loss = (quiet * mask).sum() / mask.sum()
    if motion_loss:
        # Match the change across the entire learned prefix including the first protected bin.
        error = ((energy.diff(dim=1) - levels.diff(dim=1)) / 6).square()
        loss = loss + (error * mask[:, :-1]).sum() / mask.sum()
    window = torch.hann_window(BIN, periodic=False, device=audio.device)

    def detail(x):
        return (torch.fft.rfft(x * window).abs() * 50).log1p()

    protected = (~mask) * (1 + 4 * (torch.arange(pred.shape[1], device=audio.device) < 28))
    spectral = F.smooth_l1_loss(detail(pred), detail(ref), reduction="none").mean(-1)
    preserve = F.smooth_l1_loss(energy / 3, db(ref) / 3, reduction="none")
    return loss + (protected * (2 * spectral + 2 * preserve)).sum() / protected.sum()


def profile(audio, teacher, mask, records):
    bins = db(audio.unfold(1, BIN, BIN))
    error = (bins - db(teacher.unfold(1, BIN, BIN))).abs()
    jumps = bins.diff(dim=1)[:, 6:22]
    values, indices = jumps.max(dim=1)
    histogram = Counter((indices.cpu().numpy().astype(int) * 5 + 35).tolist())
    pcm = (np.clip(audio[:, :960].cpu().numpy(), -1, 1) * 32767).astype("<i2") / 32768.0
    signal = similarities([{"first": r["word"]} for r in records], pcm, pcm=True)
    return {
        "median_dbfs": float(db(audio[:, :960]).quantile(0.5)),
        "second_median_dbfs": float(db(audio[:, 960:1920]).quantile(0.5)),
        "protected_mae_db": float(error[~mask].mean()),
        "signal": signal,
        "rise_times_ms": dict(histogram),
        "dominant": max(histogram.values()),
        "median_rise_db": float(values.quantile(0.5)),
    }


def checks(a, b):
    return {
        "lower_level": a["median_dbfs"] - b["median_dbfs"] >= 6,
        "lower_shared": b["signal"]["pairs"] == a["signal"]["pairs"] > 0
        and b["signal"]["median"] <= a["signal"]["median"] * 0.5,
        "spread": b["dominant"] < 16,
        "rise": b["median_rise_db"] <= a["median_rise_db"] + 3,
        "preserve": b["protected_mae_db"] <= 2,
    }


def spectral_db(wave):
    """Power in 48 bands of 250 Hz each, excluding DC on the first 40 ms."""
    if wave.ndim != 2 or wave.shape[1] < 960:
        raise ValueError("Expected 40 ms of batched waveforms")
    x = wave[:, :960]
    window = torch.hann_window(960, periodic=False, device=x.device, dtype=x.dtype)
    spectrum = torch.fft.rfft((x - x.mean(1, keepdim=True)) * window)
    power = spectrum[:, 1:].abs().square()
    power = torch.cat((2 * power[:, :-1], power[:, -1:]), dim=1)
    power = power.reshape(len(x), 48, 10).sum(-1) / (960 * window.square().sum())
    return 10 * power.clamp_min(1e-12).log10()


def reference_spectrum(waves, codes):
    rows = [r for r in codes["rows"] if r["eligible"]]
    families = Counter((r["speaker"], r["family"]) for r in rows)
    speakers = Counter(k[0] for k in families)
    if len(speakers) < 2 or len(rows) != len(waves):
        raise ValueError("Incomplete quiet target groups")
    weights = torch.tensor(
        [1 / (len(speakers) * speakers[r["speaker"]] * families[r["speaker"], r["family"]]) for r in rows],
        dtype=torch.float64,
    )
    x = torch.tensor(np.stack([waves[r["id"]][:960] for r in rows]), dtype=torch.float64)
    return weights @ db(x.reshape(len(rows), 8, BIN)), weights @ spectral_db(x)


def run(args):
    reserve_device(args.gpu, args.memory_mib)
    plan = read_pinned(args.plan, args.plan_sha256)
    audit = read_pinned(args.audit, plan["audit"])
    codes = read_pinned(args.codes, plan["targets"])
    groups = admitted(plan, codes, read_pinned(args.exclude, plan["exclude"]), audit)
    refs = read_pinned(args.plan.with_name("motion.json"), plan["motion"])
    waves = quiet_waveforms(Path(plan["corpus"]), plan["takes"], codes)
    reference, counts = targets(waves, codes)
    timbre = plan["kind"] == "opening_timbre_v1"
    if (
        (not timbre and plan["kind"] != "opening_motion_v1")
        or refs != labels(plan)
        or plan["code"] != digest(Path(__file__))
        or set(refs) != set().union(*groups.values())
    ):
        raise ValueError("Unregistered first word data")
    target_info = {}
    if timbre:
        folder = args.plan.parent / "parent-fit"
        parent = read_pinned(folder / "fit.json", plan["motion_fit"])
        path = folder / "joint.safetensors"
        if (
            parent["plan_sha256"] != plan["motion_plan"]
            or parent["reference_ids"] != {k: list(g) for k, g in groups.items()}
            or digest(path) != parent["weights"]["joint"]
        ):
            raise ValueError("Changed motion parent")
        base = load_file(path)
        floor, spectrum = reference_spectrum(waves, codes)
        reference[:8, 0] = floor.numpy()
        target_info = {"level_dbfs": floor.tolist(), "spectrum_db": spectrum.tolist()}
    torch.manual_seed(plan["seed"])
    engine, core = engine_for(args, audit)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    inputs = capture(engine, core, groups, plan)
    hift = core.hift

    def cohort(name):
        x = inputs[name]
        rows = [refs[k] for k in groups[name]]
        source = excitation_for(engine, hift, x)
        with torch.no_grad():
            teacher = 0.5 * decode(hift, x, source)
        levels, mask = transition(teacher, teacher.new_tensor(reference[:, 0]), rows)
        return x, rows, source, teacher, levels, mask

    x, _, source, teacher, levels, mask = cohort("train")
    torch.manual_seed(plan["seed"])
    models = {name: OpeningRise().cuda() for name in ("level", "joint")}
    if timbre:
        models["level"].load_state_dict(base)
    models["joint"].load_state_dict(models["level"].state_dict())
    opt = torch.optim.Adam([p for m in models.values() for p in m.parameters()], lr=plan["learning_rate"])
    for step in range(1, plan["steps"] + 1):
        idx = torch.randperm(len(x), device=x.device)[: plan["batch"]]
        opt.zero_grad(set_to_none=True)
        losses = []
        for name, model in models.items():
            changed = model(x[idx])
            audio = 0.5 * decode(hift, changed, source[idx])
            loss = objective(audio, teacher[idx], levels[idx], mask[idx], motion_loss=timbre or name == "joint")
            if timbre and name == "joint":
                loss = loss + ((spectral_db(audio) - spectrum.to(audio)) / 12).square().mean()
            loss = loss + 0.002 * (changed[:, :, :3] - x[idx, :, :3]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            losses.append(float(loss.detach()))
        opt.step()
        print(f"{step}/{plan['steps']} level={losses[0]:.6f} joint={losses[1]:.6f}", flush=True)
    weights = {}
    for name, model in models.items():
        path = args.out / (name + ".safetensors")
        save_file(model.eval().cpu().state_dict(), path)
        weights[name] = digest(path)
        model.cuda()
    print("validation started", flush=True)
    with torch.no_grad():
        v, rows, s, ref, _, m = cohort("validation")
        stats = {"stock": profile(ref, ref, m, rows)}
        for name, model in models.items():
            if not torch.equal(v, model(v, 0)) or not torch.equal(v[:, :, 3:], model(v)[:, :, 3:]):
                raise ValueError("Nonlocal correction")
            stats[name] = profile(0.5 * decode(hift, model(v), s), ref, m, rows)
    write_json(
        args.out / "fit.json",
        {
            "plan_sha256": args.plan_sha256,
            "weights": weights,
            "stats": {"validation": stats},
            "checks": {k: checks(stats["stock"], stats[k]) for k in models},
            "training_code_sha256": plan["code"],
            "spectral_targets": target_info,
            "reference_ids": {k: list(g) for k, g in groups.items()},
            "exact_start_windows": sum(map(len, groups.values())),
            "target_counts": counts,
            "quiet_rows": len(waves),
            "provider_rows": len(codes["rows"]),
            "scope": "Training validation only. Batched decoder with stock excitation, no transcript claims.",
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
