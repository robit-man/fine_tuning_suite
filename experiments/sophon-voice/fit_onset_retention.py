"""Continue the opening model with an explicit short-window speech preservation objective."""

from argparse import ArgumentParser
from pathlib import Path

import fit_opening_distribution as previous
import fit_opening_motion as motion
import numpy as np
import torch
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from compare_eleven_word_boundaries import read_rows
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

FRAME = 480


def soft_threshold(rows):
    """Weighted 90th percentile of the first 20 ms deficit relative to its local peak."""
    deficits, weights = [], []
    if len({(r["id"], r["index"]) for r in rows}) != len(rows):
        raise ValueError("Repeated speech record")
    for r in rows:
        w = r["speech_weight"]
        if w == 0:
            continue
        if not np.isfinite(w) or w < 0 or r["excluded"] or r["first_phone"] is None:
            raise ValueError("Invalid speech eligibility")
        bins = r["windows"][3:]
        if len(bins) != 3 or any(b is None for b in bins):
            raise ValueError("Incomplete reference window")
        level = np.array([b["rms_dbfs"] for b in bins])
        if not np.isfinite(level).all():
            raise ValueError("Invalid reference levels")
        deficits.append(level.max() - level[0])
        weights.append(w)
    if not weights:
        raise ValueError("Missing speech targets")
    order = np.argsort(deficits)
    cdf = np.cumsum(np.array(weights)[order])
    threshold = float(deficits[order[np.searchsorted(cdf, 0.9 * cdf[-1])]])
    if threshold <= 0:
        raise ValueError("Expected some quieter speech starts")
    return threshold, len(weights)


def first_frames(audio, anchors):
    """Three contiguous 20 ms windows from each original native word start."""
    if audio.ndim != 2 or anchors.shape != (len(audio),) or anchors.dtype != torch.long:
        raise ValueError("Expected a native word clock per recording")
    if (anchors < 0).any() or (anchors + 3 * FRAME > audio.shape[1]).any():
        raise ValueError("Incomplete native speech window")
    positions = anchors[:, None] + torch.arange(3 * FRAME, device=audio.device)
    return audio.gather(1, positions).reshape(len(audio), 3, FRAME)


def errors(pred, ref, threshold):
    """Weight weaker frames more, preserving each recording's own loudness and spectrum."""
    level = motion.db(ref)
    deficit = level.amax(1, keepdim=True) - level
    weights = 1 + 3 * (deficit / threshold).clamp(0, 1)
    energy = (motion.db(pred) - level).abs()
    window = torch.hann_window(FRAME, periodic=False, device=ref.device)
    band = torch.fft.rfft(ref * window).abs()
    residual = (torch.fft.rfft(pred * window).abs() - band).abs()
    spectrum = torch.linalg.vector_norm(residual, dim=-1) / torch.linalg.vector_norm(
        band, dim=-1
    ).clamp_min(0.01)
    distance = torch.linalg.vector_norm(pred - ref, dim=-1) / torch.linalg.vector_norm(
        ref, dim=-1
    ).clamp_min(0.001)
    return energy, spectrum, distance, weights


def retention(pred, ref, threshold, *, direct=False):
    energy, spectrum, distance, weights = errors(pred, ref, threshold)
    if direct:
        # Resolve quiet changes below a dB and limit the influence of extreme outliers.
        penalty = F.smooth_l1_loss(
            energy, torch.zeros_like(energy), beta=0.2, reduction="none"
        )
        return (weights * (penalty + spectrum)).sum() / weights.sum()
    penalty = F.smooth_l1_loss(energy / 2, torch.zeros_like(energy), reduction="none")
    return (weights * (penalty + spectrum + 0.5 * distance)).sum() / weights.sum()


def measurements(pred, ref, threshold):
    energy, spectrum, distance, weights = errors(pred, ref, threshold)
    weak = weights == 4
    if not weak.any():
        raise ValueError("No weak windows in validation")
    return {
        "frames": energy.numel(),
        "weak": int(weak.sum()),
        "mae_db": float(energy.mean()),
        "p90_db": float(energy.quantile(0.9)),
        "weak_mae_db": float(energy[weak].mean()),
        "spectrum": float(spectrum.mean()),
        "relative_error": float(distance.mean()),
    }


def checks(stats):
    a, b = stats["parent"]["speech"], stats["joint"]["speech"]
    if (a["frames"], a["weak"]) != (b["frames"], b["weak"]) or not 0 < b["weak"] <= b[
        "frames"
    ] == 96:
        raise ValueError("Different speech coverage")
    return {
        **motion.checks(stats["stock"], stats["joint"]),
        "weak_speech": b["weak_mae_db"] < a["weak_mae_db"],
        "preserve_spectrum": b["spectrum"] < a["spectrum"],
        "upper_tail": b["p90_db"] <= a["p90_db"],
    }


def prepare(args, plan):
    root = args.plan.parent
    old = read_pinned(root / "distribution-plan.json", plan["distribution_plan"])
    fit = read_pinned(root / "distribution-fit/fit.json", plan["distribution_fit"])
    weights = root / "distribution-fit/joint.safetensors"
    if (
        plan["kind"] != "opening_retention_v1"
        or plan["code"] != digest(Path(__file__))
        or any(
            old[k] != plan[k]
            for k in old
            if k not in {"scope", "kind", "code", "learning_rate", "steps"}
        )
        or fit["plan_sha256"] != plan["distribution_plan"]
        or fit["training_code_sha256"] != old["code"]
        or digest(weights) != fit["weights"]["joint"]
        or fit["checks"]["joint"]
        != motion.checks(
            fit["stats"]["validation"]["stock"], fit["stats"]["validation"]["joint"]
        )
        or not all(fit["checks"]["joint"].values())
        or plan["speech_weight"] <= 0
        or plan.get("frame_cost", 0) < 0
    ):
        raise ValueError("Changed parent fit or comparison")
    audit, groups, refs, _, target, floor, _ = previous.load_examples(args, old)
    labels = Path(plan["labels"])
    phones = read_rows(labels, "onsets.jsonl", plan["manifest"])
    takes = read_rows(labels, "takes.jsonl", plan["manifest"])
    pins = {r["id"]: r["sha256"] for r in takes if r["split"] == "train"}
    if (
        digest(labels / "takes.jsonl") != plan["takes"]
        or len(pins) != len(takes)
        or any(pins[r["id"]] != r["sha256"] for r in phones)
        or not np.allclose(
            target.tolist(), fit["reference_moments"], rtol=0, atol=1e-12
        )
    ):
        raise ValueError("Changed synthetic corpus")
    threshold, count = soft_threshold(phones)
    if len(phones) != 130 or count != 96:
        raise ValueError("Changed phone coverage")
    register = read_pinned(
        Path(plan["train"]["path"]).parent / "registered-word-targets.json",
        plan["cadence"],
    )
    starts = {}
    for item in register["qualified"]:
        word = item["anchors"][0]
        if word["word_index"] != 0:
            continue
        key = item["native_reference"]
        sample = round(word["native"]["start_s"] * 24000)
        if (
            starts.setdefault(key, sample) != sample
            or sample < 1440
            or motion.speech_guard(sample / 24000) != refs[key]["guard"]
        ):
            raise ValueError("Ambiguous native alignment")
    if starts.keys() != refs.keys() or fit["reference_ids"] != {
        k: list(g) for k, g in groups.items()
    }:
        raise ValueError("Changed speech clocks or split")
    print(
        f"{count} eligible starts, soft threshold {threshold:.4f} dB, {len(starts)} native clocks",
        flush=True,
    )
    return (
        audit,
        groups,
        refs,
        load_file(weights),
        target.new_tensor(fit["reference_moments"]),
        floor,
        starts,
        threshold,
    )


def join_audio(first, second):
    """The second call includes the part already emitted by the first call."""
    if (
        first.ndim != 2
        or first.shape[1] != 8 * FRAME
        or second.shape != (len(first), 24 * FRAME)
    ):
        raise ValueError("Expected the first two native emissions")
    return torch.cat((first, second[:, first.shape[1] :]), dim=1)


def decode(hift, mel, source):
    first = motion.decode(hift, mel[:, :, :16], source[0])
    second = motion.decode(hift, mel, source[1])
    return 0.5 * join_audio(first, second)


@torch.no_grad()
def capture(engine, core, groups, plan):
    folder = Path(plan["train"]["path"])
    native = {
        r["id"]: r
        for r in read_pinned(folder / "summary.json", plan["train"]["summary"])["rows"]
    }
    results = {}
    count = 0
    for fold, group in groups.items():
        inputs = []
        for key, prefix in group.items():
            row = native[key]
            latent = folder / (key + ".safetensors")
            if (
                digest(latent) != row["latent_sha256"]
                or row["native_decoder_batches"][:2] != [1, 1]
                or row["native_adapter_plans"][:2] != [[0, 3, 0, 2], [0, 5, 2, 4]]
            ):
                raise ValueError("Changed first two adapter or decoder calls")
            frames = load_file(latent)["frames"].float()
            if not torch.equal(frames[:3], prefix) or len(frames) < 5:
                raise ValueError("Different opening features")
            render = engine.Render(core, row["language"])
            audio, signals = [], []

            def remember(_module, _args, output, signals=signals):
                signals.append(output[0].transpose(1, 2).contiguous())

            with core.hift.m_source.register_forward_hook(remember):
                for assignment in row["native_adapter_plans"][:2]:
                    mu = engine.ad_batch(core, [frames[None, : assignment[1]].cuda()])[
                        0
                    ]
                    render.ad_apply(mu, assignment)
                    block, final = render.take(True, len(frames))
                    if final or block.shape[-1] != 16:
                        raise ValueError("Expected two regular blocks")
                    mel = engine.e2b_all(core.eb, [(render.v2, block)])[0]
                    offset, done = render.after_mel(mel, False)
                    if offset or done:
                        raise ValueError("Changed window offset")
                    wave = engine.EN._hift_batch(core.hift, [(render, offset, done)])[0]
                    audio.append(wave.float())
            if len(signals) != 2 or render.mel_cum.shape[-1] != 32:
                raise ValueError("Expected two excitation records")
            reconstructed = decode(core.hift, render.mel_cum, signals)
            if not torch.equal(reconstructed, 0.5 * join_audio(*audio)):
                raise ValueError("Differentiable decoder changed the native samples")
            original = pcm16(folder / (key + ".wav"), row["waveform_sha256"])
            emitted = np.concatenate([render.after_wav(chunk, 0) for chunk in audio])
            if not np.array_equal(
                (np.clip(emitted, -1, 1) * 32767).astype("<i2"),
                original[: len(emitted)] * 32768,
            ):
                raise ValueError(f"Original speech changed for {key}")
            inputs.append((render.mel_cum.clone(), *signals))
            count += 1
            print(f"capture {count} {key} both exact", flush=True)
        results[fold] = tuple(
            torch.cat(batch, dim=0) for batch in zip(*inputs, strict=True)
        )
    return results


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    audit, groups, refs, base, target, floor, starts, threshold = prepare(args, plan)
    if args.verify_only:
        return
    motion.reserve_device(args.gpu, args.memory_mib)
    torch.manual_seed(plan["seed"])
    engine, core = motion.engine_for(args, audit)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    inputs = capture(engine, core, groups, plan)
    hift = core.hift

    @torch.no_grad()
    def cohort(name):
        x, *source = inputs[name]
        rows = [refs[k] for k in groups[name]]
        teacher = decode(hift, x, source)
        levels, mask = motion.transition(
            teacher[:, : 8 * FRAME], teacher.new_tensor(floor[:, 0]), rows
        )
        anchors = torch.tensor([starts[k] for k in groups[name]], device=x.device)
        return x, rows, source, teacher, levels, mask, anchors

    x, _, source, teacher, levels, mask, anchors = cohort("train")
    truth = first_frames(teacher, anchors)
    moments = target.tolist()
    target = target.to(x)
    torch.manual_seed(plan.get("batch_seed", plan["seed"]))
    models = {k: motion.OpeningRise().cuda() for k in ("level", "joint", "parent")}
    for model in models.values():
        model.load_state_dict(base)
    models["parent"].requires_grad_(False)
    if plan.get("bias_only"):
        models["joint"].requires_grad_(False)
        models["joint"].project[-1].bias.requires_grad_(True)
    trainable = {
        key: sum(p.numel() for p in m.parameters() if p.requires_grad)
        for key, m in models.items()
    }
    print(f"Trainable parameters {trainable}", flush=True)
    opt = torch.optim.Adam(
        [p for m in models.values() for p in m.parameters() if p.requires_grad],
        lr=plan["learning_rate"],
    )
    for step in range(1, plan["steps"] + 1):
        idx = torch.randperm(len(x), device=x.device)[: plan["batch"]]
        opt.zero_grad(set_to_none=True)
        losses = []
        for name in ("level", "joint"):
            model = models[name]
            changed = model(x[idx])
            audio = decode(hift, changed, [s[idx] for s in source])
            loss = motion.objective(
                audio[:, : 8 * FRAME],
                teacher[idx, : 8 * FRAME],
                levels[idx],
                mask[idx],
                motion_loss=True,
            )
            loss = loss + 0.002 * (changed[:, :, :3] - x[idx, :, :3]).square().mean()
            loss = loss + plan["population_weight"] * previous.population_loss(
                audio, target
            )
            if name == "joint":
                speech = retention(
                    first_frames(audio, anchors[idx]),
                    truth[idx],
                    threshold,
                    direct=plan.get("direct", False),
                )
                loss = loss + plan["speech_weight"] * speech
                # Localize the learned change in mel space without a waveform splice.
                if cost := plan.get("frame_cost", 0):
                    loss = (
                        loss + cost * (changed[:, :, 2] - x[idx, :, 2]).square().mean()
                    )
            if not loss.isfinite():
                raise ValueError("Nonfinite optimization")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5, error_if_nonfinite=True
            )
            losses.append(float(loss.detach()))
        opt.step()
        print(
            f"{step}/{plan['steps']} control={losses[0]:.6f} joint={losses[1]:.6f} speech={float(speech.detach()):.6f}",
            flush=True,
        )

    weights = {}
    for name in ("level", "joint"):
        if (
            name == "joint"
            and plan.get("bias_only")
            and any(
                not torch.equal(param.detach().cpu(), base[k])
                for k, param in models[name].named_parameters()
                if not param.requires_grad
            )
        ):
            raise ValueError("Unexpected change to frozen features")
        path = args.out / (name + ".safetensors")
        save_file(models[name].eval().cpu().state_dict(), path)
        weights[name] = digest(path)
        models[name].cuda()
    training_stats = {}
    with torch.no_grad():
        for key, model in models.items():
            wave = decode(hift, model(x), source)
            training_stats[key] = measurements(
                first_frames(wave, anchors), truth, threshold
            )
    print("validation started", flush=True)
    with torch.no_grad():
        v, rows, s, ref, _, m, clock = cohort("validation")
        stats = {}
        for name, model in {"stock": None, **models}.items():
            wave = ref
            if model is not None:
                corrected = model(v)
                if not torch.equal(v, model(v, 0)) or not torch.equal(
                    v[:, :, 3:], corrected[:, :, 3:]
                ):
                    raise ValueError("Nonlocal correction")
                wave = decode(hift, corrected, s)
            stats[name] = motion.profile(
                wave[:, : 8 * FRAME], ref[:, : 8 * FRAME], m, rows
            )
            stats[name]["last_frame_rms"] = (
                float((corrected[:, :, 2] - v[:, :, 2]).square().mean().sqrt())
                if model is not None
                else 0.0
            )
            stats[name]["speech"] = measurements(
                first_frames(wave, clock), first_frames(ref, clock), threshold
            )
    write_json(
        args.out / "fit.json",
        {
            "plan_sha256": args.plan_sha256,
            "training_code_sha256": digest(Path(__file__)),
            "weights": weights,
            "trainable": trainable,
            "stats": {"validation": stats, "training": training_stats},
            "checks": {
                "level": motion.checks(stats["stock"], stats["level"]),
                "joint": checks(stats),
            },
            "reference_moments": moments,
            "soft_threshold_db": threshold,
            "reference_ids": {k: list(g) for k, g in groups.items()},
            "exact_start_windows": sum(map(len, groups.values())),
            "exact_decoder_calls": 2 * sum(map(len, groups.values())),
            "scope": "First-window comparison. Full replay and word scores still required.",
        },
    )
    print("validation complete", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("plan", "audit", "codes", "exclude", "model", "upstream", "out"):
        cli.add_argument(
            "--" + name,
            type=Path,
            required=name in ("plan", "audit", "codes", "exclude"),
        )
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--verify-only", action="store_true")
    cli.add_argument("--gpu")
    cli.add_argument("--memory-mib", type=int)
    args = cli.parse_args()
    if not args.verify_only and not all(
        [args.gpu, args.memory_mib, args.model, args.upstream, args.out]
    ):
        cli.error("Supply scoped GPU, memory budget, native path, model and output")
    run(args)
