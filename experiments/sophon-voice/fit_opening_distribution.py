"""Match shared energy and waveform diversity in real quiet openings without injecting audio."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import fit_opening_motion as motion
import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, write_json
from safetensors.torch import load_file, save_file
from torch.nn import functional as F


def family_weights(rows):
    keys = [(r["speaker"], r["family"]) for r in rows]
    families = Counter(keys)
    speakers = Counter(k[0] for k in families)
    if len(speakers) < 2:
        raise ValueError("Need at least two training speakers")
    return torch.tensor(
        [1 / (len(speakers) * speakers[k[0]] * families[k]) for k in keys],
        dtype=torch.float64,
    )


def moments(wave, weights):
    """Estimate two off-diagonal moments of unit-length, centered opening signals."""
    if (
        wave.ndim != 2
        or wave.shape[1] < 960
        or len(wave) < 2
        or weights.shape != (len(wave),)
    ):
        raise ValueError("Invalid opening population")
    window = wave[:, :960]
    centered = window - window.mean(1, keepdim=True)
    x = F.normalize(centered, dim=1, eps=1e-6)
    gram = x @ x.T
    pairs = weights[:, None] * weights[None, :]
    pairs = pairs - torch.diag(pairs.diag())
    pairs = pairs / pairs.sum()
    return torch.stack(((pairs * gram).sum(), (pairs * gram.square()).sum()))


def targets(waves, codes):
    rows = [r for r in codes["rows"] if r["eligible"]]
    if len(rows) != len(waves) or set(waves) != {r["id"] for r in rows}:
        raise ValueError("Changed reference group")
    x = torch.tensor(
        np.stack([waves[r["id"]][:960] for r in rows]), dtype=torch.float64
    )
    if (x.std(1) < 1e-5).any() or not torch.isfinite(x).all():
        raise ValueError("Unmeasurable reference")
    weights = family_weights(rows)
    return moments(x, weights)


def population_loss(signal, target):
    # Use only the two population moments. No reference waveform supplies phase or samples.
    measure = moments(signal, signal.new_full((len(signal),), 1 / len(signal)))
    return (measure - target).square().sum()


def load_examples(args, plan):
    folder = args.plan.parent
    audit = read_pinned(args.audit, plan["audit"])
    codes = read_pinned(args.codes, plan["targets"])
    old = read_pinned(folder / "parent-plan.json", plan["motion_plan"])
    parent = read_pinned(folder / "parent-fit/fit.json", plan["motion_fit"])
    groups = motion.admitted(
        plan, codes, read_pinned(args.exclude, plan["exclude"]), audit
    )
    refs = read_pinned(folder / "motion.json", plan["motion"])
    path = folder / "parent-fit/joint.safetensors"
    if (
        plan["kind"] != "opening_distribution_v1"
        or plan["code"] != digest(Path(__file__))
        or plan["motion_source"] != digest(Path(motion.__file__))
        or refs != motion.labels(plan)
        or parent["reference_ids"] != {k: list(g) for k, g in groups.items()}
        or parent["weights"]["joint"] != digest(path)
        or parent["plan_sha256"] != plan["motion_plan"]
        or any(
            old[k] != plan[k]
            for k in (
                "gates",
                "targets",
                "audit",
                "motion",
                "split",
                "train",
                "panel",
                "cadence",
                "signal_ratio",
                "minimum_level_drop_db",
                "guard_lead_ms",
                "prefix_frames",
            )
        )
        or plan["primary"] != "joint"
        or {k: len(g) for k, g in groups.items()} != {"train": 40, "validation": 32}
    ):
        raise ValueError("Changed first-word registration or training source")
    waves = motion.quiet_waveforms(Path(plan["corpus"]), plan["takes"], codes)
    distribution = targets(waves, codes)
    floor, counts = motion.targets(waves, codes)
    return audit, groups, refs, load_file(path), distribution, floor, counts


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    audit, groups, refs, base, distribution, floor, counts = load_examples(args, plan)
    print("weighted opening moments", distribution.tolist(), flush=True)
    if args.verify_only:
        return
    motion.reserve_device(args.gpu, args.memory_mib)
    torch.manual_seed(plan["seed"])
    engine, core = motion.engine_for(args, audit)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    inputs = motion.capture(engine, core, groups, plan)
    hift = core.hift

    def cohort(name):
        x = inputs[name]
        rows = [refs[k] for k in groups[name]]
        source = motion.excitation_for(engine, hift, x)
        with torch.no_grad():
            teacher = 0.5 * motion.decode(hift, x, source)
        levels, mask = motion.transition(teacher, teacher.new_tensor(floor[:, 0]), rows)
        return x, rows, source, teacher, levels, mask

    x, _, source, teacher, levels, mask = cohort("train")
    torch.manual_seed(plan["seed"])
    models = {name: motion.OpeningRise().cuda() for name in ("level", "joint")}
    for model in models.values():
        model.load_state_dict(base)
    opt = torch.optim.Adam(
        [p for m in models.values() for p in m.parameters()], lr=plan["learning_rate"]
    )
    target = distribution.to(x)
    for step in range(1, plan["steps"] + 1):
        idx = torch.randperm(len(x), device=x.device)[: plan["batch"]]
        opt.zero_grad(set_to_none=True)
        losses = []
        for name, model in models.items():
            changed = model(x[idx])
            audio = 0.5 * motion.decode(hift, changed, source[idx])
            loss = motion.objective(
                audio, teacher[idx], levels[idx], mask[idx], motion_loss=True
            )
            loss = loss + 0.002 * (changed[:, :, :3] - x[idx, :, :3]).square().mean()
            if name == "joint":
                loss = loss + plan["population_weight"] * population_loss(audio, target)
            if not loss.isfinite():
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5, error_if_nonfinite=True
            )
            losses.append(float(loss.detach()))
        opt.step()
        print(
            f"{step}/{plan['steps']} control={losses[0]:.6f} joint={losses[1]:.6f}",
            flush=True,
        )

    weights = {}
    for name, model in models.items():
        path = args.out / (name + ".safetensors")
        save_file(model.eval().cpu().state_dict(), path)
        weights[name] = digest(path)
        model.cuda()
    print("validation started", flush=True)
    with torch.no_grad():
        v, rows, s, ref, _, m = cohort("validation")
        stats = {}
        for name, model in {"stock": None, **models}.items():
            if model is None:
                wave = ref
            else:
                corrected = model(v)
                if not torch.equal(v, model(v, 0)) or not torch.equal(
                    v[:, :, 3:], corrected[:, :, 3:]
                ):
                    raise ValueError("Nonlocal correction")
                wave = 0.5 * motion.decode(hift, corrected, s)
            stats[name] = motion.profile(wave, ref, m, rows)
            stats[name]["moments"] = moments(
                wave, wave.new_full((len(v),), 1 / len(v))
            ).tolist()
    write_json(
        args.out / "fit.json",
        {
            "plan_sha256": args.plan_sha256,
            "training_code_sha256": digest(Path(__file__)),
            "weights": weights,
            "stats": {"validation": stats},
            "checks": {k: motion.checks(stats["stock"], stats[k]) for k in models},
            "reference_moments": distribution.tolist(),
            "reference_ids": {k: list(g) for k, g in groups.items()},
            "exact_start_windows": sum(map(len, groups.values())),
            "target_counts": counts,
            "quiet_rows": 16,
            "provider_rows": 23,
            "scope": "First-window validation with original pitch and excitation. No full-speech or release claim.",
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
