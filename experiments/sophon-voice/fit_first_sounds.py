"""Fit against full initial consonant trajectories without using transcripts at inference."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import fit_onset_retention as prior
import fit_opening_motion as motion
import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, write_json
from compare_eleven_word_boundaries import read_rows
from fit_opening_codes import tokenized
from label_transition_context import index_by
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

HOP = prior.FRAME


def speech_grid(rows):
    """The complete 20 ms bins from the first consonant peak through the first vowel."""
    spans = []
    for r in rows:
        path = r["path"]
        if (
            not r["transition_weight"]
            or r["excluded"]
            or r.get("unusable")
            or len(path) < 2
            or path[-1]["category"] != "vowel"
            or any(p["category"] == "vowel" for p in path[:-1])
            or any(not 0.5 <= p["posterior"] <= 1 for p in path)
        ):
            raise ValueError("Unsupported consonant path")
        start = path[0]["sample_24k"] - HOP // 2
        end = path[-1]["sample_24k"] + HOP // 2
        centers = [p["sample_24k"] for p in path]
        if (
            start < 960
            or end > 24 * HOP
            or any(b <= a or (b - a) % HOP for a, b in zip(centers, centers[1:]))
            or start != r["curve"]["start_sample_24k"]
            or end - start != len(r["curve"]["rms_dbfs"]) * 120
        ):
            raise ValueError("Different speech grid or incomplete transition")
        spans.append((start, (end - start) // HOP))
    if not spans:
        raise ValueError("No complete paths")
    starts, lengths = torch.tensor(spans, dtype=torch.long).T
    steps = torch.arange(int(lengths.max()))
    mask = steps[None, :] < lengths[:, None]
    # Padded indices point at the first valid frame, with no weight or gradient.
    bins = starts[:, None] + (steps * mask) * HOP
    return bins, mask


def gather(audio, bins):
    offsets = bins[:, :, None] + torch.arange(HOP, device=audio.device)
    return audio.gather(1, offsets.flatten(1)).reshape(*bins.shape, HOP)


def trajectory(pred, ref, bins, mask, scale):
    a, b = gather(pred, bins), gather(ref, bins)
    energy, spectrum, _, weights = prior.errors(a, b, scale)
    last = mask.sum(1, keepdim=True) - 1
    delta = motion.db(a) - motion.db(b)
    contrast = (delta.gather(1, last).squeeze(1) - delta[:, 0]).abs()
    return energy, spectrum, weights * mask, contrast


def robust(error):
    return F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.2, reduction="none")


def path_loss(pred, ref, bins, mask, scale):
    energy, spectrum, weight, contrast = trajectory(pred, ref, bins, mask, scale)
    # Equal weight per transition independent of cluster duration.
    per_clip = ((robust(energy) + spectrum) * weight).sum(1) / weight.sum(1)
    return (per_clip + 0.5 * robust(contrast)).mean()


def speech_bands(audio, bins):
    """Smooth power floor at -50 dBFS, on the same 20 ms grid as the paired audit."""
    if audio.ndim != 2 or bins.ndim != 2 or len(audio) != len(bins):
        raise ValueError("Mismatched speech and phone clocks")
    starts = bins[:, :1] + torch.arange(-1, 2, device=audio.device) * HOP
    frames = gather(audio, starts)
    window = torch.hann_window(
        HOP, periodic=False, device=audio.device, dtype=audio.dtype
    )
    power = torch.fft.rfft(frames * window).abs().square()
    power = 2 * power / (HOP * window.square().sum())
    bands = torch.stack(
        [power[:, :, 4:80].sum(-1), power[:, :, 80:200].sum(-1)], dim=-1
    )
    return 10 * torch.log10(1e-5 + bands)


def stats(pred, ref, bins, mask, scale, *, bands=False):
    energy, spectrum, _, contrast = trajectory(pred, ref, bins, mask, scale)
    result = {
        "paths": len(pred),
        "windows": int(mask.sum()),
        "first_mae_db": float(energy[:, 0].mean()),
        "level_mae_db": float(energy[mask].mean()),
        "contrast_mae_db": float(contrast.mean()),
        "spectrum": float(spectrum[mask].mean()),
    }
    if bands:
        error = (speech_bands(pred, bins) - speech_bands(ref, bins)).abs()
        result.update(
            band_windows=error.shape[0] * error.shape[1],
            speech_band_mae_db=float(error[:, :, 0].mean()),
            high_band_mae_db=float(error[:, :, 1].mean()),
            before_mae_db=float(error[:, 0].mean()),
        )
    return result


def checks(validation, *, bands=False):
    a = validation["parent"]["transition"]
    b = validation["joint"]["transition"]
    if a["paths"] != 17 or any(a[k] != b[k] for k in ("paths", "windows")):
        raise ValueError("Changed validation transitions")
    result = {
        **prior.checks(validation),
        "first_consonant": b["first_mae_db"] < a["first_mae_db"],
        "through_vowel": b["contrast_mae_db"] < a["contrast_mae_db"],
        "transition_spectrum": b["spectrum"] <= a["spectrum"],
    }
    if bands:
        control = validation["level"]["transition"]
        if any(r["band_windows"] != 3 * a["paths"] for r in (a, b, control)):
            raise ValueError("Incomplete speech band coverage")
        for name in ("speech_band_mae_db", "high_band_mae_db"):
            result[name] = b[name] < control[name]
    return result


def corpus(args, plan, audit, groups):
    p = plan["paths"]
    root = Path(p["root"])
    reg = read_pinned(root / "registration.json", p["registration"])
    source = read_pinned(root / "capture/source.json", p["source"])
    captured = read_pinned(root / "capture/summary.json", p["summary"])
    labels = read_pinned(root / "clocks.json", p["clocks"])
    existing = read_pinned(Path(p["original_labels"]), p["original_sha256"])
    if (
        source["voice_sha256"] != audit["conditioning"]["sha256"]
        or source["upstream_commit"] != audit["source_revision"]
        or source["arm"] != "stock"
        or source["seed"] != plan["seed"]
        or source["registration_sha256"] != p["registration"]
        or reg["parent_sha256"] != plan["retention_plan"]
        or labels["summary_sha256"] != p["summary"]
        or labels["registration_sha256"] != p["registration"]
        or labels["source_sha256"] != p["source"]
        or existing["fit_sha256"] != p["original_fit"]
        or source["sample_rate_hz"] != 24000
    ):
        raise ValueError("Different training provenance")
    original = read_pinned(
        Path(plan["train"]["path"]) / "summary.json", plan["train"]["summary"]
    )
    native = index_by(original["rows"], "id")
    paths = index_by(existing["rows"], "id")
    selected = {group: [] for group in groups}
    for group, keys in groups.items():
        for k in keys:
            row = paths.pop(k)
            if row["split"] != group or row["sha256"] != native[k]["waveform_sha256"]:
                raise ValueError("Mismatched base recording")
            if row["transition_weight"]:
                selected[group].append(row)
    if paths or {k: len(v) for k, v in selected.items()} != {
        "train": 31,
        "validation": 17,
    }:
        raise ValueError("Changed reference cohort")
    banned = {tokenized(t) for _, _, t in read_pinned(args.exclude, plan["exclude"])}
    banned.update(tokenized(item["tagged_text"]) for item in native.values())
    extra = {}
    for r, w, label in zip(reg["rows"], captured["rows"], labels["rows"], strict=True):
        key = r["id"]
        tokens = tokenized(r["text"])
        if (
            tokens in banned
            or Path(key).name != key
            or w["tagged_text"] != r["text"]
            or w["id"] != key
            or r["split"] not in ("train", "holdout")
            or any(label[k] != v for k, v in r.items())
            or w["waveform_sha256"] != label["sha256"]
            or w["replay_sha256"] != label["sha256"]
            or not w["native_replay_exact"]
        ):
            raise ValueError("Overlapping text or unverified speech")
        banned.add(tokens)
        if r["split"] != "train" or label["unusable"]:
            continue
        path = root / "capture" / (key + ".safetensors")
        if digest(path) != w["latent_sha256"]:
            raise ValueError("Changed native training frames")
        extra[key] = load_file(path)["frames"][:3].float()
        selected["train"].append(
            {**label, "word_start": round(label["first"]["ctc"]["start_s"] * 24000)}
        )
    if len(extra) != p["extra"] or len(extra) < 1:
        raise ValueError("Unexpected native path count")
    provider = read_rows(Path(p["provider"]), "consonants.jsonl", p["manifest"])
    levels = [
        r["curve"]["vowel_minus_start_db"] for r in provider if r["transition_weight"]
    ]
    scale = float(np.median(levels))
    if not 0 < scale < 60 or not np.isfinite(levels).all() or len(levels) != 69:
        raise ValueError("Changed provider level distribution")
    for group, items in selected.items():
        speech_grid(items)
        print(
            group,
            len(items),
            Counter(r["path"][0]["symbol"] for r in items),
            flush=True,
        )
    return extra, selected, scale


def prepare(args, plan):
    base = read_pinned(
        args.plan.with_name("retention-plan.json"), plan["retention_plan"]
    )
    if (
        plan["kind"] != "opening_path_v1"
        or plan["code"] != digest(Path(__file__))
        or any(
            plan[k] != v
            for k, v in base.items()
            if k
            not in {
                "kind",
                "scope",
                "code",
                "learning_rate",
                "steps",
                "batch_seed",
                "speech_weight",
            }
        )
        or plan["path_weight"] <= 0
        or plan["speech_weight"] <= 0
        or ("band_weight" in plan and not 0 < plan["band_weight"] < float("inf"))
        or plan["steps"] < 1
        or plan["learning_rate"] <= 0
    ):
        raise ValueError("Changed first-word procedure")
    old = prior.prepare(args, base)
    return old, corpus(args, plan, old[0], old[1])


def sampling_weights(items):
    phones = [r["path"][0]["symbol"] for r in items]
    counts = Counter(phones)
    return torch.tensor([1 / counts[p] for p in phones])


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    old, (extra, paths, scale) = prepare(args, plan)
    if args.verify_only:
        return
    audit, groups, refs, base, target, floor, starts, threshold = old
    motion.reserve_device(args.gpu, args.memory_mib)
    torch.manual_seed(plan["seed"])
    engine, core = motion.engine_for(args, audit)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    inputs = prior.capture(engine, core, groups, plan)
    new = plan["paths"]
    more = {
        **plan,
        "train": {
            "path": str(Path(new["root"]) / "capture"),
            "summary": new["summary"],
        },
    }
    additions = prior.capture(engine, core, {"extra": extra}, more)["extra"]
    hift = core.hift
    hift.requires_grad_(False)

    @torch.no_grad()
    def cohort(group):
        keys = groups[group]
        mel, *signals = inputs[group]
        ref = prior.decode(hift, mel, signals)
        rows = [refs[k] for k in keys]
        levels, mask = motion.transition(
            ref[:, : 8 * HOP], ref.new_tensor(floor[:, 0]), rows
        )
        clock = torch.tensor([starts[k] for k in keys], device=mel.device)
        return mel, signals, ref, rows, levels, mask, clock

    x, source, teacher, _, levels, guard, clock = cohort("train")
    device = x.device
    target = target.to(device)
    truth = prior.first_frames(teacher, clock)
    items = paths["train"]
    subset = torch.tensor(
        [
            list(groups["train"]).index(r["id"])
            for r in items
            if r["id"] in groups["train"]
        ],
        device=device,
    )
    enlarged = [
        torch.cat((a[subset], b))
        for a, b in zip(inputs["train"], additions, strict=True)
    ]
    expanded, *signals = enlarged
    anchors = torch.tensor([r["word_start"] for r in items], device=device)
    with torch.no_grad():
        reference = torch.cat(
            [
                prior.decode(
                    hift, expanded[j : j + 16], [s[j : j + 16] for s in signals]
                )
                for j in range(0, len(items), 16)
            ]
        )
        local = prior.first_frames(reference, anchors)
    bins, mask = [t.to(device) for t in speech_grid(items)]
    band_weight = plan.get("band_weight", 0)
    if band_weight:
        reference_bands = speech_bands(reference, bins)
    weights = sampling_weights(items).to(device)
    print(
        f"Training cohort {len(items)} complete transitions with {len(extra)} new scripts",
        flush=True,
    )
    torch.manual_seed(plan["batch_seed"])
    models = {k: motion.OpeningRise().cuda() for k in ("level", "joint", "parent")}
    for m in models.values():
        m.load_state_dict(base)
    models["parent"].requires_grad_(False)
    opt = torch.optim.Adam(
        [p for m in models.values() for p in m.parameters() if p.requires_grad],
        lr=plan["learning_rate"],
    )
    batch = plan["batch"]
    average = plan.get("average_last", 0)
    if not 0 <= average <= plan["steps"]:
        raise ValueError("Invalid averaging window")
    means = {
        arm: torch.optim.swa_utils.AveragedModel(models[arm])
        for arm in ("level", "joint")
        if average
    }
    for step in range(1, plan["steps"] + 1):
        idx = torch.randperm(len(x), device=device)[:batch]
        aux = torch.multinomial(weights, batch, replacement=True)
        opt.zero_grad(set_to_none=True)
        losses = []
        for arm in ("level", "joint"):
            model = models[arm]
            mel = model(x[idx])
            wave = prior.decode(hift, mel, [s[idx] for s in source])
            loss = motion.objective(
                wave[:, : 8 * HOP],
                teacher[idx, : 8 * HOP],
                levels[idx],
                guard[idx],
                motion_loss=True,
            )
            loss = loss + 0.002 * (mel[:, :, :3] - x[idx, :, :3]).square().mean()
            loss = loss + plan["population_weight"] * prior.previous.population_loss(
                wave, target
            )
            loss = loss + plan["speech_weight"] * prior.retention(
                prior.first_frames(wave, clock[idx]), truth[idx], threshold, direct=True
            )
            # Both arms see the same extra recordings and the same sound-balanced draw.
            out = prior.decode(hift, model(expanded[aux]), [s[aux] for s in signals])
            if arm == "joint" or band_weight:
                part = path_loss(out, reference[aux], bins[aux], mask[aux], scale)
                if arm == "joint" and band_weight:
                    error = speech_bands(out, bins[aux]) - reference_bands[aux]
                    part = part + band_weight * robust(error).mean()
            else:
                part = prior.retention(
                    prior.first_frames(out, anchors[aux]),
                    local[aux],
                    threshold,
                    direct=True,
                )
            loss = loss + plan["path_weight"] * part
            if not loss.isfinite():
                raise ValueError("Nonfinite speech objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5, error_if_nonfinite=True
            )
            losses.append(float(loss.detach()))
        opt.step()
        if step > plan["steps"] - average:
            for arm, running in means.items():
                running.update_parameters(models[arm])
        print(
            f"{step}/{plan['steps']} control={losses[0]:.6f} joint={losses[1]:.6f} transition={float(part.detach()):.6f}",
            flush=True,
        )

    for arm, running in means.items():
        if running.n_averaged.item() != average:
            raise ValueError("Incomplete averaged checkpoint")
        models[arm].load_state_dict(running.module.state_dict())
    pins = {}
    for arm in ("level", "joint"):
        path = args.out / (arm + ".safetensors")
        model = models[arm].eval()
        save_file({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
        pins[arm] = digest(path)
    with torch.no_grad():
        train = {}
        for name, model in models.items():
            wave = torch.cat(
                [
                    prior.decode(
                        hift,
                        model(expanded[j : j + 16]),
                        [s[j : j + 16] for s in signals],
                    )
                    for j in range(0, len(items), 16)
                ]
            )
            train[name] = stats(
                wave, reference, bins, mask, scale, bands=bool(band_weight)
            )
        print("validation started", flush=True)
        v, vs, ref, rows, _, m, clock = cohort("validation")
        validation = {}
        val = paths["validation"]
        indices = torch.tensor(
            [list(groups["validation"]).index(r["id"]) for r in val], device=device
        )
        bins, mask = [t.to(device) for t in speech_grid(val)]
        for arm, model in {"stock": None, **models}.items():
            wave = ref
            if model is not None:
                corrected = model(v)
                if not torch.equal(v, model(v, 0)) or not torch.equal(
                    v[:, :, 3:], corrected[:, :, 3:]
                ):
                    raise ValueError("Nonlocal acoustic change")
                wave = prior.decode(hift, corrected, vs)
            data = motion.profile(wave[:, : 8 * HOP], ref[:, : 8 * HOP], m, rows)
            data["speech"] = prior.measurements(
                prior.first_frames(wave, clock),
                prior.first_frames(ref, clock),
                threshold,
            )
            data["transition"] = stats(
                wave[indices], ref[indices], bins, mask, scale, bands=bool(band_weight)
            )
            validation[arm] = data
            print(f"validated {arm}", flush=True)
    n = sum(map(len, groups.values())) + len(extra)
    write_json(
        args.out / "fit.json",
        {
            "scope": "First two scheduled emissions only. Full native replay and content qualification required.",
            "training_code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "weights": pins,
            "averaged_updates": average,
            "stats": {"training": train, "validation": validation},
            "checks": {
                "joint": checks(validation, bands=bool(band_weight)),
                "level": motion.checks(validation["stock"], validation["level"]),
            },
            "soft_threshold_db": threshold,
            "vowel_scale_db": scale,
            "reference_ids": {k: list(g) for k, g in groups.items()},
            "extra_ids": list(extra),
            "path_ids": {k: [r["id"] for r in g] for k, g in paths.items()},
            "exact_start_windows": n,
            "exact_decoder_calls": 2 * n,
        },
    )
    print("validation complete", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("plan", "codes", "exclude", "audit", "model", "upstream", "out"):
        cli.add_argument(
            "--" + key, type=Path, required=key in ("plan", "codes", "exclude", "audit")
        )
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--verify-only", action="store_true")
    cli.add_argument("--gpu")
    cli.add_argument("--memory-mib", type=int)
    args = cli.parse_args()
    if not args.verify_only and not all(
        [args.gpu, args.model, args.memory_mib, args.upstream, args.out]
    ):
        cli.error("Missing original model, output or scoped device budget")
    run(args)
