"""Compare complete native training recordings at original and learned strength."""

from argparse import ArgumentParser
from pathlib import Path

import torch
from audit_opening_breath import digest, read_pinned, write_json
from fit_first_sounds import checks
from fit_opening_acoustics import engine_for
from fit_opening_codes import reserve_device, tokenized
from fit_opening_rise import OpeningRise
from label_transition_context import index_by
from replay_opening_acoustics import corrected, render
from safetensors.torch import load_file

from training_suite.training.sophon_voice.latent_targets import _wav


def groups(plan, fit):
    paths = plan["paths"]
    old = read_pinned(Path(paths["original_labels"]), paths["original_sha256"])
    root = Path(paths["root"])
    new = read_pinned(root / "registration.json", paths["registration"])
    labels = read_pinned(root / "clocks.json", paths["clocks"])
    if (
        new["rows"]
        != [
            {k: b[k] for k in a}
            for a, b in zip(new["rows"], labels["rows"], strict=True)
        ]
        or labels["registration_sha256"] != paths["registration"]
        or labels["summary_sha256"] != paths["summary"]
        or labels["source_sha256"] != paths["source"]
    ):
        raise ValueError("Changed training labels")
    orig = index_by([r for r in old["rows"] if r["split"] == "train"], "id")
    added = index_by([r for r in labels["rows"] if r["split"] == "train"], "id")
    if (
        len(orig) != 40
        or len(added) != 120
        or orig.keys() & added.keys()
        or set(fit["reference_ids"]["train"]) != orig.keys()
        or set(fit["extra_ids"]) != {k for k, r in added.items() if not r["unusable"]}
        or not all(
            checks(fit["stats"]["validation"], bands="band_weight" in plan).values()
        )
    ):
        raise ValueError("Different training split or validation")
    return ((plan["train"], orig), ({**paths, "path": str(root / "capture")}, added))


def inventory(plan, fit, audit):
    seen = set()
    paths = set(fit["path_ids"]["train"])
    records = []
    for source, labels in groups(plan, fit):
        root = Path(source["path"])
        spec = read_pinned(root / "source.json", source["source"])
        table = read_pinned(root / "summary.json", source["summary"])
        if (
            spec["voice_sha256"] != audit["conditioning"]["sha256"]
            or spec["upstream_commit"] != audit["source_revision"]
            or spec["arm"] != "stock"
            or spec["sample_rate_hz"] != 24000
            or spec["decoder_steps"] != 2
            or spec["waveform_seed"] != "run_seed_plus_zero_based_panel_index"
            or not table["planned"] == table["replay_exact"] == len(table["rows"])
        ):
            raise ValueError("Changed Talker controls")
        index = index_by(table["rows"], "id")
        for i, key in enumerate(index):
            if key not in labels:
                continue
            r = index[key]
            text = tokenized(r["tagged_text"])
            label = labels[key]
            if (
                Path(key).name != key
                or not text
                or text in seen
                or text[0] != label["word"]
                or r["tagged_text"].lstrip().startswith("[")
                or not r["native_replay_exact"]
                or r["language"] != "en"
                or r["replay_samples"] <= 12000
                or not label["sha256"] == r["waveform_sha256"] == r["replay_sha256"]
                or digest(root / (key + ".wav")) != label["sha256"]
                or digest(root / (key + ".safetensors")) != r["latent_sha256"]
            ):
                raise ValueError(f"Unverified training case {key}")
            seen.add(text)
            records.append((root, r, spec["seed"] + i, key in paths))
    if len(records) != 160 or {r["id"] for _, r, _, used in records if used} != paths:
        raise ValueError("Incomplete training inventory")
    return records


@torch.no_grad()
def run(args):
    p = read_pinned(args.plan, args.plan_sha256)
    root = Path(p["root"])
    plan = read_pinned(root / "plan.json", p["plan"])
    fit = read_pinned(root / "fit/fit.json", p["fit"])
    weights = root / "fit/joint.safetensors"
    if (
        fit["plan_sha256"] != p["plan"]
        or digest(weights) != fit["weights"]["joint"]
        or fit["training_code_sha256"] != plan["code"]
        or plan["kind"] != "opening_path_v1"
        or digest(Path(__file__)) != p["renderer"]
    ):
        raise ValueError("Changed opening model")
    audit = read_pinned(args.audit, plan["audit"])
    records = inventory(plan, fit, audit)
    print(f"Verified {len(records)} training recordings", flush=True)
    if args.verify_only:
        return
    reserve_device(args.gpu, args.memory_mib)
    model = OpeningRise()
    model.load_state_dict(load_file(weights))
    model.eval().cuda()
    engine, core = engine_for(args, audit)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    rows = []
    for root, r, seed, used in records:
        key = r["id"]
        frames = load_file(root / (key + ".safetensors"), device="cuda")["frames"]
        torch.manual_seed(seed)
        a, before = render(core, engine, r, frames, trace=True)
        torch.manual_seed(seed)
        b, after = render(
            core,
            corrected(engine, model, 1, False),
            r,
            frames,
            trace=True,
            preserve=True,
        )
        if (
            before != after
            or len(a) != 2 * r["replay_samples"]
            or a[24000:] != b[24000:]
        ):
            raise ValueError(f"Changed pitch, duration or later audio for {key}")
        row = dict(id=key, text=r["tagged_text"], used_path=used, seed=seed, **before)
        for arm, pcm in (("stock", a), ("joint", b)):
            path = args.out / f"{key}-{arm}.wav"
            _wav(path, pcm)
            row[arm] = digest(path)
        if row["stock"] != r["waveform_sha256"]:
            raise ValueError(f"Different stock rendering for {key}")
        rows.append(row)
        print(f"{len(rows)}/{len(records)} {key}", flush=True)
    write_json(
        args.out / "renders.json", {"plan_sha256": args.plan_sha256, "rows": rows}
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("plan", "model", "upstream", "audit", "out"):
        cli.add_argument("--" + key, type=Path, required=key in ("plan", "audit"))
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--verify-only", action="store_true")
    cli.add_argument("--gpu")
    cli.add_argument("--memory-mib", type=int)
    args = cli.parse_args()
    if not args.verify_only and not all(
        [args.model, args.upstream, args.gpu, args.memory_mib, args.out]
    ):
        cli.error("Require original sources and scoped hardware")
    run(args)
