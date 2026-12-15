"""Run the frozen paired mel correction on exact original Talker schedules."""

from argparse import ArgumentParser
from pathlib import Path

import check_mel_transfer as transfer
import replay_pause_spectrum as native
import torch
from audit_opening_breath import digest, read_pinned, words, write_json
from extend_attack_training import overlaps
from safetensors.torch import load_file

from training_suite.training.sophon_voice.latent_targets import _wav


def prepare(folder, plan):
    result = read_pinned(folder / "transfer.json", plan["transfer"])
    origin = read_pinned(folder / "transfer-plan.json", result["plan_sha256"])
    if (
        not result["passes"]
        or plan["kind"] != "paired_mel_replay_v1"
        or plan["arms"] != {"stock": None, "zero": 0, "half": 0.5, "full": 1}
        or result["code_sha256"] != digest(Path(transfer.__file__))
        or plan["render_sha256"] != digest(Path(native.__file__))
    ):
        raise ValueError("Unqualified training input")
    model, centers, settings = transfer.load_model(folder, origin)
    profile = read_pinned(folder / "profile/summary.json", settings["profile"])
    inputs = read_pinned(folder / "profile-plan.json", profile["plan_sha256"])
    previous = Path(inputs["previous"])
    repeat = read_pinned(previous / "within/repeat.json", inputs["repeat"])
    spec = read_pinned(previous / "within/repeat-plan.json", repeat["plan_sha256"])
    aligned = read_pinned(previous / "aligned.json", spec["alignment"])
    training, source = transfer.repeat.extra.alignment.evidence(
        previous, aligned["capture_sha256"]
    )
    blocked = {tuple(words(r["text"])) for r in source["rows"]}
    return model, centers, inputs, training, source, blocked


def verified_inputs(plan, split, blocked):
    records = native.evidence(plan, split)
    rows = native.rows_for(plan, split)
    seen = set()
    for record in records:
        key = record["id"]
        row = rows[key]
        tokens = tuple(words(row["tagged_text"]))
        file = Path(record["file"]).with_suffix(".safetensors")
        if (
            key in seen
            or Path(key).name != key
            or overlaps(tokens, blocked)
            or digest(file) != row["latent_sha256"]
            or record["waveform_sha256"] != row["waveform_sha256"]
        ):
            raise ValueError(f"Nonindependent or unverified speech input {key}")
        seen.add(key)
        clip, wave = native.read_clip(Path(plan["capture"]), record)
        yield key, row, clip, wave, file
    if seen != rows.keys():
        raise ValueError("Missing native speech")


@torch.no_grad()
def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    model, _, inputs, _, _, blocked = prepare(args.plan.parent, plan)
    audit = read_pinned(args.audit, plan["audit"])
    source = read_pinned(
        Path(plan["capture"]).parent / "plan.json", plan["source_plan"]
    )
    if (
        source["voice"] != inputs["voice_sha256"]
        or source["voice"] != audit["conditioning"]["sha256"]
    ):
        raise ValueError("Different conditioning voice")
    if args.split == "held":
        judgment = read_pinned(
            args.plan.parent / "validation-summary.json", args.validation_sha256
        )
        if (
            not judgment["passes"]
            or judgment["split"] != "validation"
            or judgment["plan_sha256"] != args.plan_sha256
            or judgment["replay_sha256"] != digest(Path(__file__))
        ):
            raise ValueError("Missing passing validation")
    records = verified_inputs(plan, args.split, blocked)
    if args.verify_only:
        for i, (key, row, clip, wave, file) in enumerate(records, 1):
            transfer.predict(model, clip["mel"], clip["windows"][:, 1])
            print(f"{i}/32 verified {key}", flush=True)
        return
    native.reserve_device(args.gpu, args.memory_mib)
    model.cuda()
    torch.manual_seed(plan["seed"])
    engine, core = native.engine_for(args, audit)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    rows = []

    def apply(original, mask, strength):
        return model(original, strength)

    for key, row, clip, wave, file in records:
        frames = load_file(file, device="cuda")["frames"]
        mask = torch.ones((1, clip["mel"].shape[1]), device="cuda", dtype=torch.bool)
        results = {}
        for name in ("stock", "zero", "half", "full"):
            strength = plan["arms"][name]
            torch.manual_seed(plan["seed"])
            pcm, trace = native.render(
                engine,
                core,
                row,
                frames,
                clip,
                mask,
                None if strength is None else apply,
                strength,
            )
            if name == "stock":
                base = trace
            dest = args.out / f"{key}-{name}.wav"
            _wav(dest, pcm)
            pin = digest(dest)
            if (
                len(pcm) != 2 * len(wave)
                or base != trace
                or (name in ("stock", "zero") and pin != row["waveform_sha256"])
            ):
                raise ValueError(
                    f"Changed speech clock, pitch, source or baseline {key} {name}"
                )
            results[name] = {"file": dest.name, "sha256": pin, **trace}
            print(f"{4 * len(rows) + len(results)}/128 {key} {name}", flush=True)
        rows.append(
            {
                "id": key,
                "text": row["tagged_text"],
                "language": row["language"],
                "samples": len(wave),
                "stock_sha256": row["waveform_sha256"],
                "arms": results,
            }
        )
    write_json(
        args.out / "renders.json",
        {
            "rows": rows,
            "arms": list(plan["arms"]),
            "split": args.split,
            "plan_sha256": args.plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "validation_sha256": args.validation_sha256,
            "gpu": args.gpu,
            "scope": plan["scope"],
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("plan", "model", "upstream", "audit", "out"):
        cli.add_argument("--" + name, type=Path, required=name in ("plan", "audit"))
    cli.add_argument("--split", choices=("validation", "held"), required=True)
    cli.add_argument("--validation-sha256")
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--gpu")
    cli.add_argument("--memory-mib", type=int)
    cli.add_argument("--verify-only", action="store_true")
    args = cli.parse_args()
    if not args.verify_only and not all(
        (args.model, args.upstream, args.gpu, args.out, args.memory_mib)
    ):
        cli.error("Supply the scoped GPU, budget, original model and output path.")
    run(args)
