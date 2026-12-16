"""Polish the causal mel residual on the original emitted PCM join schedule."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean

from safetensors.torch import save_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_e2_packet_residual import load_residual
from fit_e2_packet_waveform import Example, make_example, protected_error, records, waveform_objective
from fit_original_source_e2_residual import correct_mel
from fit_paired_whisper_mel import verified_file
from native_emitted_join_loss import JoinGuard, emitted_join_cost, prepare_join_guard
from native_hift_replay import render_with_excitation
from score_e2_packet_lookahead import SAMPLE_RATE, bounds


ONSET_HOP = SAMPLE_RATE // 100
ONSET_WIDTH = 2 * ONSET_HOP


@dataclass
class OnsetEnvelope:
    frames: torch.Tensor
    stock_db: torch.Tensor


@dataclass
class Take:
    example: Example
    joins: JoinGuard | None
    seed_audio: torch.Tensor
    onset: OnsetEnvelope | None = None


def onset_envelope(audio, frames):
    windows = audio.unfold(0, ONSET_WIDTH, ONSET_HOP)[frames]
    detail = windows[:, 1:] - .97 * windows[:, :-1]
    power = torch.stack((windows.square().mean(-1), detail.square().mean(-1)))
    return 10. * (power + 1e-6).log10()


def prepare_onsets(stock, anchors):
    if not anchors:
        return None
    starts = [max(bounds(word, clock)[0] for clock in ("ctc", "whisper")) for word in anchors.values()]
    count = 1 + (len(stock) - ONSET_WIDTH) // ONSET_HOP
    centers = (torch.arange(count, device=stock.device) + 1) * ONSET_HOP / SAMPLE_RATE
    supported = (centers[:, None] - centers.new_tensor(starts)).abs().amin(dim=1) <= .04
    frames = supported.nonzero().flatten()
    return OnsetEnvelope(frames, onset_envelope(stock, frames)) if len(frames) else None


def onset_cost(audio, target):
    if target is None:
        return audio.new_zeros(())
    deviation = (onset_envelope(audio, target.frames) - target.stock_db).abs()
    return (deviation.mean() + deviation.quantile(.90)) / 20.


def loss(hift, model, take, policy, *, recompute):
    item = take.example
    mel = correct_mel(model, item.mel, 1.)
    audio = render_with_excitation(hift, mel, item.windows, recompute=recompute)
    waveform, _, _ = waveform_objective(audio, item, policy)
    boundary = emitted_join_cost(audio, take.joins, median_margin_db=policy["join_margin_db"])
    retention = protected_error(audio, take.seed_audio, item.lex_weights)
    onset = onset_cost(audio, take.onset)
    total = waveform + policy["join_weight"] * boundary + policy["seed_pcm_weight"] * retention
    return total + policy.get("onset_weight", 0.) * onset, boundary, onset


def run(args):
    policy = read_pinned(args.policy, args.policy_sha256)
    seed = read_pinned(args.seed_fit / "fit.json", args.seed_sha256)
    split = read_pinned(args.seed_fit / "split.json", seed["split_sha256"])
    targets = read_pinned(args.targets / "summary.json", seed["targets_sha256"])
    train_ids, validation_ids = (set(split[f"{label}_ids"]) for label in ("fit", "validation"))
    if (not train_ids or not validation_ids or train_ids & validation_ids
            or {row["id"] for row in targets["rows"]} != train_ids | validation_ids):
        raise ValueError("The waveform fit must preserve the disjoint optimizer split")
    if policy["updates"] != len(train_ids):
        raise ValueError("Run one complete optimizer epoch under the frozen waveform policy")

    registered = {row["id"]: row for row in targets["rows"]}
    inputs = []
    identity = None
    for archive, pin in targets["archives"]:
        root = Path(archive)
        cohort, receipt = records(root, pin, ("optimize",))
        source = read_pinned(root / "render/source.json", receipt["source_sha256"])
        voice_fields = ("voice_sha256", "upstream_commit", "audit_sha256")
        if identity is not None and any(source[field] != identity[field] for field in voice_fields):
            raise ValueError("All original excitation references must use the same audited Talker and voice")
        identity = source
        inputs.extend((root, *record) for record in cohort)
    if len(inputs) != len(registered) or {row["id"] for _, row, _, _ in inputs} != set(registered):
        raise ValueError("Use exactly the original optimizer speech for waveform fitting")

    engine, core = load_audited_engine(args, identity)
    hift = core.hift.eval().requires_grad_(False)
    model = load_residual(verified_file(args.seed_fit, seed["model"]["file"], seed["model"]["sha256"])).to(engine.dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=policy["lr"])
    args.out.mkdir(mode=0o700)
    (args.out / "split.json").write_bytes((args.seed_fit / "split.json").read_bytes())
    write_json(args.out / "ready.json", {"gpu": args.gpu, "clips": len(inputs)})
    train, validation = [], []
    onset_weight = policy.get("onset_weight", 0.)
    with torch.no_grad():
        for index, (root, row, panel, anchors) in enumerate(inputs, 1):
            if registered[row["id"]]["waveform_sha256"] != row["waveform_sha256"]:
                raise ValueError("The original optimizer waveform differs from the feature pair")
            example = make_example(engine, hift, row, panel, anchors, root, policy)
            joins = prepare_join_guard(example.stock, example.windows, fixed_reference=True)
            reference = render_with_excitation(hift, correct_mel(model, example.mel, 1.), example.windows)
            onset = prepare_onsets(example.stock, anchors) if onset_weight else None
            (train if row["id"] in train_ids else validation).append(Take(example, joins, reference, onset))
            print(f"prepared {index}/{len(inputs)}", flush=True)
    if onset_weight and not all(any(take.onset for take in partition) for partition in (train, validation)):
        raise ValueError("The fitting and validation partitions both need timed word onsets")

    @torch.no_grad()
    def validate(update):
        model.eval()
        values = [loss(hift, model, take, policy, recompute=False) for take in validation]
        return {"update": update, "objective": mean(float(value) for value, _, _ in values),
                "boundary": mean(float(boundary) for _, boundary, _ in values),
                "onset": mean(float(onset) for _, _, onset in values)}

    def report_validation(row):
        print(f"validation {row['update']} objective {row['objective']:.6f} "
              f"boundary {row['boundary']:.6f} onset {row['onset']:.6f}", flush=True)

    evaluations = [validate(0)]
    best = evaluations[0]
    report_validation(best)
    checkpoint = args.out / "residual.safetensors"
    save_file({key: tensor.cpu() for key, tensor in model.state_dict().items()}, checkpoint)
    Random(policy["seed"]).shuffle(train)
    gradient_info = None
    for update, take in enumerate(train, 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, boundary, onset = loss(hift, model, take, policy, recompute=True)
        if not torch.isfinite(total):
            raise ValueError("The waveform objective must be finite")
        if gradient_info is None and float(boundary.detach()) > 0:
            gradient = torch.autograd.grad(boundary, tuple(model.parameters()), retain_graph=True)
            norm = sum(float(value.detach().square().sum()) for value in gradient) ** .5
            if 0 < norm < float("inf"):
                gradient_info = {"id": take.example.evidence["id"], "update": update, "norm": norm}
                write_json(args.out / "join-gradient.json", gradient_info)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        print(f"waveform update {update}/{len(train)} loss {float(total.detach()):.6f} "
              f"join {float(boundary.detach()):.6f} onset {float(onset.detach()):.6f}", flush=True)
        if update in policy["validation_updates"]:
            row = validate(update)
            evaluations.append(row)
            improved_onsets = not onset_weight or row["onset"] < evaluations[0]["onset"]
            if (row["objective"] < best["objective"] and row["boundary"] < evaluations[0]["boundary"]
                    and improved_onsets):
                best = row
                save_file({key: tensor.cpu() for key, tensor in model.state_dict().items()}, checkpoint)
            report_validation(row)
    if gradient_info is None:
        raise ValueError("The fixed join waveform loss never reached the causal model")
    write_json(args.out / "fit.json", {
        "scope": "Single-pass causal residual trained against original-source native PCM joins",
        "targets_sha256": seed["targets_sha256"], "split_sha256": seed["split_sha256"],
        "seed_fit_sha256": args.seed_sha256, "policy_sha256": args.policy_sha256,
        "model": {**seed["model"], "file": checkpoint.name, "sha256": digest(checkpoint)},
        "strengths": seed["strengths"], "updates": len(train), "selected_update": best["update"],
        "validation": evaluations, "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved() // (1024 * 1024),
        "onset_support": {name: {"clips": sum(take.onset is not None for take in subset),
                                  "frames": sum(len(take.onset.frames) for take in subset if take.onset is not None)}
                          for name, subset in (("fit", train), ("validation", validation))},
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("targets", "seed-fit", "policy", "model", "audit", "upstream", "out"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    for argument in ("seed-sha256", "policy-sha256", "gpu"):
        parser.add_argument(f"--{argument}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
