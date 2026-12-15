"""Rehearse cue-conditioned Talker text memory on genuinely generated frames."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_laugh_text_trajectory import LaughterMemory, objective, predicted_frames, prepare_example
from fit_talker_code_targets import emit


def align_history(stock_frames, stock_cursors, generated_frames, generated_cursors):
    """Use generated acoustic histories only at the same native text cursor."""
    if len(stock_frames) != len(stock_cursors) or len(generated_frames) != len(generated_cursors):
        raise ValueError("Each frame sequence must carry its complete pre-step cursor trace")
    stock_positions, rollout_positions = defaultdict(list), defaultdict(list)
    for index, cursor in enumerate(stock_cursors):
        stock_positions[cursor].append(index)
    for index, cursor in enumerate(generated_cursors):
        rollout_positions[cursor].append(index)
    history = stock_frames.clone()
    covered = torch.zeros(len(history), dtype=torch.bool, device=history.device)
    for cursor, original in stock_positions.items():
        observed = rollout_positions.get(cursor, [])
        if not observed:
            continue
        # Keep progression within the same text token. Repeated dwell frames
        # have a different count in an independent rollout of the same line.
        n = len(original)
        positions = [min(len(observed) - 1, int((i + .5) * len(observed) / n)) for i in range(n)]
        selected = [observed[position] for position in positions]
        history[original] = generated_frames[selected].to(history)
        covered[original] = True
    return history, covered


@dataclass
class Rehearsal:
    history: torch.Tensor
    covered: torch.Tensor
    baseline: torch.Tensor
    strength: float


@torch.no_grad()
def prepare_rehearsal(engine, core, stock, row, request, root):
    path = root / "rehearsal" / "native" / f'{row["id"]}.safetensors'
    if digest(path) != row["latent_sha256"] or not row["native_replay_exact"]:
        raise ValueError("Rehearsal requires an intact, replayable native rollout")
    voiced = load_file(path, device="cuda")["frames"]
    clock = stock.row["text_alignment"]
    generated = row["text_alignment"]
    if clock["token_ids"] != generated["token_ids"] or clock["register"] != generated["register"]:
        raise ValueError("The generated history uses a different text or native voice register")
    aligned, covered = align_history(stock.frames, clock["pre_step_cursors"], voiced, generated["pre_step_cursors"])
    if not covered.any():
        raise ValueError("The rehearsal contains no corresponding text-cursor history")
    previous_mask = torch.cat((covered.new_zeros(1), covered))
    baseline, _, _ = predicted_frames(engine, core, aligned, stock.memory, clock, stock.voice, training=False)
    return Rehearsal(aligned, previous_mask, baseline, request["strength"])


def rehearsal_loss(engine, core, control, example, rehearsal, *, code_weight, timing_weight, frame_weight):
    prepared = control(example.memory, example.marks, rehearsal.strength)
    frames, advance, stop = predicted_frames(
        engine, core, rehearsal.history, prepared, example.row["text_alignment"], example.voice, training=True,
    )
    _, stable_advance, stable_stop = example.stock
    changed = frames - rehearsal.baseline
    # Use observed autoregressive history for this perturbation. Anchor the
    # measured difference to the original frame and keep missing cursors fixed.
    supported = rehearsal.covered[:-1]
    repaired = example.frames + torch.where(supported[:, None], changed, torch.zeros_like(changed))
    logits, _, _ = emit(core.m2, repaired, len(example.code_reference))
    lexical = F.kl_div(logits.log_softmax(-1), example.code_reference, log_target=True, reduction="batchmean")
    advance_loss = F.kl_div(
        advance[:-1][supported].log_softmax(-1), stable_advance[:-1][supported].log_softmax(-1),
        log_target=True, reduction="batchmean",
    ) if supported.any() else lexical * 0.
    stop_loss = F.smooth_l1_loss(stop[rehearsal.covered] / 4., stable_stop[rehearsal.covered] / 4.)
    frame_stability = F.smooth_l1_loss(
        repaired[supported] / core.m.sd, example.frames[supported] / core.m.sd,
    ) if supported.any() else lexical * 0.
    return code_weight * lexical + timing_weight * (advance_loss + stop_loss) + frame_weight * frame_stability


def run(args):
    root = args.root
    policy = read_pinned(root / "trajectory-plan.json", args.plan_sha256)
    pins = read_pinned(root / "fit-pins.json", policy["pins_sha256"])
    labels = read_pinned(root / "word-dynamics/labels.json", policy["labels_sha256"])
    if labels["pins_sha256"] != policy["pins_sha256"]:
        raise ValueError("Rehearsal labels must use the archived clocks")
    original_plan = read_pinned(root / "plan.json", pins["plan"])
    archived_mels = read_pinned(root / "mels/summary.json", pins["mels"])
    identity = read_pinned(root / "capture/source.json", archived_mels["capture_source_sha256"])
    capture = read_pinned(root / "capture/summary.json", archived_mels["capture_summary_sha256"])
    scheduled = {row["id"]: row for row in capture["rows"]}
    mels = {row["id"]: row for row in archived_mels["rows"]}
    rehearsal = read_pinned(root / "rehearsal/summary.json", policy["rehearsal_sha256"])
    native = read_pinned(root / "rehearsal/native/summary.json", rehearsal["capture_summary_sha256"])
    by_id = {row["id"]: row for row in native["rows"]}
    checkpoint_path = Path(policy["initial_weights"])
    if digest(checkpoint_path) != policy["initial_weights_sha256"] or rehearsal["weights_sha256"] != policy["initial_weights_sha256"]:
        raise ValueError("Rehearsal must use the same checkpoint that generated its history")
    by_script = defaultdict(list)
    train_ids = {row["id"] for row in original_plan["rows"] if row["split"] == "train"}
    for request in rehearsal["rows"]:
        if request["script"] not in train_ids:
            raise ValueError("A held-out script entered training rehearsal")
        by_script[request["script"]].append(request)
    word_labels = defaultdict(list)
    for label in labels["rows"]["train"]:
        word_labels[label["script"]].append(label)
    if set(word_labels) != by_script.keys() or any(len(rows) != 2 for rows in by_script.values()):
        raise ValueError("Expected complete half and full rollout histories for the fitting scripts")
    pairs = [row for row in original_plan["rows"] if row["id"] in by_script]
    engine, core = load_audited_engine(args, identity)
    core.hift.f0_predictor.to(torch.float64)
    fit = root / "fit"
    fit.mkdir(mode=0o700)
    write_json(fit / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    data, coverage = [], []
    for index, pair in enumerate(pairs, 1):
        source = pair["native"]["directed"]
        example = prepare_example(root, engine, core, pair, scheduled[source], mels[source], word_labels[pair["id"]])
        if example is not None:
            variants = []
            for request in by_script[pair["id"]]:
                prepared = prepare_rehearsal(engine, core, example, by_id[request["id"]], request, root)
                coverage.append({
                    "id": request["id"], "history_frames": int(prepared.covered.sum()),
                    "stock_frames": len(example.frames), "strength": prepared.strength,
                })
                variants.append(prepared)
            data.append((example, variants))
        print(f"prepare {index}/{len(pairs)} {source}", flush=True)
    actors = Counter(example.speaker for example, _ in data)
    if not data or actors.keys() != {pair["speaker"] for pair in pairs}:
        raise ValueError("Rehearsal has no valid data for one training actor")
    control = LaughterMemory(core.m.bos.numel(), policy["rank"], policy["bound"]).cuda()
    control.load_state_dict(load_file(checkpoint_path, device="cuda"), strict=True)
    optimizer = torch.optim.AdamW(control.parameters(), lr=policy["rate"], foreach=False)
    history = []
    total = len(data) * policy["epochs"]
    for epoch in range(policy["epochs"]):
        for index, (example, variants) in enumerate(Random(policy["seed"] + epoch).sample(data, len(data))):
            optimizer.zero_grad(set_to_none=True)
            variant = variants[(index + epoch) % len(variants)]
            weight = len(data) / (len(actors) * actors[example.speaker])
            supervised, pitch = objective(engine, core, control, example, strength=variant.strength)
            (weight * supervised).backward()
            feedback = rehearsal_loss(
                engine, core, control, example, variant, code_weight=policy["code_weight"],
                timing_weight=policy["timing_weight"], frame_weight=policy["frame_weight"],
            )
            (weight * feedback).backward()
            gradient = torch.nn.utils.clip_grad_norm_(control.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            history.append([float(supervised.detach()), float(pitch), float(feedback.detach()), float(gradient)])
            print(f"update {len(history)}/{total} loss={history[-1][0]:.6f} feedback={history[-1][2]:.6f}", flush=True)
    output = fit / "text-control.safetensors"
    save_file({name: value.detach().cpu() for name, value in control.state_dict().items()}, output)
    write_json(fit / "summary.json", {
        "scope": "Talker cue memory trained with original and cursor-aligned generated acoustic history",
        "checkpoint_sha256": digest(output), "plan_sha256": args.plan_sha256,
        "initial_weights_sha256": policy["initial_weights_sha256"], "rehearsal_sha256": policy["rehearsal_sha256"],
        "training_scripts": len(data), "training_words": sum(len(example.target) for example, _ in data),
        "updates": len(history), "history": history, "coverage": coverage,
        "peak_mib": torch.cuda.max_memory_reserved() / 1024**2,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "audit", "model", "upstream"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("plan-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", required=True, type=int)
    run(parser.parse_args())
