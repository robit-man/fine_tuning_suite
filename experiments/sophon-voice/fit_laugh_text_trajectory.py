"""Fit cue-conditioned trajectories in native Talker text memory."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from random import Random

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_e2_reference_residual import differentiate_chunk
from fit_native_delivery import decode, projected_frames
from fit_talker_code_targets import emit, native_windows
from fit_word_laugh_spectrum import interior


class LaughterMemory(nn.Module):
    """Small contextual adapter applied only to compiled laughter-span tokens."""

    def __init__(self, width, rank, bound):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        self.bound = bound
        nn.init.zeros_(self.up.weight)

    def forward(self, memory, marks, strength=1.):
        if not strength or not marks.any():
            return memory
        source = F.layer_norm(memory.float(), (memory.shape[-1],))
        shift = self.up(self.down(source).tanh()).tanh() * (strength * self.bound)
        return (memory.float() + torch.where(marks[:, None], shift, torch.zeros_like(shift))).to(memory.dtype)


def laughter_marks(engine, memory, count, offset, controls):
    marked = torch.zeros(len(memory), dtype=torch.bool, device=memory.device)
    events = (controls or {}).get("evv")
    if events is None:
        return marked
    if len(events) != count or offset + count != len(memory):
        raise ValueError("Compiled laughter marks and native text memory differ")
    channel = engine.S.EV_NC + engine.MK.SP["laughter"]
    marked[offset:] = events[:, channel].to(device=memory.device) > 0
    return marked


@torch.no_grad()
def recover_text(engine, core, row):
    matched = []
    prepare = engine.FG.prep

    def observe(model, tokenizer, texts, langs, conditions=None):
        compiled = prepare(model, tokenizer, texts, langs, conditions)
        options = (conditions or [None])[0]
        ids = (options or {}).get("ids")
        if ids is None:
            ids = tokenizer(texts[0], add_special_tokens=False).input_ids + [core.IM]
        memory, count, offset, voice = compiled[0]
        if ids != row["text_alignment"]["token_ids"] or offset != row["text_alignment"]["text_context_length"]:
            raise ValueError(f"Recovered text does not match the archived tokens for {row['id']}")
        marked = laughter_marks(engine, memory, count, offset, options)
        matched.append((memory.clone(), None if voice is None else voice.clone(), marked))
        return compiled

    engine.FG.prep = observe
    try:
        session = engine.Session(core, row["language"], None, lambda _pcm: None)
        session.add_text(row["tagged_text"])
        session.finish()
        session.refresh(core, 0)
    finally:
        engine.FG.prep = prepare
    memory, voice, marked = matched[0]
    if len(matched) != 1 or not marked.any():
        raise ValueError("The recorded directed utterance does not produce one native laughter span")
    return memory, voice, marked


def predicted_frames(engine, core, frames, memory, clock, voice, *, training):
    def talker(prepared):
        decoded, _ = decode(core.m, engine.S, frames, prepared, clock, clock["pre_step_cursors"], voice)
        return (
            projected_frames(core.m, engine.S, decoded, training=False),
            decoded.advance_logits[0].float(),
            decoded.stop_logits[0].float(),
        )

    return checkpoint(talker, memory, use_reentrant=False) if training else talker(memory)


def log_pitch(hift, mel):
    f0 = hift.f0_predictor(mel.double(), finalize=True)[0].float()
    return f0, 12. * f0.clamp_min(40.).log2()


@dataclass
class TrajectoryExample:
    identifier: str
    speaker: str
    frames: torch.Tensor
    memory: torch.Tensor
    voice: torch.Tensor | None
    marks: torch.Tensor
    row: dict
    stock: tuple
    code_reference: torch.Tensor
    mels: list
    streams: list
    masks: torch.Tensor
    target: torch.Tensor
    centers: torch.Tensor
    speech: torch.Tensor


@torch.no_grad()
def prepare_example(root, engine, core, pair, row, observation, labels):
    archive = root / "capture" / (row["id"] + ".safetensors")
    mel_path = root / "mels" / (row["id"] + ".npy")
    if digest(archive) != row["latent_sha256"] or digest(mel_path) != observation["mel_sha256"]:
        raise ValueError("Captured native frames or original mels changed")
    frames = load_file(archive, device="cuda")["frames"]
    memory, voice, marks = recover_text(engine, core, row)
    clock = row["text_alignment"]
    if len(clock["pre_step_cursors"]) != len(frames):
        raise ValueError("Native Talker frames and text cursor trace disagree")
    if tuple(map(tuple, row["native_adapter_plans"])) != tuple(native_windows(len(frames), core.m2.ad.la)):
        raise ValueError("Registered adapter windows disagree with the differentiable E2 adapter")
    count = row["replay_samples"] // 960
    logits, mu, _ = emit(core.m2, frames, count)
    mel = torch.from_numpy(np.load(mel_path, allow_pickle=False)).cuda()[None]
    if mu.shape[-1] != mel.shape[-1] or mu.shape[-1] * 480 != row["replay_samples"]:
        raise ValueError("Original E2 and HiFT differ on the native frame clock")
    f0, semitones = log_pitch(core.hift, mel)
    words, targets = [], []
    for item in labels:
        where = torch.from_numpy(interior(item["intervals"]["native-directed"], mel.shape[-1])).cuda()
        where &= f0 >= 55.
        if where.sum() < 2:
            continue
        word_shift = item["human"]["pitch_delta_st"] - item["native"]["pitch_delta_st"]
        words.append(where)
        targets.append(semitones[where].mean() + word_shift)
    if not words:
        return None
    masks = torch.stack(words)
    centers = masks.any(dim=0)
    speech = f0 >= 55.
    stream = engine.Render(core, "en").v2
    stream.use_graph = False
    stock_mels = list(mel.split(stream.ch, dim=-1))
    local_streams = []
    # Local derivatives use the archived mel as the anchor. Cached eager
    # context never replaces the actual original-waveform zero control.
    eager = getattr(stream, "gen0_kvc", stream.gen)
    for index, chunk in enumerate(mu[None].split(stream.ch, dim=-1)):
        start = index * stream.ch
        saved = None
        expected = None
        if centers[max(0, start - 3):start + chunk.shape[-1] + 3].any():
            saved = copy(stream)
            saved.chunks = list(stream.chunks)
            saved.use_graph = False
            expected = differentiate_chunk(saved, chunk, recompute=False)
        actual = eager(chunk)
        if expected is not None:
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
            local_streams.append((index, saved, expected))
    stock = predicted_frames(engine, core, frames, memory, clock, voice, training=False)
    return TrajectoryExample(row["id"], pair["speaker"], frames, memory, voice, marks, row,
                             stock, logits.log_softmax(-1), stock_mels, local_streams,
                             masks, torch.stack(targets), centers, speech)


def objective(engine, core, control, example, *, strength):
    prepared = control(example.memory, example.marks, strength)
    predicted, advance, stop = predicted_frames(
        engine, core, example.frames, prepared, example.row["text_alignment"], example.voice, training=True
    )
    native_frames, native_advance, native_stop = example.stock
    frames = example.frames + (predicted - native_frames)
    logits, mu, _ = emit(core.m2, frames, len(example.code_reference))
    lexical = F.kl_div(logits.log_softmax(-1), example.code_reference, log_target=True, reduction="batchmean")
    blocks = list(example.mels)
    for index, stream, eager_stock in example.streams:
        start = index * stream.ch
        chunk = mu[None, :, start:start + blocks[index].shape[-1]]
        rendered = differentiate_chunk(stream, chunk, recompute=True)
        blocks[index] = blocks[index] + (rendered - eager_stock)
    mel = torch.cat(blocks, dim=-1)
    _, pitch = log_pitch(core.hift, mel)
    pitch_avg = (example.masks * pitch).sum(1) / example.masks.sum(1)
    stock_mel = torch.cat(example.mels, dim=-1)
    with torch.no_grad():
        _, stock_pitch = log_pitch(core.hift, stock_mel)
        base = (example.masks * stock_pitch).sum(1) / example.masks.sum(1)
    desired = torch.lerp(base, example.target, strength)
    trajectory = F.smooth_l1_loss(pitch_avg / 3., desired / 3.)
    outside = ~example.centers
    preserved = F.smooth_l1_loss(mel[..., outside], stock_mel[..., outside])
    timing = F.smooth_l1_loss(advance, native_advance) + F.smooth_l1_loss(stop, native_stop)
    return trajectory + lexical + .5 * preserved + .1 * timing, trajectory.detach()


def run(args):
    root = args.root
    policy = read_pinned(root / "trajectory-plan.json", args.plan_sha256)
    pins = read_pinned(root / "fit-pins.json", policy["pins_sha256"])
    labels = read_pinned(root / "word-dynamics/labels.json", policy["labels_sha256"])
    if labels["pins_sha256"] != policy["pins_sha256"]:
        raise ValueError("The laughter targets use a different archived clock")
    plan = read_pinned(root / "plan.json", pins["plan"])
    captured_mels = read_pinned(root / "mels/summary.json", pins["mels"])
    identity = read_pinned(root / "capture/source.json", captured_mels["capture_source_sha256"])
    capture = read_pinned(root / "capture/summary.json", captured_mels["capture_summary_sha256"])
    mels = {row["id"]: row for row in captured_mels["rows"]}
    rows = {row["id"]: row for row in capture["rows"]}
    admitted = defaultdict(list)
    for label in labels["rows"]["train"]:
        admitted[label["script"]].append(label)
    training = [pair for pair in plan["rows"] if pair["split"] == "train" and pair["id"] in admitted]
    held = [pair for pair in plan["rows"] if pair["split"] == "dev"]
    for key in ("text", "speaker"):
        if not held or {pair[key] for pair in training} & {pair[key] for pair in held}:
            raise ValueError(f"The conditional fit would share held {key}")
    engine, core = load_audited_engine(args, identity)
    core.hift.f0_predictor.to(torch.float64)
    root.joinpath("fit").mkdir(mode=0o700)
    write_json(root / "fit" / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    examples = []
    for index, pair in enumerate(training, 1):
        take = pair["native"]["directed"]
        prepared = prepare_example(root, engine, core, pair, rows[take], mels[take], admitted[pair["id"]])
        if prepared is not None:
            examples.append(prepared)
        print(f"prepare {index}/{len(training)} {take}", flush=True)
    actors = Counter(row.speaker for row in examples)
    if actors.keys() != {pair["speaker"] for pair in training}:
        raise ValueError("The conditional pitch fit lost one training actor")
    torch.manual_seed(policy["seed"])
    control = LaughterMemory(core.m.bos.numel(), policy["rank"], policy["bound"]).cuda()
    optimizer = torch.optim.AdamW(control.parameters(), lr=policy["rate"], foreach=False)
    total = len(examples) * policy["epochs"]
    losses = []
    for epoch in range(policy["epochs"]):
        for example in Random(policy["seed"] + epoch).sample(examples, len(examples)):
            optimizer.zero_grad(set_to_none=True)
            strength = (.5, 1.)[(len(losses) + epoch) % 2]
            loss, pitch_loss = objective(engine, core, control, example, strength=strength)
            (loss * len(examples) / (len(actors) * actors[example.speaker])).backward()
            grad = torch.nn.utils.clip_grad_norm_(control.parameters(), 1., error_if_nonfinite=True)
            if not losses and not grad:
                raise ValueError("Conditional pitch loss produced no Talker text gradient")
            optimizer.step()
            losses.append([float(loss.detach()), float(pitch_loss), float(grad)])
            print(f"update {len(losses)}/{total} loss={losses[-1][0]:.6f} pitch={losses[-1][1]:.6f}", flush=True)
    checkpoint_path = root / "fit" / "text-control.safetensors"
    save_file({key: value.cpu() for key, value in control.state_dict().items()}, checkpoint_path)
    write_json(root / "fit" / "summary.json", {
        "scope": "Original cue-conditioned Talker text memory through a frozen, anchored E2 training mirror",
        "checkpoint_sha256": digest(checkpoint_path), "plan_sha256": args.plan_sha256,
        "training_scripts": len(examples), "training_words": sum(len(row.target) for row in examples),
        "actors": dict(actors), "updates": len(losses), "loss": losses,
        "peak_mib": torch.cuda.max_memory_reserved() / 1024**2,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("root", "audit", "model", "upstream"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("plan-sha256", "gpu"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--memory-mib", required=True, type=int)
    run(cli.parse_args())
