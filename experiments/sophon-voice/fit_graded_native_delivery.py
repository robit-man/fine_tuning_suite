"""Fit graded native Talker conditions on three paired word-level delivery targets."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from random import Random
import wave

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from capture_native_word_mels import load_audited_engine
from compare_native_expression import read_clocks
from fit_e2_reference_residual import differentiate_chunk
from fit_laugh_text_trajectory import log_pitch, predicted_frames
from fit_talker_code_targets import emit, native_windows
from fit_word_laugh_spectrum import interior
from native_hift_replay import preserve_phase_windows, render_with_excitation
from training_suite.evals.transcription import word_error_counts
from training_suite.training.sophon_voice.data import transcript_digest


class GradedConditions(nn.Module):
    """Share a low-rank basis across directions with separate light and strong targets."""

    def __init__(self, styles, width, rank=8, bound=.04):
        super().__init__()
        self.basis = nn.Parameter(torch.empty(rank, width))
        self.coefficients = nn.Parameter(torch.zeros(styles, 2, rank))
        self.bound = bound
        nn.init.normal_(self.basis, std=.5)

    def forward(self):
        return self.bound * (self.coefficients @ self.basis).tanh()


def targets_for(pair, capture, ctc, whisper):
    if not capture["waveform_sha256"] == ctc["hash"] == whisper["input_sha256"]:
        raise ValueError(f"Native word clocks measured different audio for {pair['id']}")
    text = pair["text"]
    lexical = words(text)
    timed = supported_words(text, ctc, whisper)
    by_word = defaultdict(list)
    for source in pair["sources"]:
        if (source["text_sha256"] != pair["text_sha256"] or source["style"] != pair["style"]
                or [take["requested_strength"] for take in source["takes"]] != [0., .5, 1.]):
            raise ValueError("Incompatible triplet in the registered script and direction")
        for target in source["word_targets"]:
            index = target["index"]
            if lexical[index] != target["word"]:
                raise ValueError("Triplet word index changed")
            if index in timed:
                by_word[index].append((source["weight"], target))
    result = []
    for index, mixture in sorted(by_word.items()):
        intervals = timed[index]
        durations = np.array([intervals["ctc"]["end_s"] - intervals["ctc"]["start_s"],
                              intervals["whisper"][1] - intervals["whisper"][0]])
        values, weights = [], []
        for weight, target in mixture:
            shifts = np.array([target["duration_change_ms"][clock][1:] for clock in ("ctc", "whisper")])
            ratios = (durations[:, None] + shifts / 1000.) / durations[:, None]
            rate = -np.log(np.clip(ratios, .5, 2.)).mean(axis=0)
            values.append([target["pitch_change_st"][1:], target["periodicity_change_db"][1:], rate])
            weights.append(weight)
        result.append({"index": index, "word": lexical[index], "native": intervals,
                       "targets": np.average(values, axis=0, weights=weights).T.tolist()})
    return result


def periodicity(waveform, sample_indices, lags):
    reference = waveform[sample_indices]
    alternate = waveform[sample_indices - lags[:, None]]
    reference = reference - reference.mean(dim=-1, keepdim=True)
    alternate = alternate - alternate.mean(dim=-1, keepdim=True)
    product = (reference * alternate).sum(dim=-1)
    norms = (reference.square().sum(dim=-1) * alternate.square().sum(dim=-1)).clamp_min(1e-12).sqrt()
    correlation = (product / norms).clamp(.02, .98)
    return 10. * torch.log10(correlation / (1. - correlation))


@dataclass
class Example:
    identifier: str
    style: str
    frames: torch.Tensor
    memory: torch.Tensor
    voice: torch.Tensor | None
    clock: dict
    stock: tuple
    code_reference: torch.Tensor
    mels: list
    streams: list
    hift_windows: list
    word_mel: torch.Tensor
    word_talker: torch.Tensor
    centers: torch.Tensor
    samples: torch.Tensor
    lags: torch.Tensor
    targets: torch.Tensor
    base: torch.Tensor
    onsets: tuple | None = None
    word_indices: tuple[int, ...] = ()


def expected_rate(advance):
    values = torch.arange(advance.shape[-1], dtype=advance.dtype, device=advance.device)
    return (advance.softmax(-1) @ values).clamp_min(.05).log()


@torch.no_grad()
def prepare(root, engine, core, pair, row, observation, targets, *, measure_onsets=False):
    identifier = row["id"]
    stored = root / "capture" / f"{identifier}.safetensors"
    mel_file = root / "mels" / f"{identifier}.npy"
    wav_file = root / "capture" / f"{identifier}.wav"
    if (digest(stored) != row["latent_sha256"] or digest(mel_file) != observation["mel_sha256"]
            or digest(wav_file) != row["waveform_sha256"]):
        raise ValueError(f"Changed native acoustic input for {identifier}")
    data = load_file(stored, device="cuda")
    frames, memory, voice = data["frames"], data["text_memory"], data.get("text_condition")
    clock = row["text_alignment"]
    if (len(clock["pre_step_cursors"]) != len(frames)
            or len(memory) != clock["text_context_length"] + len(clock["token_ids"])
            or tuple(map(tuple, row["native_adapter_plans"])) != tuple(native_windows(len(frames), core.m2.ad.la))):
        raise ValueError("Registered Talker text, frames or adapter windows disagree")
    mel = torch.from_numpy(np.load(mel_file, allow_pickle=False)).cuda()[None]
    count = row["replay_samples"] // 960
    if mel.shape[-1] != count * 2 or len(frames) < 2:
        raise ValueError("Native frames and original PCM use different clocks")
    with wave.open(str(wav_file), "rb") as wav:
        expected = wav.readframes(wav.getnframes())
    hift_windows, waveform = preserve_phase_windows(engine, core.hift, mel, observation["vocoder_batches"], expected)
    logits, mu, _ = emit(core.m2, frames, count)
    if mu.shape[-1] != mel.shape[-1]:
        raise ValueError("Differentiable E2 input does not share the original clock")
    f0, pitch = log_pitch(core.hift, mel)
    code_slots = torch.arange(len(frames) * 4, device="cuda")
    source_frames = (code_slots[code_slots % 26 != 25][:count] // 4).repeat_interleave(2)
    masks, frame_masks, centers, lags, gold = [], [], [], [], []
    starts, word_indices = [], []
    for item in targets:
        original = torch.from_numpy(interior(item["native"], mel.shape[-1])).cuda()
        voiced = original & (f0 >= 55.)
        indices = voiced.nonzero().flatten()
        if len(indices) < 2:
            continue
        point = indices[len(indices) // 2]
        masks.append(voiced.float() / len(indices))
        frame_mask = torch.bincount(source_frames[original], minlength=len(frames)).float()
        frame_masks.append(frame_mask / frame_mask.sum())
        centers.append(point * 480 + 240)
        lags.append((24000. / f0[point]).round().clamp(1, 436).long())
        gold.append(item["targets"])
        word_indices.append(item["index"])
        if measure_onsets and "ctc" in item["native"]:
            span = item["native"]["ctc"]
            lower = max(1, round(24000 * (span["start_s"] - .030)))
            upper = min(waveform.numel(), round(24000 * min(span["start_s"] + .075, span["end_s"])))
            if upper - lower >= 240:
                starts.append((lower, upper))
    if not masks:
        return None
    masks, frame_masks = torch.stack(masks), torch.stack(frame_masks)
    samples = torch.stack(centers)[:, None] + torch.arange(-360, 360, device="cuda")
    samples = samples.clamp(436, waveform.numel() - 1)
    lags = torch.stack(lags)
    active = masks.any(dim=0)
    differentiable = active.clone()
    for lower, upper in starts:
        differentiable[(lower - 1) // 480:(upper - 1) // 480 + 1] = True
    stream = engine.Render(core, "en").v2
    stream.use_graph = False
    mels = list(mel.split(stream.ch, dim=-1))
    streams = []
    eager = getattr(stream, "gen0_kvc", stream.gen)
    for index, chunk in enumerate(mu[None].split(stream.ch, dim=-1)):
        start = index * stream.ch
        if differentiable[max(0, start - 4):start + chunk.shape[-1] + 4].any():
            saved = copy(stream)
            saved.chunks = list(stream.chunks)
            expected_mel = differentiate_chunk(saved, chunk, recompute=False)
            streams.append((index, saved, expected_mel))
            torch.testing.assert_close(eager(chunk), expected_mel, rtol=1e-4, atol=1e-5)
        else:
            eager(chunk)
    stock = predicted_frames(engine, core, frames, memory, clock, voice, training=False)
    baseline_waveform = render_with_excitation(core.hift, mel, hift_windows)
    base = torch.stack((masks @ pitch, periodicity(baseline_waveform, samples, lags),
                        frame_masks @ expected_rate(stock[1][:len(frames)])), dim=-1)
    onsets = None
    if starts:
        native_steps = baseline_waveform.float().diff().abs()
        peaks = torch.stack([native_steps[lower - 1:upper - 1].amax() for lower, upper in starts])
        onsets = starts, peaks
    return Example(pair.get("id", identifier), pair["style"], frames, memory, voice, clock, stock, logits.log_softmax(-1),
                   mels, streams, hift_windows, masks, frame_masks, active, samples, lags,
                   torch.as_tensor(gold, device="cuda"), base, onsets, tuple(word_indices))


def objective(engine, core, example, condition, grade):
    voice = condition if example.voice is None else example.voice + condition
    predicted, advance, stop = predicted_frames(
        engine, core, example.frames, example.memory, example.clock, voice, training=True
    )
    native_frames, native_advance, native_stop = example.stock
    logits, mu, _ = emit(core.m2, example.frames + (predicted - native_frames), len(example.code_reference))
    lexical = F.kl_div(logits.log_softmax(-1), example.code_reference, reduction="batchmean", log_target=True)
    blocks = list(example.mels)
    for index, stream, eager_stock in example.streams:
        start = index * stream.ch
        chunk = mu[None, :, start:start + blocks[index].shape[-1]]
        blocks[index] = blocks[index] + (differentiate_chunk(stream, chunk, recompute=True) - eager_stock)
    mel = torch.cat(blocks, dim=-1)
    _, pitch = log_pitch(core.hift, mel)
    audio = render_with_excitation(core.hift, mel, example.hift_windows, recompute=True)
    rate = expected_rate(advance[:len(example.frames)])
    measurement = torch.stack((example.word_mel @ pitch, periodicity(audio, example.samples, example.lags),
                               example.word_talker @ rate), dim=-1)
    shift = measurement - example.base
    scale = shift.new_tensor([3., 6., .4])
    errors = F.smooth_l1_loss(shift / scale, example.targets[:, grade] / scale, reduction="none").mean(0)
    baseline = torch.cat(example.mels, dim=-1)
    stability = F.smooth_l1_loss(mel[..., ~example.centers], baseline[..., ~example.centers])
    timing = F.smooth_l1_loss(advance, native_advance) + F.smooth_l1_loss(stop, native_stop)
    return errors.mean() + lexical + .3 * stability + .1 * timing, errors.detach()


def validate_case_splits(cases):
    transcripts = {}
    directions = set()
    for case in cases:
        key = transcript_digest(case["text"])
        native_id = case.get("native_id", case["id"])
        split = case["split"]
        direction = (key, case["style"])
        if (split not in ("train", "dev")
                or transcripts.setdefault(key, (native_id, split)) != (native_id, split)
                or direction in directions):
            raise ValueError("Keep each script on one capture and split, with distinct delivery directions")
        directions.add(direction)
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Graded case IDs must be unique across sources")


def load_training_data(root, registration_sha256, mels_sha256):
    plan = read_pinned(root / "registration.json", registration_sha256)
    observed = read_pinned(root / "mels/summary.json", mels_sha256)
    capture = read_pinned(root / "capture/summary.json", observed["capture_summary_sha256"])
    identity = read_pinned(root / "capture/source.json", observed["capture_source_sha256"])
    native = {row["id"]: row for row in capture["rows"]}
    mels = {row["id"]: row for row in observed["rows"]}
    cases = plan["rows"]
    case_native_ids = {row.get("native_id", row["id"]) for row in cases}
    uses_shared_anchors = any("native_id" in row for row in cases)
    if (native.keys() != mels.keys() or not case_native_ids <= native.keys()
            or (not uses_shared_anchors and case_native_ids != native.keys())):
        raise ValueError("The registered cases must be backed by the native captures and mels")
    ctc, whisper = read_clocks(root / "clock", native)
    inputs, aligned = [], []
    for row in cases:
        identifier = row.get("native_id", row["id"])
        original, mel = native[identifier], mels[identifier]
        if (original["tagged_text"] != row["text"]
                or original["waveform_sha256"] != mel["waveform_sha256"]
                or any(source.get("native_latent_sha256", original["latent_sha256"]) != original["latent_sha256"]
                       for source in row["sources"])):
            raise ValueError(f"The registered case changed native audio, wording or latents for {row['id']}")
        targets = targets_for(row, original, ctc[identifier], whisper[identifier])
        inputs.append((root, row, original, mel, targets))
        aligned.append({
            "id": row["id"], "split": row["split"], "style": row["style"], "words": targets,
            "stock_word_edits": [word_error_counts(row["text"], text)[0] for text in
                                 (ctc[identifier]["decoded"], whisper[identifier]["transcript"])],
        })
    return plan, identity, inputs, aligned


def run(args):
    root = args.root
    plan, identity, inputs, aligned = load_training_data(root, args.registration_sha256, args.mels_sha256)
    extra_evidence = {}
    if args.additional:
        extra_root, registration_sha, mels_sha = args.additional
        extra_root = Path(extra_root)
        _, extra_identity, more_inputs, more_aligned = load_training_data(extra_root, registration_sha, mels_sha)
        for key in ("voice_sha256", "audit_sha256", "upstream_commit", "weight_storage"):
            if identity.get(key) != extra_identity.get(key):
                raise ValueError("All graded sources must use the same audited Talker and conditioning voice")
        inputs.extend(more_inputs)
        aligned.extend(more_aligned)
        extra_evidence = {
            "additional_registration_sha256": registration_sha,
            "additional_mels_sha256": mels_sha,
            "additional_clock_evidence_sha256": digest(extra_root / "clock/clock-evidence.sha256"),
        }
    validate_case_splits([pair for _, pair, _, _, _ in inputs])
    args.out.mkdir(mode=0o700)
    write_json(args.out / "aligned.json", {
        "registration_sha256": args.registration_sha256, "mels_sha256": args.mels_sha256,
        "clock_evidence_sha256": digest(root / "clock/clock-evidence.sha256"),
        **extra_evidence,
        "rows": aligned,
    })
    engine, core = load_audited_engine(args, identity)
    core.hift.f0_predictor.to(torch.float64)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    examples = []
    training_total = sum(pair["split"] == "train" for _, pair, _, _, _ in inputs)
    prepared_count = 0
    for index, (source, pair, original, mel, targets) in enumerate(inputs):
        if pair["split"] != "train":
            continue
        torch.manual_seed(identity["seed"] + index)
        prepared = prepare(source, engine, core, pair, original, mel, targets)
        if prepared is not None:
            examples.append(prepared)
        prepared_count += 1
        print(f"prepare {prepared_count}/{training_total} {pair['id']} words={0 if prepared is None else len(prepared.targets)}",
              flush=True)
    counts = Counter(row.style for row in examples)
    if not counts:
        raise ValueError("No dual-clock words have native voiced support")
    styles = sorted(counts)
    scale = {style: np.sqrt(len(examples) / (len(styles) * count)) for style, count in counts.items()}
    torch.manual_seed(plan["seed"])
    controls = GradedConditions(len(styles), core.m.bos.numel()).cuda()
    optimizer = torch.optim.AdamW(controls.parameters(), lr=.006, foreach=False)
    schedule = Random(plan["seed"]).sample(examples, len(examples))
    total = 2 * len(schedule)
    losses = []
    for epoch in range(2):
        for index, example in enumerate(schedule):
            optimizer.zero_grad(set_to_none=True)
            grade = (index + epoch) % 2
            condition = controls()[styles.index(example.style), grade]
            loss, errors = objective(engine, core, example, condition, grade)
            (loss * scale[example.style]).backward()
            grad = torch.nn.utils.clip_grad_norm_(controls.parameters(), 1., error_if_nonfinite=True)
            if not losses and not grad:
                raise ValueError("The native objective produced no gradient for the delivery condition")
            optimizer.step()
            losses.append({"id": example.identifier, "grade": [.5, 1.][grade], "loss": float(loss.detach()),
                           "axes": errors.tolist(), "gradient": float(grad)})
            print(f"update {len(losses)}/{total} {example.identifier} grade={grade} loss={float(loss.detach()):.6f}",
                  flush=True)
    weights = args.out / "conditions.safetensors"
    save_file({"global_condition": controls().detach().cpu().contiguous()}, weights)
    write_json(args.out / "summary.json", {
        "scope": "Original Talker with fixed history, E2 and HiFT word-level training surrogates",
        "checkpoint_sha256": digest(weights), "registration_sha256": args.registration_sha256,
        "mels_sha256": args.mels_sha256, "aligned_sha256": digest(args.out / "aligned.json"),
        **extra_evidence,
        "styles": styles, "scripts": dict(counts), "updates": losses,
        "eligible_scripts": len(examples), "voiced_words": sum(len(row.targets) for row in examples),
        "peak_mib": torch.cuda.max_memory_reserved() / 1024**2,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("root", "audit", "model", "upstream", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("registration-sha256", "mels-sha256", "gpu"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--memory-mib", required=True, type=int)
    cli.add_argument("--additional", nargs=3, metavar=("ROOT", "REGISTRATION_SHA256", "MELS_SHA256"))
    run(cli.parse_args())
