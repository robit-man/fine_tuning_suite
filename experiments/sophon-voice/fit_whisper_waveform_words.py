"""Fit a shared causal whisper correction through original HiFT and a CTC word loss."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
import re

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F
from torchaudio.functional import resample
from transformers import AutoModelForCTC, AutoProcessor

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_pause_phones import convolution_clock
from compare_native_vocoder_energy import load_model, vocode
from fit_paired_whisper_mel import HOP_SECONDS, verified_file
from fit_whisper_frame_level import FrameLevel
from fit_whisper_phone_aligned_mels import read_manifest
from fit_whisper_same_take import SameTakeResidual, Take, center, input_rows
from training_suite.evals.transcription import word_error_rate


UPDATES = 48
LEVEL_BOUND = .18
SHAPE_BOUND = .3


def count_reference_words(text):
    return len(re.findall(r"\w+", text.casefold()))


@dataclass
class Window:
    take: Take
    start: int
    stop: int
    first: int
    last: int
    text: str
    tokens: tuple
    seed: int


class WordResidual(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.context = nn.Conv1d(mean.numel(), 24, 5)
        self.shape = nn.Conv1d(24, mean.numel(), 1)
        self.level = nn.Conv1d(24, 1, 1)
        for layer in (self.shape, self.level):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, mel, strength=1.):
        if strength == 0:
            return mel
        x = ((mel - self.mean) / self.scale).clamp(-5, 5)
        hidden = F.silu(self.context(F.pad(x, (4, 0), mode="replicate")))
        shape = center(self.shape(hidden).tanh()) * SHAPE_BOUND
        level = self.level(hidden).tanh() * LEVEL_BOUND
        return mel + strength * (shape + level)


class AcousticPath:
    def __init__(self, registration, aligner, aligner_hash):
        assets = registration["assets"]
        audit = read_pinned(Path(assets["audit"]["path"]), assets["audit"]["sha256"])
        self.hift, self.excitation_state = load_model(
            Path(assets["upstream"]), audit, Path(assets["model"]) / "e2/hift.safetensors", registration["seed"]
        )
        manifest = read_pinned(aligner / "aligner.json", aligner_hash)
        model_dir = aligner / "wav2vec2"
        for proof in manifest["files"]:
            model_file = model_dir / proof["path"]
            if model_file.stat().st_size != proof["size"] or digest(model_file) != proof["sha256"]:
                raise ValueError("Pinned CTC model file changed")
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        self.ctc = AutoModelForCTC.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True, trust_remote_code=False
        ).eval().requires_grad_(False)
        self.blank = self.ctc.config.pad_token_id
        self.rate = self.processor.feature_extractor.sampling_rate
        self.stride, self.field = convolution_clock(self.ctc.config.conv_kernel, self.ctc.config.conv_stride)

    def render(self, mel, seed):
        torch.manual_seed(seed)
        return vocode(self.hift, self.excitation_state, mel)

    def decode(self, mel, excitation):
        return self.hift.decode(x=mel[None], s=excitation, finalize=True).squeeze(0)

    def logits(self, signal, window):
        audio = resample(signal, 24000, self.rate)
        if self.processor.feature_extractor.do_normalize:
            audio = (audio - audio.mean()) / (audio.var(correction=0) + 1e-7).sqrt()
        emissions = self.ctc(audio[None]).logits[0]
        return emissions[window.first:window.last]

    def loss(self, logits, window):
        target = torch.tensor(window.tokens).view(1, -1)
        return F.ctc_loss(logits.log_softmax(-1)[:, None], target, (len(logits),), (target.numel(),),
                          blank=self.blank, reduction="sum") / target.numel()


def window_geometry(take, marks, acoustic, seed):
    options = []
    for index, first in enumerate(marks):
        for run in (marks[index:index + 2], [first]):
            end = run[-1]
            if end["word_index"] != first["word_index"] + len(run) - 1:
                continue
            start_s = first["directed"]["start_s"]
            end_s = end["directed"]["end_s"]
            if not .18 <= end_s - start_s <= .95:
                continue
            text = " ".join(word["word"] for word in run)
            tokens = tuple(acoustic.processor.tokenizer(text.upper(), add_special_tokens=False).input_ids)
            if not tokens or any(x in (acoustic.blank, acoustic.processor.tokenizer.unk_token_id) for x in tokens):
                continue
            left = max(0, math.floor((start_s - .07) / HOP_SECONDS))
            right = min(take.stock.shape[-1], math.ceil((end_s + .07) / HOP_SECONDS))
            input_samples = (right - left) * round(HOP_SECONDS * acoustic.rate)
            frame_limit = (input_samples - acoustic.field) // acoustic.stride + 1
            offset = (acoustic.field - 1) / 2
            first_frame = max(0, math.ceil(((start_s - left * HOP_SECONDS - .025) * acoustic.rate
                                            - offset) / acoustic.stride))
            last_frame = min(frame_limit, math.ceil(((end_s - left * HOP_SECONDS + .025) * acoustic.rate
                                                       - offset) / acoustic.stride))
            required = len(tokens) + sum(a == b for a, b in zip(tokens[:-1], tokens[1:], strict=True))
            if last_frame - first_frame < required + 1:
                continue
            options.append(Window(take, left, right, first_frame, last_frame, text, tokens, seed))
    if not options:
        return None
    return min(options, key=lambda window: sha256(f"{take.key}/{window.start}/{window.text}".encode()).digest())


def anchors(root, longer, ears):
    paired = read_manifest(root / "e2-learning/manifest.json", root / "e2-learning/evidence.sha256")
    marks = {f"{row['id']}-whisper": row["word_anchors"] for row in paired["pairs"]}
    pin = read_pinned(longer / "inputs.json", digest(longer / "inputs.json"))
    for path in ears:
        data = read_pinned(path, pin[str(path)])
        marks.update({f"{row['id']}-whisper": row["word_anchors"] for row in data["rows"]})
    return marks


def initialize_heads(shape_dir, level_dir, shapes, levels, actor):
    first = shapes["folds"][actor]["diagnostic_weights"]["mel_only"]
    values = load_file(verified_file(shape_dir, first["file"], first["sha256"]))
    shape = SameTakeResidual(values["average"], values["scale"], values["prior"], values["limit"])
    shape.load_state_dict(values, strict=True)
    second = levels["folds"][actor]["weights"]["mel"]
    values = load_file(verified_file(level_dir, second["file"], second["sha256"]))
    level = FrameLevel(values["average"], values["scale"], values["limit"])
    level.load_state_dict(values, strict=True)
    return shape.eval(), level.eval()


@torch.no_grad()
def combined(window, heads):
    stock = window.take.stock[None]
    shape, level = heads
    native = shape(stock, None, 1.) + (level(stock, None, 1.) - stock)
    return stock[0, :, window.start:window.stop].contiguous(), native[0, :, window.start:window.stop].contiguous()


def fit(acoustic, training, heads, seed):
    torch.manual_seed(seed)
    random = torch.Generator().manual_seed(seed)
    originals = [combined(window, heads)[1] for window in training]
    sample = torch.cat(originals, dim=-1)
    model = WordResidual(sample.mean(1)[None, :, None], sample.std(1).clamp_min(.1)[None, :, None])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015)
    counts = Counter(row.take.actor for row in training)
    weights = torch.tensor([counts[row.take.actor] ** -.5 for row in training])
    for step in range(UPDATES):
        index = int(torch.multinomial(weights, 1, generator=random))
        row, original = training[index], originals[index]
        corrected = model(original[None])[0]
        with torch.no_grad():
            fixed_audio, excitation = acoustic.render(corrected, row.seed)
        decoded = acoustic.decode(corrected, excitation)
        torch.testing.assert_close(decoded.detach(), fixed_audio, atol=0, rtol=0)
        logits = acoustic.logits(decoded, row)
        delta = corrected - original
        score = acoustic.loss(logits, row) + .1 * delta.square().mean() + .03 * delta.diff().abs().mean()
        optimizer.zero_grad()
        score.backward()
        if not score.isfinite() or any(param.grad is None or not param.grad.isfinite().all()
                                       for param in model.parameters()):
            raise ValueError(f"Invalid direct speech gradient for {row.take.key}")
        optimizer.step()
        if (step + 1) % 12 == 0:
            print(f"Direct word updates {step + 1}/{UPDATES}", flush=True)
    return model.eval()


@torch.no_grad()
def evaluate(acoustic, model, held, heads):
    results = []
    for row in held:
        stock, previous = combined(row, heads)
        count = count_reference_words(row.text)
        assert model(previous[None], 0.).data_ptr() == previous.data_ptr()
        candidate = model(previous[None])[0]
        cut = previous.shape[-1] // 2
        torch.testing.assert_close(model(previous[None, :, :cut])[0], candidate[..., :cut], atol=2e-6, rtol=1e-5)
        arms = {}
        for name, mel in (("stock", stock), ("combined", previous), ("word_loss", candidate)):
            # Each held window uses its own original excitation rather than the backward-pass approximation.
            audio, _ = acoustic.render(mel, row.seed)
            logits = acoustic.logits(audio, row)
            words = acoustic.processor.tokenizer.decode(logits.argmax(-1).tolist()).strip()
            arms[name] = {"loss": float(acoustic.loss(logits, row)), "decoded": words,
                          "edits": round(count * word_error_rate(row.text, words))}
        results.append({"id": row.take.key, "registered_text": row.text, "words": count, "arms": arms})
    return results


def run(args):
    torch.set_num_threads(2)
    seed, takes = input_rows(args.root, args.extended, args.ears)
    rendered = read_manifest(args.root / "rendered.json", args.root / "render-evidence.sha256")
    registration = read_pinned(args.root / "registration.json", rendered["registration_sha256"])
    shapes = read_manifest(args.shape / "fit/fit.json", args.shape / "fit-evidence.sha256")
    levels = read_manifest(args.level / "fit/fit.json", args.level / "evidence.sha256")
    marks = anchors(args.root, args.extended, args.ears)
    acoustic = AcousticPath(registration, args.aligner, args.aligner_sha256)
    whispers = [take for take in takes if take.role == "whisper"]
    candidates = [window_geometry(take, marks[take.key], acoustic, seed + index)
                  for index, take in enumerate(whispers)]
    windows = [row for row in candidates if row is not None]
    unrepresented = [row.key for row, window in zip(whispers, candidates, strict=True) if window is None]
    args.out.mkdir(mode=0o700)
    folds = {}
    for actor in sorted({row.actor for row in whispers}):
        held = [row for row in windows if row.take.actor == actor]
        scripts = {row.script for row in whispers if row.actor == actor}
        train = [row for row in windows if row.take.actor != actor and row.take.script not in scripts]
        if not train or not held:
            raise ValueError(f"Coverage gap in original speech word windows for {actor}")
        held_ids = {row.take.key for row in held}
        if not held_ids <= set(shapes["folds"][actor]["held_takes"]) or not held_ids <= set(levels["folds"][actor]["held_takes"]):
            raise ValueError("The original shape and level controls do not hold out the same actor")
        heads = initialize_heads(args.shape / "fit", args.level / "fit", shapes, levels, actor)
        model = fit(acoustic, train, heads, seed)
        rows = evaluate(acoustic, model, held, heads)
        stats = {arm: {"mean_loss": sum(row["arms"][arm]["loss"] for row in rows) / len(rows),
                       "edits": sum(row["arms"][arm]["edits"] for row in rows)}
                 for arm in ("stock", "combined", "word_loss")}
        field = args.out / f"{actor}-transcript.safetensors"
        save_file(model.state_dict(), field, metadata={"scope": "reader-disjoint direct word-loss diagnostic"})
        folds[actor] = {"trained": [row.take.key for row in train], "held": rows, "statistics": stats,
                        "words": sum(row["words"] for row in rows), "weights": {"file": field.name, "sha256": digest(field)},
                        "loss_improved": stats["word_loss"]["mean_loss"] < stats["combined"]["mean_loss"]}
        print(f"Direct word fitting folds {len(folds)}/6", flush=True)
    write_json(args.out / "fit.json", {
        "scope": "Reader-disjoint fixed-excitation training with fresh-excitation crop validation",
        "steps_per_fold": UPDATES, "takes": len(whispers), "window_count": len(windows),
        "rejected_windows": unrepresented, "folds": folds,
        "aligner_sha256": args.aligner_sha256,
        "shape_fit_sha256": digest(args.shape / "fit/fit.json"),
        "level_fit_sha256": digest(args.level / "fit/fit.json"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "extended", "shape", "level", "aligner", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--aligner-sha256", required=True)
    parser.add_argument("--ears", type=Path, required=True, nargs=2)
    run(parser.parse_args())
