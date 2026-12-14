"""Probe lexical decodability of three representations on the same native frame clock."""

import argparse
from collections import Counter
from pathlib import Path
import os

import torch
from torch import nn
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_whisper_phone_aligned_mels import read_manifest
from fit_whisper_same_take import input_rows
from training_suite.evals.transcription import word_error_counts


ALPHABET = "_ abcdefghijklmnopqrstuvwxyz'"
STEPS = 160
BATCH_SIZE = 6
REPRESENTATIONS = {"conditioning": "native", "decoded_mel": "stock", "measured_mel": "measured"}


class CausalReadout(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean", mean[None, :, None])
        self.register_buffer("scale", scale[None, :, None])
        self.near = nn.Conv1d(mean.numel(), 48, 5)
        self.history = nn.Conv1d(48, 48, 5, dilation=3)
        self.characters = nn.Conv1d(48, len(ALPHABET), 1)

    def forward(self, mel):
        normalized = ((mel - self.mean) / self.scale).clamp(-5., 5.)
        local = F.silu(self.near(F.pad(normalized, (4, 0), mode="replicate")))
        history = F.silu(self.history(F.pad(local, (12, 0), mode="replicate")))
        return self.characters(local + history).permute(2, 0, 1).log_softmax(-1)


def source_texts(args):
    short = read_manifest(args.root / "rendered.json", args.root / "render-evidence.sha256")
    scripts = {row["id"]: row["text"] for row in short["rows"] if row["style"] == "whisper"}
    pins = read_pinned(args.extended / "inputs.json", digest(args.extended / "inputs.json"))
    for path in args.ears:
        bank = read_pinned(path, pins[str(path)])
        if bank["split"] != "train":
            raise ValueError("Lexical probe must use only the frozen fitting corpus")
        scripts.update({f'{item["id"]}-whisper': item["text"] for item in bank["rows"]})
    return {key: " ".join(words(text)) for key, text in scripts.items()}


def prepare(rows, scripts):
    if len(rows) != len(scripts) or {row.key for row in rows} != set(scripts):
        raise ValueError("Probes require every whispered fitting take exactly once")
    target = {}
    for row in rows:
        chars = [ALPHABET.index(char) for char in scripts[row.key]]
        if not chars or len(chars) + sum(a == b for a, b in zip(chars[:-1], chars[1:], strict=True)) > row.stock.shape[-1]:
            raise ValueError(f"Reference exceeds the original CTC frame clock for {row.key}")
        target[row.key] = torch.tensor(chars, dtype=torch.long)
    return target


def fit(rows, targets, attr, seed):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    signals = {row.key: getattr(row, attr) for row in rows}
    frames = torch.cat(list(signals.values()), dim=-1)
    readout = CausalReadout(frames.mean(-1), frames.std(-1).clamp_min(.1))
    shares = Counter(row.actor for row in rows)
    weights = torch.tensor([shares[row.actor] ** -.5 for row in rows])
    optimizer = torch.optim.AdamW(readout.parameters(), lr=.002)
    for step in range(STEPS):
        selected = torch.multinomial(weights, BATCH_SIZE, replacement=True, generator=generator)
        keys = [rows[index].key for index in selected]
        mel = [signals[key] for key in keys]
        text = [targets[key] for key in keys]
        lengths = [item.shape[-1] for item in mel]
        longest = max(lengths)
        batch = torch.stack([F.pad(item, (0, longest - length))
                             for item, length in zip(mel, lengths, strict=True)])
        logits = readout(batch)
        loss = F.ctc_loss(logits, torch.cat(text), lengths, [item.numel() for item in text])
        if not loss.isfinite():
            raise ValueError(f"Nonfinite lexical readout objective for {attr} at update {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 40 == 0:
            print(f"Lexical probe updates {step + 1}/{STEPS} {attr} {float(loss.detach()):.5f}", flush=True)
    return readout.eval()


@torch.no_grad()
def score(model, held, targets, scripts, attr):
    result = {}
    for row in held:
        mel = getattr(row, attr)
        logits = model(mel[None])
        cut = mel.shape[-1] // 2
        torch.testing.assert_close(model(mel[None, ..., :cut]), logits[:cut], atol=4e-6, rtol=1e-5)
        decoded = "".join(ALPHABET[index] for index in logits.argmax(-1).flatten().unique_consecutive() if index)
        errors, denominator = word_error_counts(scripts[row.key], decoded)
        tokens = targets[row.key]
        loss = F.ctc_loss(logits, tokens, (len(logits),), (len(tokens),))
        result[row.key] = {"edits": errors, "words": denominator, "decoded": decoded, "ctc_loss": float(loss)}
    return result


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Lexical readouts are scoped to CPU")
    torch.set_num_threads(args.threads)
    seed, takes = input_rows(args.root, args.extended, args.ears)
    rows = [item for item in takes if item.role == "whisper"]
    scripts = source_texts(args)
    targets = prepare(rows, scripts)
    previous = read_manifest(args.prior / "fit/fit.json", args.prior / "fit-evidence.sha256")
    folds = {}
    for actor, reference in sorted(previous["folds"].items()):
        held = [row for row in rows if row.actor == actor]
        reserved = {row.script for row in held}
        fitting = [row for row in rows if row.actor != actor and row.script not in reserved]
        if ({row.key for row in held} != {item["id"] for item in reference["held"]}
                or {row.key for row in fitting} != set(reference["training"])):
            raise ValueError(f"Reader or transcript split changed for {actor}")
        arms = {}
        for name, attr in REPRESENTATIONS.items():
            model = fit(fitting, targets, attr, seed)
            arms[name] = score(model, held, targets, scripts, attr)
        folds[actor] = {"training": [row.key for row in fitting], "held": [row.key for row in held], "arms": arms}
        print(f"Lexical probe folds {len(folds)}/6", flush=True)
    summary = {}
    for name in REPRESENTATIONS:
        measured = [row for fold in folds.values() for row in fold["arms"][name].values()]
        summary[name] = {"words": sum(row["words"] for row in measured), "edits": sum(row["edits"] for row in measured),
                         "mean_ctc_loss": sum(row["ctc_loss"] for row in measured) / len(measured)}
    write_json(args.out, {"scope": "Fixed-capacity causal diagnostic on identical 20 ms frame clocks",
                          "takes": len(rows), "steps_per_fold_and_representation": STEPS,
                          "prior_sha256": digest(args.prior / "fit/fit.json"), "folds": folds, "summary": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "extended", "prior", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ears", nargs=2, required=True, type=Path)
    parser.add_argument("--threads", default=4, type=int)
    run(parser.parse_args())
