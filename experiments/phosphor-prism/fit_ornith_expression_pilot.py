"""Fit and compare a small Ornith expression adapter on weak transcript labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import torch

from probe_ornith_lora import encode, load_trainable
from training_suite.sophon_speech import MARKUP, POINT_TAGS, SPAN_TAGS, validate_speech_text

SYSTEM = (
    "You are a voice assistant. Reply naturally in the user's language and keep the reply concise. "
    "Use [laughter] or [cough] when appropriate and <strong>words</strong> for emphasis. "
    "Use an ordinary spoken reply for neutral or serious situations."
)
TAGS = POINT_TAGS | {f"<{tag}>" for tag in SPAN_TAGS}


def read_cohort(corpus, transcripts, split):
    observed = {}
    with (transcripts / f"{split}.jsonl").open() as file:
        for line in file:
            row = json.loads(line)
            observed[row["recording_group"]] = row
    groups = {}
    with (corpus / f"{split}.jsonl").open() as file:
        for line in file:
            row = json.loads(line)
            group = row["recording_group"]
            speech = observed.get(group)
            if speech is None or not speech["text"] or not row["speech_supervision_eligible"]:
                continue
            if speech["audio_sha256"] != row["audio"]["sha256"]:
                raise ValueError(f"transcript/audio mismatch: {group}")
            groups.setdefault(group, {"group": group, "transcript": speech["text"],
                                      "reference": row["messages"][-1]["content"],
                                      "tags": row["authored_tags"]})
    return list(groups.values())


@torch.inference_mode()
def evaluate(model, tokenizer, cohort, batches, output):
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Ornith tokenizer has no native turn terminator")
    counts = Counter()
    loss = 0.0
    with output.open("w") as file:
        for row, (batch, prompt) in zip(cohort, batches, strict=True):
            value = model(**batch).loss.item()
            loss += value
            tokens = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                    eos_token_id=eos, do_sample=False,
                                    max_new_tokens=72)[0, prompt.shape[1]:].tolist()
            completed = bool(tokens) and tokens[-1] == eos
            text = tokenizer.decode(tokens[:-1] if completed else tokens, skip_special_tokens=False).strip()
            tags = sorted(TAGS.intersection(MARKUP.findall(text)))
            speech_safe = bool(text) and completed
            try:
                validate_speech_text(text)
            except ValueError:
                speech_safe = False
            exact = speech_safe and tags == row["tags"]
            counts["speech_safe"] += speech_safe
            counts["exact_authored_tags"] += exact
            counts["marked_responses"] += bool(tags)
            counts["neutral_false_marks"] += bool(tags) and not row["tags"]
            file.write(json.dumps({"group": row["group"], "loss": value, "authored_tags": row["tags"],
                                   "generated": text, "generated_tags": tags,
                                   "speech_safe": speech_safe, "exact": exact}, ensure_ascii=False) + "\n")
            file.flush()
    return {"cases": len(cohort), "mean_reference_loss": loss / len(cohort), **counts}


def run(args):
    train = read_cohort(args.corpus, args.transcripts, "train")
    held_out = read_cohort(args.corpus, args.transcripts, "eval")
    if len(train) < args.steps or not held_out or {row["group"] for row in train} & {row["group"] for row in held_out}:
        raise ValueError("expected disjoint and sufficient recording groups")
    random.Random(20261205).shuffle(train)
    train = train[:args.steps]
    gpu, tokenizer, model, targets, trainable = load_trainable(args.snapshot)
    args.out.mkdir(mode=0o700)
    (args.out / "resident").touch()
    (args.out / "cohort.json").write_text(json.dumps({"train": [row["group"] for row in train],
                                                    "eval": [row["group"] for row in held_out]}, indent=2))
    model.eval()
    validation = [encode(tokenizer, row["transcript"], row["reference"], system=SYSTEM) for row in held_out]
    baseline = evaluate(model, tokenizer, held_out, validation, args.out / "baseline.jsonl")
    optimizer = torch.optim.AdamW(trainable.values(), lr=2e-4)
    with (args.out / "training.jsonl").open("w") as log:
        for step, row in enumerate(train, start=1):
            batch, _ = encode(tokenizer, row["transcript"], row["reference"], system=SYSTEM)
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0, error_if_nonfinite=True).item()
            optimizer.step()
            log.write(json.dumps({"step": step, "group": row["group"], "loss": loss.item(),
                                  "unclipped_gradient_norm": norm}) + "\n")
            log.flush()
    model.save_pretrained(args.out / "adapter")
    candidate = evaluate(model, tokenizer, held_out, validation, args.out / "candidate.jsonl")
    manifest = {split: hashlib.sha256((args.transcripts / f"{split}.jsonl").read_bytes()).hexdigest()
                for split in ("train", "eval")}
    report = {"scope": "text-only weak transcripts against authored expressive targets",
              "snapshot": str(args.snapshot), "gpu_uuid": gpu, "targets": targets,
              "steps": len(train), "training_rate": 2e-4, "transcripts_sha256": manifest,
              "baseline": baseline, "candidate": candidate}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--transcripts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=64)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    run(args)


if __name__ == "__main__":
    main()
