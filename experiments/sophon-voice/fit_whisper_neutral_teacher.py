"""Distill generated neutral guidance into a causal correction for the original Talker."""

import argparse
from collections import Counter
from dataclasses import replace
import os
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from compare_whisper_code_path import warp, warp_grid
from fit_paired_whisper_mel import verified_file
from fit_whisper_dual_recognizer import load_aligned
from fit_whisper_native_state import NativeStateResidual
from fit_whisper_phone_aligned_mels import read_manifest
from fit_whisper_same_take import batch, input_rows
from fit_whisper_waveform_words import anchors
from replay_generated_whisper_guidance import MIN_COVERAGE, STRENGTH


STEPS = 240
BATCH_SIZE = 8


def donor_library(directory):
    indexed = read_manifest(directory / "native/summary.json", directory / "capture-evidence.sha256")
    mels = read_manifest(directory / "mels.json", directory / "mel-evidence.sha256")
    if mels["generated_capture_sha256"] != digest(directory / "native/summary.json"):
        raise ValueError("Donor mel receipt must replay the exact registered neutral generation")
    ctc = read_manifest(directory / "generated-ctc/summary.json", directory / "clock-evidence.sha256")
    whisper = read_manifest(directory / "generated-whisper.json", directory / "clock-evidence.sha256")
    source = {row["id"]: row for row in indexed["rows"]}
    features = {row["id"]: row for row in mels["rows"]}
    confidence = {row["parent"]: row for row in ctc["rows"]}
    timings = {row["id"]: row for row in whisper["rows"]}
    if not indexed["completed"] == indexed["planned"] == indexed["replay_exact"] == len(source):
        raise ValueError("Donor generation must reproduce every registered text")
    if not source.keys() == features.keys() == confidence.keys() == timings.keys():
        raise ValueError("Capture, mel and both donor recognition rosters must agree")
    result = {}
    for key, utterance in source.items():
        mel, left, right = features[key], confidence[key], timings[key]
        if not utterance["waveform_sha256"] == mel["waveform_sha256"] == left["hash"] == right["input_sha256"]:
            raise ValueError(f"Incompatible donor signal for {key}")
        text = utterance["tagged_text"]
        path = verified_file(directory, mel["file"], mel["sha256"])
        tensor = load_file(path)["mel"].float()
        if tensor.ndim != 2 or tensor.shape[-1] != mel["frames"] or not tensor.isfinite().all():
            raise ValueError(f"Invalid donor mel for {key}")
        result[key] = (text, tensor, supported_words(text, left, right))
    return result, mels["voice_sha256"]


def make_targets(args, takes):
    manifest = read_manifest(args.library / "registration.json", args.library / "capture-evidence.sha256")
    original_capture = args.original / "native/summary.json"
    previous, voice = donor_library(args.original)
    library, new_voice = donor_library(args.library)
    if (manifest["prior_generation_sha256"] != digest(original_capture) or voice != new_voice
            or len(previous) != manifest["original_donor_count"] or len(library) != manifest["new_donor_count"]):
        raise ValueError("The original and additional donor inventories must agree with their registration")
    decision = read_manifest(args.teacher / "restoration-audio-decision.json", args.teacher / "score-evidence.sha256")
    if (manifest["verified_teacher_score_sha256"] != digest(args.teacher / "restoration-audio-decision.json")
            or not (decision["total"]["arms"]["word_half"]["word_gate"]
                    and decision["total"]["arms"]["word_half"]["phonation_gate"])):
        raise ValueError("Require the sealed passing generated-neutral teacher")
    short = read_manifest(args.root / "rendered.json", args.root / "render-evidence.sha256")
    extended = read_manifest(args.extended / "native.json", args.extended / "native-evidence.sha256")
    if short["voice_sha256"] != voice or extended["voice_sha256"] != voice:
        raise ValueError("Donors and whisper takes require the same original voice")
    original = {row["id"]: row["source"]["sha256"] for row in short["rows"] if row["style"] == "whisper"}
    original.update({f'{row["pair"]}-whisper': row["source_sha256"] for row in extended["rows"] if row["role"] == "directed"})
    mapping = {row["id"]: row for row in manifest["rows"]}
    if len(manifest["rows"]) != len(takes) or mapping.keys() != original.keys() or mapping.keys() != {take.key for take in takes}:
        raise ValueError("Teacher targets must cover the exact 158 original fitting takes")
    support = anchors(args.root, args.extended, args.ears)
    targets, decisions = {}, {}
    for take in takes:
        link = mapping[take.key]
        if link["actor"] != take.actor or link["source_sha256"] != original[take.key]:
            raise ValueError(f"Teacher target source changed for {take.key}")
        text, neutral, neutral_words = {"previous": previous, "library": library}[link["location"]][link["donor"]]
        if text != link["text"]:
            raise ValueError(f"Teacher and whisper transcript differ for {take.key}")
        shared = [{**mark, "neutral": neutral_words[mark["word_index"]]} for mark in support[take.key]
                  if mark["word_index"] in neutral_words]
        count = len(words(text))
        usable = count > 0 and len(shared) >= min(3, count) and len(shared) / count >= MIN_COVERAGE
        measured = take.stock
        if usable:
            indices = warp_grid(neutral.shape[-1], take.stock.shape[-1], shared)
            measured = torch.lerp(take.stock, warp(neutral, indices), STRENGTH)
        targets[take.key] = replace(take, measured=measured)
        decisions[take.key] = {"donor": link["donor"], "source": link["location"], "usable": usable,
                               "matched_words": len(shared), "reference_words": count}
    return targets, decisions, voice


def weights_for(rows, allowed, shape):
    valid = torch.arange(shape[-1])[None] < torch.tensor([row.stock.shape[-1] for row in rows])[:, None]
    supervised = torch.tensor([allowed[row.key]["usable"] for row in rows])[:, None]
    support = torch.stack([F.pad(row.supported, (0, shape[-1] - row.supported.numel())) for row in rows])
    # Keep utterance timing, and give a measured word four times the weight of an unsupported frame.
    return valid * (.25 + .75 * support) * torch.where(supervised, 1., .25)


def fit(rows, allowed, base, seed):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    joined = torch.cat([torch.cat((row.stock, row.native))[:, row.supported] for row in rows], dim=-1)
    model = NativeStateResidual(base, joined.mean(1)[None, :, None],
                                joined.std(1).clamp_min(.1)[None, :, None])
    speakers = Counter(take.actor for take in rows)
    shares = torch.tensor([speakers[take.actor] ** -.5 for take in rows])
    optimizer = torch.optim.AdamW((part for part in model.parameters() if part.requires_grad), lr=.0015)
    for step in range(STEPS):
        selected = [rows[int(index)] for index in torch.multinomial(
            shares, BATCH_SIZE, replacement=True, generator=generator
        )]
        stock, condition, teacher, _ = batch(selected)
        weight = weights_for(selected, allowed, stock.shape)
        optimizer.zero_grad(set_to_none=True)
        predicted = model(stock, condition)
        error = predicted - teacher
        speech_loss = (F.smooth_l1_loss(predicted, teacher, beta=.4, reduction="none").mean(1) * weight).sum()
        level_loss = (error.mean(1).abs() * weight).sum()
        edge = torch.minimum(weight[..., 1:], weight[..., :-1])
        motion_loss = (error.diff().abs().mean(1) * edge).sum() / edge.sum().clamp_min(1.)
        loss = (speech_loss + .25 * level_loss) / weight.sum().clamp_min(1.) + .25 * motion_loss
        if not loss.isfinite():
            raise ValueError("Generated-neutral distillation objective must remain finite")
        loss.backward()
        optimizer.step()
        if (step + 1) % 40 == 0:
            print(f"Neutral teacher updates {step + 1}/{STEPS} {float(loss.detach()):.5f}", flush=True)
    return model.eval()


@torch.no_grad()
def score(model, held, decisions):
    rows = []
    for take in held:
        stock, native, teacher = take.stock[None], take.native[None], take.measured[None]
        predicted = model(stock, native)
        cut = stock.shape[-1] // 2
        assert model(stock, native, 0.) is stock
        torch.testing.assert_close(model(stock[..., :cut], native[..., :cut]), predicted[..., :cut],
                                   atol=5e-6, rtol=1e-5)
        measured = {name: float((mel - teacher).abs().mean()) for name, mel in (
            ("stock", stock), ("dual", model.base(stock)), ("student", predicted)
        )}
        rows.append({"id": take.key, "teacher_usable": decisions[take.key]["usable"], "mae": measured})
    return rows


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Generated-neutral distillation is scoped to CPU")
    torch.set_num_threads(4)
    seed, sources = input_rows(args.root, args.extended, args.ears)
    takes = [take for take in sources if take.role == "whisper"]
    targets, decisions, voice = make_targets(args, takes)
    previous = read_manifest(args.prior / "fit/fit.json", args.prior / "fit-evidence.sha256")
    args.out.mkdir(mode=0o700)
    write_json(args.out / "targets.json", {
        "voice_sha256": voice, "takes": len(decisions), "usable": sum(row["usable"] for row in decisions.values()),
        "passing_teacher_sha256": digest(args.teacher / "restoration-audio-decision.json"), "rows": decisions,
    })
    folds = {}
    for actor, reference in sorted(previous["folds"].items()):
        held = [targets[take.key] for take in takes if take.actor == actor]
        reserved = {take.script for take in held}
        fitting = [targets[take.key] for take in takes if take.actor != actor and take.script not in reserved]
        if ({take.key for take in fitting} != set(reference["training"])
                or {take.key for take in held} != {row["id"] for row in reference["held"]}):
            raise ValueError(f"Frozen teacher-distillation split changed for {actor}")
        base = load_aligned(args.prior / "fit", reference, device="cpu")
        model = fit(fitting, decisions, base, seed)
        rows = score(model, held, decisions)
        path = args.out / f"{actor}-teacher-student.safetensors"
        save_file({key: value.cpu().contiguous() for key, value in model.state_dict().items()}, path,
                  metadata={"scope": "single-pass original E2 generated-neutral teacher distillation"})
        folds[actor] = {"training": reference["training"], "held": rows,
                        "checkpoint": {"file": path.name, "sha256": digest(path)}}
        print(f"Neutral teacher folds {len(folds)}/6", flush=True)
    usable = [row for fold in folds.values() for row in fold["held"] if row["teacher_usable"]]
    write_json(args.out / "fit.json", {"scope": "Single-pass teacher distillation fitting diagnostic",
                                     "takes": len(takes), "usable_targets": len(usable), "folds": folds,
                                     "mean_mae": {name: sum(row["mae"][name] for row in usable) / len(usable)
                                                  for name in ("stock", "dual", "student")},
                                     "steps_per_fold": STEPS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "extended", "prior", "original", "library", "teacher", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ears", nargs=2, type=Path, required=True)
    run(parser.parse_args())
