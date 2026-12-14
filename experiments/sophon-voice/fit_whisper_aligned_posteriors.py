"""Distill source-aligned, transcript-supported character posteriors on native audio."""

import argparse
from collections import Counter
from pathlib import Path
import os

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from align_native_pause_phones import best_phone_path
from audit_opening_breath import read_pinned, write_json
from fit_e2_reference_residual import write_waveform
from fit_whisper_full_utterance_words import FullAcousticPath, FullWordResidual, prepared_inputs
from fit_whisper_phone_aligned_mels import read_manifest
from fit_whisper_same_take import input_rows
from fit_whisper_waveform_words import anchors, count_reference_words
from hift_reference_oracle import sha256
from training_suite.evals.transcription import word_error_rate


UPDATES = 36
ANCHOR_CONFIDENCE = .5


@torch.no_grad()
def teacher(acoustic, window, words):
    speech, _ = acoustic.render(window.take.measured.cuda(), window.seed)
    logits = acoustic.logits(speech, window).log_softmax(-1).cpu()
    posterior = logits.exp().numpy()
    times = (np.arange(len(logits)) * acoustic.stride + (acoustic.field - 1) / 2) / acoustic.rate
    selected = {}
    for anchor in words:
        clock = anchor["directed"]
        start, stop = np.searchsorted(times, (clock["start_s"], clock["end_s"]))
        tokens = tuple(acoustic.processor.tokenizer(
            anchor["word"].upper(), add_special_tokens=False
        ).input_ids)
        if not tokens:
            continue
        observed = posterior[start:stop]
        signal = observed[:, tokens]
        path = best_phone_path(observed[:, acoustic.blank], signal, tokens)
        if path is None:
            continue
        for index, token in enumerate(tokens):
            if token in (acoustic.blank, acoustic.processor.tokenizer.unk_token_id):
                continue
            at = np.flatnonzero((path == 2 * index + 1) & (signal[:, index] >= ANCHOR_CONFIDENCE))
            for frame in at:
                position = int(start + frame)
                confidence = float(signal[frame, index])
                if confidence > selected.get(position, 0.):
                    selected[position] = confidence
    indices = torch.tensor(sorted(selected), dtype=torch.long)
    weights = torch.tensor([selected[index] for index in sorted(selected)])
    return indices, logits[indices], weights


def update(acoustic, model, row, evidence, verify=False):
    original = row.take.stock.cuda()
    posterior_indices, target_log, weights = (field.cuda() for field in evidence)
    changed = model(original[None])[0]
    with torch.no_grad():
        output, excitation = acoustic.render(changed, row.seed)
    waveform = output.detach().clone().requires_grad_(True)
    excitation = excitation.clone()
    logits = acoustic.logits(waveform, row)
    transcript = acoustic.loss(logits, row)
    value = float(transcript.detach())
    likelihood = logits.log_softmax(-1).index_select(0, posterior_indices)
    divergence = F.kl_div(likelihood, target_log, reduction="none", log_target=True).sum(-1)
    localized = (weights * divergence).sum() / weights.sum().clamp_min(1.)
    objective = transcript + .7 * localized
    pcm_gradient, = torch.autograd.grad(objective, waveform)
    del waveform, logits, transcript, likelihood, divergence, localized, objective
    sound = acoustic.decode(changed, excitation)
    if verify:
        torch.testing.assert_close(sound.detach(), output, rtol=0, atol=0)
    delta = changed - original
    regularizer = .1 * delta.square().mean() + .03 * delta.diff().abs().mean()
    torch.autograd.backward((sound, regularizer), (pcm_gradient, torch.ones_like(regularizer)))
    if not torch.isfinite(pcm_gradient).all() or any(
        value.grad is None or not value.grad.isfinite().all() for value in model.parameters()
    ):
        raise ValueError(f"Invalid source-aligned waveform gradient for {row.take.key}")
    return value


def fit(acoustic, training, evidence, seed, preflight):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    original = torch.cat([row.take.stock[:, row.take.supported] for row in training], dim=-1)
    model = FullWordResidual(original.mean(1)[None, :, None], original.std(1).clamp_min(.1)[None, :, None]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    support = Counter(row.take.actor for row in training)
    distribution = torch.tensor([support[row.take.actor] ** -.5 for row in training])
    if preflight is not None:
        update(acoustic, model, preflight, evidence[preflight.take.key], verify=True)
        optimizer.zero_grad(set_to_none=True)
    for index in range(UPDATES):
        selected = int(torch.multinomial(distribution, 1, generator=generator))
        row = training[selected]
        optimizer.zero_grad(set_to_none=True)
        value = update(acoustic, model, row, evidence[row.take.key], verify=index == 0)
        optimizer.step()
        if (index + 1) % 9 == 0:
            print(f"Aligned posterior updates {index + 1}/{UPDATES} word loss {value:.6f}", flush=True)
    return model.eval()


@torch.no_grad()
def score(acoustic, model, held, archive, proof_dir, actor):
    measurements = []
    for index, row in enumerate(held):
        stock = row.take.stock.cuda()[None]
        assert model(stock, 0.) is stock
        candidate = model(stock)
        end = stock.shape[-1] // 2
        torch.testing.assert_close(model(stock[..., :end]), candidate[..., :end], atol=2e-6, rtol=1e-5)
        values = {}
        count = count_reference_words(row.text)
        for name, mel in (("stock", stock[0]), ("candidate", candidate[0])):
            pcm, _ = acoustic.render(mel, row.seed)
            if index == 0 and name == "stock":
                proof = write_waveform(proof_dir / f"{actor}.wav", pcm[None], mel.shape[-1])
                if proof["sha256"] != archive[row.take.key][1]:
                    raise ValueError(f"Original native stock reconstruction changed for {actor}")
            logits = acoustic.logits(pcm, row)
            decoded = acoustic.processor.tokenizer.decode(logits.argmax(-1).tolist()).strip()
            values[name] = {"ctc_loss": float(acoustic.loss(logits, row)), "decoded": decoded,
                            "edits": round(count * word_error_rate(row.text, decoded))}
        measurements.append({"id": row.take.key, "registered_text": row.text, "words": count, "arms": values})
        print(f"Aligned posterior held {actor} {len(measurements)}/{len(held)}", flush=True)
    return measurements


def train(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("Use only the declared shared CUDA scope")
    torch.set_num_threads(2)
    old = read_manifest(args.root / "rendered.json", args.root / "render-evidence.sha256")
    registration = read_pinned(args.root / "registration.json", old["registration_sha256"])
    seed, takes = input_rows(args.root, args.extended, args.ears)
    acoustic = FullAcousticPath(registration, args.aligner, args.aligner_sha256, args.gpu, args.memory_mib)
    windows, archive = prepared_inputs(args, acoustic, takes)
    supported = anchors(args.root, args.extended, args.ears)
    args.out.mkdir(mode=0o700)
    proof_dir = args.out / "stock-parity"
    proof_dir.mkdir(mode=0o700)
    longest = max(windows, key=lambda row: row.take.stock.shape[-1])
    write_json(args.out / "ready.json", {"pid": os.getpid(), "gpu": args.gpu, "takes": len(windows),
                                         "max_frames": longest.take.stock.shape[-1]})
    evidence = {}
    for row in windows:
        evidence[row.take.key] = teacher(acoustic, row, supported[row.take.key])
        print(f"Aligned posterior teacher {len(evidence)}/{len(windows)}", flush=True)
    coverage = {key: int(idx.numel()) for key, (idx, _, _) in evidence.items()}
    folds = {}
    for actor in sorted({row.take.actor for row in windows}):
        held = [row for row in windows if row.take.actor == actor]
        held_scripts = {row.take.script for row in held}
        training = [row for row in windows if row.take.actor != actor and row.take.script not in held_scripts]
        preflight = max(training, key=lambda row: row.take.stock.shape[-1]) if not folds else None
        model = fit(acoustic, training, evidence, seed, preflight)
        results = score(acoustic, model, held, archive, proof_dir, actor)
        stats = {
            arm: {"edits": sum(row["arms"][arm]["edits"] for row in results),
                  "mean_ctc_loss": sum(row["arms"][arm]["ctc_loss"] for row in results) / len(results)}
            for arm in ("stock", "candidate")
        }
        model_file = args.out / f"{actor}-aligned.safetensors"
        save_file({name: value.cpu().contiguous() for name, value in model.state_dict().items()}, model_file,
                  metadata={"scope": "whole utterance aligned character posterior restoration"})
        folds[actor] = {"training": [row.take.key for row in training], "held": results, "statistics": stats,
                        "words": sum(row["words"] for row in results),
                        "checkpoint": {"file": model_file.name, "sha256": sha256(model_file)}}
        print(f"Aligned posterior fitting folds {len(folds)}/6", flush=True)
    write_json(args.out / "fit.json", {"scope": "Complete-waveform, source-aligned character objective",
                                     "anchor_confidence": ANCHOR_CONFIDENCE, "coverage": coverage, "folds": folds,
                                     "takes": len(windows), "updates_per_fold": UPDATES,
                                     "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024 ** 2})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "extended", "out", "aligner"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ears", nargs=2, type=Path, required=True)
    parser.add_argument("--aligner-sha256", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    train(parser.parse_args())
