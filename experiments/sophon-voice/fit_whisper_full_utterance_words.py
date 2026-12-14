"""Train the native correction with a full-waveform transcript objective."""

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import os

import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_e2_reference_residual import load_frozen_decoder, write_waveform
from fit_paired_whisper_mel import verified_file
from fit_whisper_phone_aligned_mels import read_manifest
from fit_whisper_same_take import input_rows
from fit_whisper_waveform_words import AcousticPath, Window, WordResidual, count_reference_words, initialize_heads
from safetensors.torch import save_file
from training_suite.evals.transcription import word_error_rate


UPDATES = 36


class FullWordResidual(WordResidual):
    def forward(self, mel, strength=1.):
        if strength == 0. or not mel.is_cuda:
            return super().forward(mel, strength)
        # Keep the small learned head in full precision across packet lengths.
        # The original vocoder runs outside these backend settings.
        with torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled,
                                        benchmark=False, deterministic=True, allow_tf32=False):
            return super().forward(mel, strength)


class FullAcousticPath(AcousticPath):
    def __init__(self, registration, aligner, aligner_hash, gpu, memory_mib):
        super().__init__(registration, aligner, aligner_hash)
        assets = registration["assets"]
        options = SimpleNamespace(upstream=Path(assets["upstream"]), snapshot=Path(assets["model"]),
                                  gpu=gpu, upstream_revision=assets["revision"], memory_mib=memory_mib,
                                  seed=registration["seed"])
        original = load_frozen_decoder(options)
        self.hift = original[3]
        self.excitation_state = self.hift.m_source.l_sin_gen
        del original
        self.ctc.cuda()
        torch.cuda.empty_cache()

    def render(self, mel, seed):
        torch.cuda.manual_seed(seed)
        audio, excitation = self.hift.inference(mel[None], finalize=True)
        return audio[0], excitation

    def loss(self, logits, window):
        target = torch.tensor(window.tokens, device=logits.device).view(1, -1)
        return F.ctc_loss(logits.log_softmax(-1)[:, None], target, (len(logits),), (target.numel(),),
                          blank=self.blank, reduction="sum") / target.numel()


def prepared_inputs(args, acoustic, takes):
    short = read_manifest(args.root / "rendered.json", args.root / "render-evidence.sha256")
    long = read_manifest(args.extended / "native.json", args.extended / "native-evidence.sha256")
    pins = read_pinned(args.extended / "inputs.json", digest(args.extended / "inputs.json"))
    scripts = {}
    for path in args.ears:
        data = read_pinned(path, pins[str(path)])
        scripts.update({row["id"]: row["text"] for row in data["rows"]})
    archive = {
        row["id"]: (row["text"], row["seed"], args.root, row["arms"]["code_only"])
        for row in short["rows"] if row["style"] == "whisper"
    }
    archive.update({
        f'{row["pair"]}-whisper': (scripts[row["pair"]], row["seed"], args.extended, row["waveform"])
        for row in long["rows"] if row["role"] == "directed"
    })
    evidence = {}
    windows = []
    for take in takes:
        if take.role != "whisper":
            continue
        text, seed, base, ref = archive[take.key]
        text = " ".join(words(text))
        tokens = tuple(acoustic.processor.tokenizer(text.upper(), add_special_tokens=False).input_ids)
        if not tokens or any(x in (acoustic.blank, acoustic.processor.tokenizer.unk_token_id) for x in tokens):
            raise ValueError(f"Unsupported complete transcript for {take.key}")
        samples = round(take.stock.shape[-1] * .02 * acoustic.rate)
        frames = (samples - acoustic.field) // acoustic.stride + 1
        need = len(tokens) + sum(a == b for a, b in zip(tokens[:-1], tokens[1:], strict=True))
        if frames < need:
            raise ValueError(f"Complete transcript exceeds its original emission clock for {take.key}")
        windows.append(Window(take, 0, take.stock.shape[-1], 0, frames, text, tokens, seed))
        evidence[take.key] = (verified_file(base, ref["file"], ref["sha256"]), ref["sha256"])
    if len(windows) != len(archive):
        raise ValueError("The complete whisper input roster changed")
    return windows, evidence


@torch.no_grad()
def base_mels(window, heads):
    stock = window.take.stock.cuda()[None]
    shape, level = heads
    return stock[0], (shape(stock, None, 1.) + (level(stock, None, 1.) - stock))[0]


def whole_gradient(acoustic, model, row, original, verify=False):
    corrected = model(original[None])[0]
    with torch.no_grad():
        rendered, excitation = acoustic.render(corrected, row.seed)
    # The recognizer's activations can leave the GPU before the vocoder backward pass.
    pulse = rendered.detach().clone().requires_grad_(True)
    excitation = excitation.clone()
    lexical = acoustic.loss(acoustic.logits(pulse, row), row)
    value = float(lexical.detach())
    signal_gradient, = torch.autograd.grad(lexical, pulse)
    del pulse, lexical
    decoded = acoustic.decode(corrected, excitation)
    if verify:
        torch.testing.assert_close(decoded.detach(), rendered, atol=0, rtol=0)
    delta = corrected - original
    regularization = .1 * delta.square().mean() + .03 * delta.diff().abs().mean()
    torch.autograd.backward((decoded, regularization), (signal_gradient, torch.ones_like(regularization)))
    if not torch.isfinite(signal_gradient).all() or any(
        param.grad is None or not param.grad.isfinite().all() for param in model.parameters()
    ):
        raise ValueError(f"Invalid complete-waveform gradient for {row.take.key}")
    return value


def fit(acoustic, training, heads, seed, preflight):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    originals = [base_mels(row, heads)[1].cpu() for row in training]
    samples = torch.cat(originals, dim=-1)
    model = FullWordResidual(samples.mean(1)[None, :, None], samples.std(1).clamp_min(.1)[None, :, None]).cuda()
    count = Counter(row.take.actor for row in training)
    weights = torch.tensor([count[row.take.actor] ** -.5 for row in training])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015)
    if preflight is not None:
        row, mel = preflight
        whole_gradient(acoustic, model, row, mel, verify=True)
        model.zero_grad(set_to_none=True)
    for step in range(UPDATES):
        idx = int(torch.multinomial(weights, 1, generator=generator))
        optimizer.zero_grad(set_to_none=True)
        value = whole_gradient(acoustic, model, training[idx], originals[idx].cuda(), verify=step == 0)
        optimizer.step()
        if (step + 1) % 9 == 0:
            print(f"Complete waveform updates {step + 1}/{UPDATES} loss {value:.6f}", flush=True)
    return model.eval()


@torch.no_grad()
def score(acoustic, model, held, heads, evidence, proofs, actor):
    results = []
    for index, row in enumerate(held):
        count = count_reference_words(row.text)
        stock, combined = base_mels(row, heads)
        value = combined[None]
        if model(value, 0.) is not value:
            raise ValueError("Zero correction changed the complete mel")
        learned = model(value)[0]
        cut = stock.shape[-1] // 2
        torch.testing.assert_close(model(value[..., :cut])[0], learned[..., :cut], atol=2e-6, rtol=1e-5)
        arms = {}
        for name, mel in (("stock", stock), ("combined", combined), ("word_loss", learned)):
            audio, _ = acoustic.render(mel, row.seed)
            if index == 0 and name == "stock":
                written = write_waveform(proofs / f"{actor}.wav", audio[None], mel.shape[-1])
                if written["sha256"] != evidence[row.take.key][1]:
                    raise ValueError(f"Complete native stock PCM changed for {row.take.key}")
            logits = acoustic.logits(audio, row)
            hypothesis = acoustic.processor.tokenizer.decode(logits.argmax(-1).tolist()).strip()
            arms[name] = {"loss": float(acoustic.loss(logits, row)), "decoded": hypothesis,
                          "edits": round(count * word_error_rate(row.text, hypothesis))}
        results.append({"id": row.take.key, "registered_text": row.text, "words": count, "arms": arms})
        print(f"Complete waveform held {actor} {len(results)}/{len(held)}", flush=True)
    return results


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("Use only the declared original replay GPU")
    torch.set_num_threads(2)
    sealed = read_manifest(args.root / "rendered.json", args.root / "render-evidence.sha256")
    registration = read_pinned(args.root / "registration.json", sealed["registration_sha256"])
    shapes = read_manifest(args.shape / "fit/fit.json", args.shape / "fit-evidence.sha256")
    levels = read_manifest(args.level / "fit/fit.json", args.level / "evidence.sha256")
    seed, takes = input_rows(args.root, args.extended, args.ears)
    acoustic = FullAcousticPath(registration, args.aligner, args.aligner_sha256, args.gpu, args.memory_mib)
    windows, evidence = prepared_inputs(args, acoustic, takes)
    args.out.mkdir(mode=0o700)
    proofs = args.out / "stock-parity"
    proofs.mkdir(mode=0o700)
    folds = {}
    for actor in sorted({row.take.actor for row in windows}):
        held = [row for row in windows if row.take.actor == actor]
        held_text = {row.take.script for row in held}
        training = [row for row in windows if row.take.actor != actor and row.take.script not in held_text]
        heads = tuple(module.cuda() for module in initialize_heads(
            args.shape / "fit", args.level / "fit", shapes, levels, actor
        ))
        held_ids = {row.take.key for row in held}
        if not held_ids <= set(shapes["folds"][actor]["held_takes"]) or not held_ids <= set(levels["folds"][actor]["held_takes"]):
            raise ValueError("A complete fitting reader entered an earlier shape or energy fit")
        preflight = None
        if not folds:
            longest = max(training, key=lambda item: item.take.stock.shape[-1])
            preflight = longest, base_mels(longest, heads)[1]
            write_json(args.out / "ready.json", {"pid": os.getpid(), "gpu": args.gpu,
                                                "max_preflight_mel_frames": longest.take.stock.shape[-1]})
        model = fit(acoustic, training, heads, seed, preflight)
        rows = score(acoustic, model, held, heads, evidence, proofs, actor)
        metrics = {name: {"edits": sum(row["arms"][name]["edits"] for row in rows),
                          "mean_loss": sum(row["arms"][name]["loss"] for row in rows) / len(rows)}
                   for name in ("stock", "combined", "word_loss")}
        path = args.out / f"{actor}-whole.safetensors"
        save_file({name: value.cpu().contiguous() for name, value in model.state_dict().items()}, path,
                  metadata={"scope": "whole utterance original HiFT transcript fit"})
        folds[actor] = {"statistics": metrics, "training": [row.take.key for row in training], "held": rows,
                        "words": sum(row["words"] for row in rows), "weights": {"file": path.name, "sha256": digest(path)}}
        print(f"Complete waveform fitting folds {len(folds)}/6", flush=True)
    write_json(args.out / "fit.json", {"scope": "Native whole-utterance CTC fitting and original held waveform score",
                                     "takes": len(windows), "updates_per_fold": UPDATES, "folds": folds,
                                     "aligner_sha256": args.aligner_sha256,
                                     "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
                                     "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024 ** 2})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "extended", "shape", "level", "aligner", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--aligner-sha256", required=True)
    parser.add_argument("--ears", type=Path, required=True, nargs=2)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
