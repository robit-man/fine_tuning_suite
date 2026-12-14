"""Restore whisper detail using original E2 state and source-aligned waveform training."""

import argparse
from collections import Counter
import os
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_reference_residual import write_waveform
from fit_paired_whisper_mel import HOP_SECONDS, verified_file
from fit_whisper_aligned_posteriors import teacher
from fit_whisper_dual_recognizer import WHISPER_GRADIENT_SCALE, WhisperTeacher, aligned_gradient, load_aligned
from fit_whisper_full_utterance_words import FullAcousticPath, FullWordResidual, prepared_inputs
from fit_whisper_phone_aligned_mels import read_manifest
from fit_whisper_same_take import batch, center, input_rows
from fit_whisper_waveform_words import anchors
from join_icsi_breath_codec_targets import full_frames
from training_suite.evals.transcription import word_error_counts


SPECTRAL_STEPS = 120
WAVEFORM_STEPS = 36
DILATIONS = (1, 2, 4)


class NativeStateResidual(nn.Module):
    def __init__(self, base, mean, scale):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.register_buffer("state_mean", mean)
        self.register_buffer("state_scale", scale)
        self.mix = nn.Conv1d(mean.numel(), 48, 1)
        self.temporal = nn.ModuleList(nn.Conv1d(48, 48, 5, dilation=dilation) for dilation in DILATIONS)
        bands = base.mean.numel()
        self.correction = nn.Conv1d(48, bands + 1, 1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, mel, state, strength=1.):
        if strength == 0.:
            return mel
        with torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled,
                                        benchmark=False, deterministic=True, allow_tf32=False):
            projection = torch.cat((mel, state), dim=1)
            hidden = F.silu(self.mix(((projection - self.state_mean) / self.state_scale).clamp(-5, 5)))
            for dilation, layer in zip(DILATIONS, self.temporal, strict=True):
                hidden = hidden + .5 * F.silu(layer(F.pad(hidden, (4 * dilation, 0), mode="replicate")))
            update = self.correction(hidden).tanh()
        shape = 1.5 * center(update[:, :-1])
        level = 1.5 * update[:, -1:]
        return mel + strength * (self.base(mel) - mel + shape + level)


def load_checkpoint(path):
    values = load_file(path)
    model = NativeStateResidual(FullWordResidual(values["base.mean"], values["base.scale"]),
                                values["state_mean"], values["state_scale"])
    model.load_state_dict(values)
    return model.eval()


def target_mel(row):
    # Preserve the timing of the original recording's level changes and discard its constant gain.
    gain = (row.measured - row.stock).mean(0)[row.supported].median()
    return row.measured - gain


def spectral_error(candidate, target, support):
    residual = candidate - target
    shape = center(residual)
    level = residual.mean(1)
    adjacent = support[..., 1:] & support[..., :-1]
    return (.5 * shape.abs().mean(1)[support].mean() + .55 * level.abs()[support].mean()
            + shape.diff().abs().mean(1)[adjacent].mean() + .3 * level.diff().abs()[adjacent].mean())


def train_spectral(model, rows, targets, masks, distribution, generator, optimizer):
    for step in range(SPECTRAL_STEPS):
        indices = torch.multinomial(distribution, 8, replacement=True, generator=generator)
        selected = [rows[index].take for index in indices]
        mel, native, _, _ = batch(selected)
        supported = torch.stack([F.pad(masks[take.key], (0, mel.shape[-1] - take.stock.shape[-1]))
                                 for take in selected]).cuda()
        target = torch.stack([F.pad(targets[take.key], (0, mel.shape[-1] - take.stock.shape[-1]))
                              for take in selected]).cuda()
        optimizer.zero_grad(set_to_none=True)
        loss = spectral_error(model(mel.cuda(), native.cuda()), target, supported)
        if not loss.isfinite():
            raise ValueError("Nonfinite source spectral supervision")
        loss.backward()
        optimizer.step()
        if (step + 1) % 20 == 0:
            print(f"Native state spectral updates {step + 1}/{SPECTRAL_STEPS} loss {float(loss.detach()):.5f}", flush=True)


def waveform_update(acoustic, whisper, model, row, evidence, tokens, target, support, verify=False):
    take = row.take
    stock, state = take.stock.cuda()[None], take.native.cuda()[None]
    mel = model(stock, state)
    with torch.no_grad():
        original_pcm, excitation = acoustic.render(mel[0], row.seed)
    pcm = original_pcm.detach().clone().requires_grad_(True)
    ctc_loss, ctc_grad = aligned_gradient(acoustic, pcm, row, evidence)
    whisper_loss = whisper.loss(pcm, tokens)
    whisper_grad, = torch.autograd.grad(whisper_loss * WHISPER_GRADIENT_SCALE, pcm)
    whisper_grad = whisper_grad / WHISPER_GRADIENT_SCALE
    norms = torch.stack((ctc_grad.norm(), whisper_grad.norm()))
    if not (norms.isfinite() & (norms > 0)).all():
        raise ValueError(f"Invalid frozen recognizer gradients for {take.key}")
    signal = (ctc_grad + whisper_grad * (norms[0] / norms[1])) / 2
    lexical = float(whisper_loss.detach())
    del pcm, whisper_loss
    decoded = acoustic.decode(mel[0], excitation.clone())
    if verify:
        torch.testing.assert_close(decoded.detach(), original_pcm, atol=0, rtol=0)
    anchor = .08 * spectral_error(mel, target.cuda()[None], support.cuda()[None])
    torch.autograd.backward((decoded, anchor), (signal, torch.ones_like(anchor)))
    if any(param.grad is None or not param.grad.isfinite().all()
           for param in model.parameters() if param.requires_grad):
        raise ValueError(f"Invalid native-state mel gradient for {take.key}")
    return {"ctc_loss": ctc_loss, "whisper_loss": lexical, "spectral_anchor": float(anchor.detach())}


@torch.no_grad()
def score(acoustic, whisper, model, held, tokens, archive, proofs, actor):
    results = []
    for row in held:
        take = row.take
        stock, state = take.stock.cuda()[None], take.native.cuda()[None]
        candidate = model(stock, state)
        assert model(stock, state, 0.) is stock
        cut = stock.shape[-1] // 2
        torch.testing.assert_close(model(stock[..., :cut], state[..., :cut]), candidate[..., :cut],
                                   atol=5e-6, rtol=1e-5)
        arms = {}
        for name, mel in (("stock", stock), ("dual", model.base(stock)), ("candidate", candidate)):
            pcm, _ = acoustic.render(mel[0], row.seed)
            if name == "stock" and not results:
                proof = write_waveform(proofs / f"{actor}.wav", pcm[None], mel.shape[-1])
                if proof["sha256"] != archive[take.key][1]:
                    raise ValueError(f"Original stock reconstruction changed for {take.key}")
            logits = acoustic.logits(pcm, row)
            text = acoustic.processor.tokenizer.decode(logits.argmax(-1).tolist()).strip()
            edits, count = word_error_counts(row.text, text)
            arms[name] = {"edits": edits, "decoded": text, "ctc_loss": float(acoustic.loss(logits, row)),
                          "whisper_loss": float(whisper.loss(pcm, tokens[take.key])),
                          "source_spectral_error": float(spectral_error(
                              mel, target_mel(take).cuda()[None], take.supported.cuda()[None]
                          ))}
        results.append({"id": take.key, "registered_text": row.text, "words": count, "arms": arms})
        print(f"Native state held {actor} {len(results)}/{len(held)}", flush=True)
    return results


def source_supervision(args, windows, supported, source):
    masks = {row.take.key: row.take.supported for row in windows}
    if args.expanded_anchors is None:
        return masks, 0
    path = args.expanded_anchors
    expanded = read_manifest(path / "expanded-source-anchors.json", path / "admission-evidence.sha256")
    extended = read_manifest(args.extended / "native.json", args.extended / "native-evidence.sha256")
    identities = {row["id"]: row["source"]["sha256"] for row in source["rows"] if row["style"] == "whisper"}
    identities.update({f'{row["pair"]}-whisper': row["source_sha256"]
                       for row in extended["rows"] if row["role"] == "directed"})
    additions = {row["id"]: row for row in expanded["rows"]}
    if len(expanded["rows"]) != len(masks) or additions.keys() != masks.keys():
        raise ValueError("Expanded timing support must use the same fitting roster")
    for row in windows:
        key = row.take.key
        extra = additions[key]
        prior = supported[key]
        if (extra["actor"] != row.take.actor or len(prior) != extra["original_anchors"]
                or extra["source_sha256"] != identities[key]):
            raise ValueError(f"Expanded timing source identity changed for {key}")
        marks = extra["added_anchors"]
        indices = [mark["word_index"] for mark in marks]
        if len(indices) != len(set(indices)) or set(indices) & {mark["word_index"] for mark in prior}:
            raise ValueError(f"Additional timing may only append source words for {key}")
        mask = masks[key].clone()
        for mark in marks:
            span = mark["directed"]
            mask |= torch.from_numpy(full_frames((span["start_s"], span["end_s"]),
                                                 0, mask.numel(), HOP_SECONDS))
        masks[key] = mask
        supported[key] = sorted([*prior, *marks], key=lambda mark: mark["word_index"])
    return masks, sum(len(row["added_anchors"]) for row in additions.values())


def train(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("Use the exact declared CUDA lease")
    torch.set_num_threads(2)
    source = read_manifest(args.root / "rendered.json", args.root / "render-evidence.sha256")
    registration = read_pinned(args.root / "registration.json", source["registration_sha256"])
    public = read_manifest(args.dual / "teacher.json", args.dual / "teacher-evidence.sha256")
    previous = read_manifest(args.dual / "fit/fit.json", args.dual / "fit-evidence.sha256")
    seed, takes = input_rows(args.root, args.extended, args.ears)
    acoustic = FullAcousticPath(registration, args.aligner, args.aligner_sha256, args.gpu, args.memory_mib)
    whisper = WhisperTeacher(args.dual / "teacher", public)
    windows, archive = prepared_inputs(args, acoustic, takes)
    supported = anchors(args.root, args.extended, args.ears)
    masks, additional = source_supervision(args, windows, supported, source)
    args.out.mkdir(mode=0o700)
    proofs = args.out / "stock-parity"
    proofs.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"pid": os.getpid(), "gpu": args.gpu, "windows": len(windows)})
    evidence, tokens = {}, {}
    for row in windows:
        evidence[row.take.key] = teacher(acoustic, row, supported[row.take.key])
        tokens[row.take.key] = whisper.targets(row.text)
        print(f"Native state teacher {len(evidence)}/{len(windows)}", flush=True)
    folds = {}
    for actor, earlier in sorted(previous["folds"].items()):
        held = [row for row in windows if row.take.actor == actor]
        reserved_scripts = {row.take.script for row in held}
        fitting = [row for row in windows if row.take.actor != actor and row.take.script not in reserved_scripts]
        if ({row.take.key for row in held} != {row["id"] for row in earlier["held"]}
                or {row.take.key for row in fitting} != set(earlier["training"])):
            raise ValueError(f"Reader/script split changed for {actor}")
        values = torch.cat([torch.cat((row.take.stock, row.take.native))[:, row.take.supported]
                            for row in fitting], dim=-1)
        base = load_aligned(args.dual / "fit", earlier)
        torch.manual_seed(seed)
        model = NativeStateResidual(base, values.mean(1)[None, :, None],
                                    values.std(1).clamp_min(.1)[None, :, None]).cuda()
        optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=.001)
        counts = Counter(row.take.actor for row in fitting)
        distribution = torch.tensor([counts[row.take.actor] ** -.5 for row in fitting])
        generator = torch.Generator().manual_seed(seed)
        targets = {row.take.key: target_mel(row.take) for row in fitting}
        if not folds:
            longest = max(fitting, key=lambda row: row.take.stock.shape[-1])
            key = longest.take.key
            waveform_update(acoustic, whisper, model, longest, evidence[key], tokens[key], targets[key], masks[key],
                            verify=True)
            print(f"Native state preflight reserved {torch.cuda.max_memory_reserved() / 1024 ** 2:.0f} MiB", flush=True)
        train_spectral(model, fitting, targets, masks, distribution, generator, optimizer)
        optimizer.param_groups[0]["lr"] = .00045
        updates = []
        for step in range(WAVEFORM_STEPS):
            row = fitting[int(torch.multinomial(distribution, 1, generator=generator))]
            key = row.take.key
            optimizer.zero_grad(set_to_none=True)
            measure = waveform_update(acoustic, whisper, model, row, evidence[key], tokens[key], targets[key], masks[key],
                                      verify=step == 0)
            optimizer.step()
            updates.append({"id": key, **measure})
            if (step + 1) % 3 == 0:
                print(f"Native state waveform updates {step + 1}/{WAVEFORM_STEPS}", flush=True)
        result = score(acoustic, whisper, model.eval(), held, tokens, archive, proofs, actor)
        path = args.out / f"{actor}-native-state.safetensors"
        save_file({key: value.cpu().contiguous() for key, value in model.state_dict().items()}, path,
                  metadata={"scope": "whole-utterance native E2 state whisper diagnostic"})
        fits = {arm: {"edits": sum(row["arms"][arm]["edits"] for row in result),
                      **{metric: sum(row["arms"][arm][metric] for row in result) / len(result)
                         for metric in ("ctc_loss", "whisper_loss", "source_spectral_error")}}
                for arm in ("stock", "dual", "candidate")}
        folds[actor] = {"training": earlier["training"], "held": result, "updates": updates, "statistics": fits,
                        "words": sum(row["words"] for row in result),
                        "checkpoint": {"file": path.name, "sha256": digest(path)}}
        print(f"Native state fitting folds {len(folds)}/6", flush=True)
    write_json(args.out / "fit.json", {
        "scope": "Same-source native state and waveform supervision", "folds": folds,
        "takes": len(windows), "spectral_updates_per_fold": SPECTRAL_STEPS, "waveform_updates_per_fold": WAVEFORM_STEPS,
        "additional_source_anchors": additional,
        "training_source_frames": sum(int(mask.sum()) for mask in masks.values()),
        "original_source_frames": sum(int(row.take.supported.sum()) for row in windows),
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024 ** 2,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "extended", "out", "aligner", "dual"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ears", nargs=2, type=Path, required=True)
    parser.add_argument("--aligner-sha256", required=True)
    parser.add_argument("--expanded-anchors", type=Path)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    train(parser.parse_args())
