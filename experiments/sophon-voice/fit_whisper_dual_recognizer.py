"""Fit native whisper mels with frozen CTC and Whisper transcript gradients."""

import argparse
from collections import Counter
from pathlib import Path
import os

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F
from torchaudio.functional import resample
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_reference_residual import write_waveform
from fit_paired_whisper_mel import verified_file
from fit_whisper_aligned_posteriors import teacher
from fit_whisper_full_utterance_words import FullAcousticPath, FullWordResidual, prepared_inputs
from fit_whisper_phone_aligned_mels import read_manifest
from fit_whisper_same_take import input_rows
from fit_whisper_waveform_words import anchors
from training_suite.evals.transcription import word_error_counts


UPDATES = 36
WHISPER_GRADIENT_SCALE = 64


class WhisperTeacher:
    def __init__(self, snapshot, registration):
        for entry in registration["files"]:
            verified_file(snapshot, entry["file"], entry["sha256"])
        self.processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            snapshot, local_files_only=True, use_safetensors=True, trust_remote_code=False,
            attn_implementation="sdpa", dtype=torch.float16,
        ).eval().requires_grad_(False).cuda()
        self.extractor = self.processor.feature_extractor
        if self.extractor.dither or self.extractor.padding_value:
            raise ValueError("The pinned Whisper frontend must use undithered zero padding")
        self.window = torch.hann_window(self.extractor.n_fft, device="cuda")
        self.filters = torch.as_tensor(self.extractor.mel_filters, device="cuda", dtype=torch.float32).T
        prompt = self.processor.get_decoder_prompt_ids(language="en", task="transcribe", no_timestamps=True)
        if [position for position, _ in prompt] != list(range(1, len(prompt) + 1)):
            raise ValueError("Expected contiguous pinned Whisper task prompt")
        self.prefix = (self.model.config.decoder_start_token_id, *(token for _, token in prompt))

    def targets(self, text):
        tokens = self.processor.tokenizer(text, add_special_tokens=False).input_ids
        if not tokens or len(self.prefix) + len(tokens) > self.model.config.max_target_positions:
            raise ValueError("Transcript exceeds the pinned Whisper decoder limits")
        ids = torch.tensor([self.prefix + tuple(tokens)], device="cuda")
        return ids[:, :-1], ids[0, len(self.prefix):]

    def audio(self, pcm):
        waveform = resample(pcm, 24000, self.extractor.sampling_rate)
        if waveform.numel() > self.extractor.n_samples:
            raise ValueError("Transcript exceeds the pinned 30-second Whisper source window")
        return waveform

    def features(self, waveform):
        waveform = F.pad(waveform, (0, self.extractor.n_samples - waveform.numel()))
        stft = torch.stft(
            waveform, self.extractor.n_fft, self.extractor.hop_length,
            window=self.window, return_complex=True,
        )
        power = stft[..., :-1].abs().square()
        scaled = (self.filters @ power).clamp_min(1e-10).log10()
        return ((torch.maximum(scaled, scaled.amax() - 8.) + 4.) / 4.)[None]

    @torch.no_grad()
    def verify_frontend(self, pcm):
        samples = self.audio(pcm)
        expected = self.extractor(
            samples.cpu().numpy(), sampling_rate=self.extractor.sampling_rate, device="cuda",
            return_tensors="pt",
        ).input_features.cuda()
        actual = self.features(samples)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        return float((actual - expected).abs().max())

    def loss(self, pcm, tokens):
        inputs, labels = tokens
        logits = self.model(
            input_features=self.features(self.audio(pcm)).to(self.model.dtype),
            decoder_input_ids=inputs, use_cache=False,
        ).logits[0, len(self.prefix) - 1:]
        return F.cross_entropy(logits.float(), labels)


def aligned_gradient(acoustic, pcm, row, evidence):
    indices, target, weights = (part.cuda() for part in evidence)
    logits = acoustic.logits(pcm, row)
    transcript = acoustic.loss(logits, row)
    posterior = logits.log_softmax(-1).index_select(0, indices)
    divergence = F.kl_div(posterior, target, reduction="none", log_target=True).sum(-1)
    local = (weights * divergence).sum() / weights.sum().clamp_min(1.)
    gradient, = torch.autograd.grad(transcript + .7 * local, pcm)
    return float(transcript.detach()), gradient


def dual_update(acoustic, whisper, model, row, evidence, tokens, verify=False):
    original = row.take.stock.cuda()
    changed = model(original[None])[0]
    with torch.no_grad():
        output, excitation = acoustic.render(changed, row.seed)
    pcm = output.detach().clone().requires_grad_(True)
    ctc_loss, ctc = aligned_gradient(acoustic, pcm, row, evidence)
    whisper_loss = whisper.loss(pcm, tokens)
    whisper_grad, = torch.autograd.grad(whisper_loss * WHISPER_GRADIENT_SCALE, pcm)
    whisper_grad = whisper_grad / WHISPER_GRADIENT_SCALE
    losses = (ctc_loss, float(whisper_loss.detach()))
    del pcm, whisper_loss
    ctc_norm, whisper_norm = ctc.norm(), whisper_grad.norm()
    norms = torch.stack((ctc_norm, whisper_norm))
    if not (norms.isfinite() & (norms > 0)).all():
        raise ValueError(f"Invalid frozen recognizer gradient for {row.take.key}: {norms.tolist()}")
    # Give both recognizers the same directional contribution while preserving the CTC step scale.
    cosine = torch.dot(ctc / ctc_norm, whisper_grad / whisper_norm)
    signal = (ctc + whisper_grad * (ctc_norm / whisper_norm)) / 2
    decoded = acoustic.decode(changed, excitation.clone())
    if verify:
        torch.testing.assert_close(decoded.detach(), output, atol=0, rtol=0)
    delta = changed - original
    regularity = .1 * delta.square().mean() + .03 * delta.diff().abs().mean()
    torch.autograd.backward((decoded, regularity), (signal, torch.ones_like(regularity)))
    if any(param.grad is None or not param.grad.isfinite().all() for param in model.parameters()):
        raise ValueError(f"Invalid dual-recognizer mel gradient for {row.take.key}")
    return {"ctc": losses[0], "whisper": losses[1], "gradient_cosine": float(cosine)}


def load_aligned(directory, fold, *, device="cuda"):
    checkpoint = fold["checkpoint"]
    path = verified_file(directory, checkpoint["file"], checkpoint["sha256"])
    weights = load_file(path)
    module = FullWordResidual(weights["mean"], weights["scale"])
    module.load_state_dict(weights)
    return module.eval().to(device)


@torch.no_grad()
def score(acoustic, whisper, aligned, model, held, tokens, archive, proofs, actor):
    results = []
    for row in held:
        stock = row.take.stock.cuda()[None]
        candidate = model(stock)
        cut = stock.shape[-1] // 2
        assert model(stock, 0.) is stock
        torch.testing.assert_close(model(stock[..., :cut]), candidate[..., :cut], atol=2e-6, rtol=1e-5)
        arms = {}
        for name, mel in (("stock", stock), ("aligned", aligned(stock)), ("dual", candidate)):
            pcm, _ = acoustic.render(mel[0], row.seed)
            if not results and name == "stock":
                proof = write_waveform(proofs / f"{actor}.wav", pcm[None], mel.shape[-1])
                if proof["sha256"] != archive[row.take.key][1]:
                    raise ValueError(f"Original native stock PCM changed for {row.take.key}")
            logits = acoustic.logits(pcm, row)
            decoded = acoustic.processor.tokenizer.decode(logits.argmax(-1).tolist()).strip()
            edits, count = word_error_counts(row.text, decoded)
            arms[name] = {"ctc_loss": float(acoustic.loss(logits, row)), "decoded": decoded,
                          "whisper_loss": float(whisper.loss(pcm, tokens[row.take.key])), "edits": edits}
        results.append({"id": row.take.key, "registered_text": row.text, "words": count, "arms": arms})
        print(f"Dual recognizer held {actor} {len(results)}/{len(held)}", flush=True)
    return results


def fit(acoustic, whisper, model, rows, evidence, tokens, seed):
    support = Counter(row.take.actor for row in rows)
    distribution = torch.tensor([support[row.take.actor] ** -.5 for row in rows])
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008)
    history = []
    for step in range(UPDATES):
        row = rows[int(torch.multinomial(distribution, 1, generator=generator))]
        optimizer.zero_grad(set_to_none=True)
        measured = dual_update(acoustic, whisper, model, row, evidence[row.take.key],
                               tokens[row.take.key], verify=step == 0)
        optimizer.step()
        history.append({"id": row.take.key, **measured})
        if (step + 1) % 3 == 0:
            print(f"Dual recognizer updates {step + 1}/{UPDATES} CTC {measured['ctc']:.4f}, "
                  f"Whisper {measured['whisper']:.4f}, cosine {measured['gradient_cosine']:.4f}", flush=True)
    return history


def train(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("Use the exact declared GPU lease")
    torch.set_num_threads(2)
    render = read_manifest(args.root / "rendered.json", args.root / "render-evidence.sha256")
    registration = read_pinned(args.root / "registration.json", render["registration_sha256"])
    public = read_manifest(args.public / "teacher.json", args.public / "teacher-evidence.sha256")
    previous = read_manifest(args.aligned / "fit/fit.json", args.aligned / "evidence.sha256")
    seed, takes = input_rows(args.root, args.extended, args.ears)
    acoustic = FullAcousticPath(registration, args.aligner, args.aligner_sha256, args.gpu, args.memory_mib)
    whisper = WhisperTeacher(args.public / "teacher", public)
    windows, archive = prepared_inputs(args, acoustic, takes)
    supported = anchors(args.root, args.extended, args.ears)
    args.out.mkdir(mode=0o700)
    proofs = args.out / "stock-parity"
    proofs.mkdir(mode=0o700)
    longest = max(windows, key=lambda row: row.take.stock.shape[-1])
    tokens = {row.take.key: whisper.targets(row.text) for row in windows}
    write_json(args.out / "ready.json", {"pid": os.getpid(), "gpu": args.gpu,
                                         "max_frames": longest.take.stock.shape[-1]})
    with torch.no_grad():
        pcm, _ = acoustic.render(longest.take.stock.cuda(), longest.seed)
        frontend_error = whisper.verify_frontend(pcm)
    evidence = {}
    for row in windows:
        evidence[row.take.key] = teacher(acoustic, row, supported[row.take.key])
        print(f"Dual recognizer teacher {len(evidence)}/{len(windows)}", flush=True)
    actors = sorted(previous["folds"])
    folds = {}
    for actor in actors:
        fold = previous["folds"][actor]
        held = [row for row in windows if row.take.actor == actor]
        scripts = {row.take.script for row in held}
        fitting = [row for row in windows if row.take.actor != actor and row.take.script not in scripts]
        if ({row.take.key for row in fitting} != set(fold["training"])
                or {row.take.key for row in held} != {item["id"] for item in fold["held"]}):
            raise ValueError(f"Speaker and script split changed for {actor}")
        aligned = load_aligned(args.aligned / "fit", fold)
        model = load_aligned(args.aligned / "fit", fold)
        if not folds:
            dual_update(acoustic, whisper, model, longest, evidence[longest.take.key],
                        tokens[longest.take.key], verify=True)
            model.zero_grad(set_to_none=True)
            print(f"Dual recognizer preflight passed, max frontend drift {frontend_error:.3g}, "
                  f"peak reserved {torch.cuda.max_memory_reserved() / 1024 ** 2:.0f} MiB", flush=True)
        history = fit(acoustic, whisper, model, fitting, evidence, tokens, seed)
        measured = score(acoustic, whisper, aligned, model, held, tokens, archive, proofs, actor)
        path = args.out / f"{actor}-dual.safetensors"
        save_file({key: value.cpu().contiguous() for key, value in model.state_dict().items()}, path,
                  metadata={"scope": "native HiFT complete waveform dual-recognizer diagnostic"})
        stats = {arm: {"edits": sum(row["arms"][arm]["edits"] for row in measured),
                       "mean_ctc_loss": sum(row["arms"][arm]["ctc_loss"] for row in measured) / len(measured),
                       "mean_whisper_loss": sum(row["arms"][arm]["whisper_loss"] for row in measured) / len(measured)}
                 for arm in ("stock", "aligned", "dual")}
        folds[actor] = {"training": fold["training"], "held": measured, "steps": history, "statistics": stats,
                        "words": sum(row["words"] for row in measured),
                        "checkpoint": {"file": path.name, "sha256": digest(path)}}
        print(f"Dual recognizer fitting folds {len(folds)}/{len(actors)}", flush=True)
    write_json(args.out / "fit.json", {"teacher": public["revision"], "frontend_max_error": frontend_error,
                                     "takes": len(windows), "updates_per_fold": UPDATES, "folds": folds,
                                     "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024 ** 2})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "extended", "out", "aligner", "public", "aligned"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ears", nargs=2, type=Path, required=True)
    parser.add_argument("--aligner-sha256", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    train(parser.parse_args())
