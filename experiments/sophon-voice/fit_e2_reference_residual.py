"""Fit bounded per-utterance E2 residuals to measured human mel features."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import wave

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from hift_reference_oracle import HOP, SAMPLE_RATE, sha256, verify


def differentiate_chunk(stream, new_mu, *, recompute):
    """Replay the original two-step solve with cached past state and live gradients."""
    length = new_mu.shape[-1]
    offset = stream.P + (stream.n * stream.ch) % max(stream.ch, stream.noise.shape[-1] - stream.P - stream.ch)
    x = stream.noise[:, :, offset:offset + length].float()
    context = stream.chunks[-stream.left:]
    mu = torch.cat([stream.mur, *(past_mu for _, past_mu in context), new_mu], dim=-1)
    cond = torch.zeros_like(mu)
    cond[:, :, :stream.P] = stream.mr
    for step in range(stream.nt):
        t = stream.ts[step:step + 1]
        full_x = torch.cat([stream.pstates[step], *(values[step] for values, _ in context), x], dim=-1)

        def velocity(value, mu_value, t=t):
            stream._t = t
            return stream._vel(value, mu_value, cond, stream.P, len(context), length)

        result = checkpoint(velocity, full_x, mu, use_reentrant=False) if recompute else velocity(full_x, mu)
        x = x + (stream.ts[step + 1] - stream.ts[step]) * result
    return x


def render_codes(stream, conditioning):
    """Advance the original stream only after eager parity checks on each chunk."""
    pieces = []
    with torch.no_grad():
        for chunk in conditioning.split(stream.ch, dim=-1):
            mirror = differentiate_chunk(stream, chunk, recompute=False)
            actual = stream.gen(chunk)
            torch.testing.assert_close(mirror, actual, rtol=1e-5, atol=1e-6)
            pieces.append(actual)
    return torch.cat(pieces, dim=-1)


def fit_residual(stream, conditioning, target, *, cap, scale, steps, rate):
    """Use the exact frozen acoustic projection, with the original residual bound."""
    chunks = []
    residuals = []
    for mu, gold in zip(conditioning.split(stream.ch, dim=-1), target.split(stream.ch, dim=-1), strict=True):
        parameter = torch.zeros_like(mu, requires_grad=True)
        optimizer = torch.optim.Adam([parameter], lr=rate)
        best_loss = float("inf")
        best_residual = None
        for step in range(steps + 1):
            optimizer.zero_grad()
            correction = cap * torch.tanh(parameter)
            predicted = differentiate_chunk(stream, mu + correction, recompute=True)
            spectral = (predicted - gold).abs().mean()
            amplitude = (correction / scale).square().mean()
            smooth = (correction.diff(dim=-1) / scale).square().mean() if correction.shape[-1] > 1 else amplitude * 0
            loss = spectral + .03 * amplitude + .01 * smooth
            value = float(loss.detach())
            if value < best_loss:
                best_residual = correction.detach().clone()
                best_loss = value
            if step != steps:
                loss.backward()
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    raise RuntimeError("missing or invalid gradient through the frozen E2 solve")
                optimizer.step()
        if best_residual is None:
            raise RuntimeError("oracle fitted no finite residual")
        with torch.no_grad():
            adjusted = mu + best_residual
            check = differentiate_chunk(stream, adjusted, recompute=False)
            actual = stream.gen(adjusted)
            torch.testing.assert_close(check, actual, rtol=1e-5, atol=1e-6)
        chunks.append(actual)
        residuals.append(best_residual)
    return torch.cat(chunks, dim=-1), torch.cat(residuals, dim=-1)


def native_residual_scale(adapter, capture, rows=16):
    """Measure a regularizer scale on the existing immutable native-generated control."""
    from safetensors.torch import load_file

    inventory = json.loads((capture / "summary.json").read_bytes())["rows"]
    clips = []
    with torch.no_grad():
        for row in sorted(inventory, key=lambda item: item["id"])[:rows]:
            file = capture / f"{row['id']}.safetensors"
            verify(file, row["latent_sha256"])
            frames = load_file(file, device="cuda")["frames"]
            for start, end, first, last in row["native_adapter_plans"]:
                _, _, residual = adapter(frames[None, start:end].float())
                left, right = (first - start) * 8, (last - start) * 8
                keep = (torch.arange(first * 4, last * 4, device=frames.device) % 26 != 25).repeat_interleave(2)
                clips.append(residual[:, left:right, :][:, keep, :].cpu().reshape(-1))
    values = torch.cat(clips)
    return {
        "clips": min(rows, len(inventory)), "values": values.numel(),
        "rms": values.square().mean().sqrt().item(), "abs_p95": values.abs().quantile(.95).item(),
        "abs_p99": values.abs().quantile(.99).item(),
    }


def qualified_inputs(args):
    for line in args.inputs.read_text().splitlines():
        digest, pathname = line.split("  ", 1)
        verify(Path(pathname), digest)
    previous = json.loads((args.hift_reference / "renders/run.json").read_bytes())
    corpus_path = Path(previous["corpus"])
    verify(corpus_path, previous["corpus_sha256"])
    rows = json.loads(corpus_path.read_bytes())["samples"]
    lookup = {row["id"]: row for row in rows if row["split"] == "dev" and row["language"] == "en"}
    pairs = json.loads(args.selection.read_bytes())
    if len(pairs) != 12 or len({pair["target"] for pair in pairs}) != len(pairs):
        raise ValueError("expected the 12 frozen human code-control pairs")
    selections = []
    for pair in pairs:
        row, reference = lookup[pair["target"]], lookup[pair["reference"]]
        if (row["speaker_id"] != reference["speaker_id"] or row["speaker_id"] != pair["speaker"]
                or row["session_id"] == reference["session_id"] or row["text_verbatim"] == reference["text_verbatim"]
                or row["session_id"] != pair["target_session"] or reference["session_id"] != pair["reference_session"]):
            raise ValueError("human oracle selection altered its same-speaker different-chapter pairing")
        selections.append((row, reference))
    return corpus_path.parent, selections


def load_enrollment(path, corpus, items):
    """Verify the exact previously rendered same-speaker enrollment alternatives."""
    if path is None:
        return {row["id"]: [ref] for row, ref in items}
    source = json.loads(path.read_bytes())
    if set(source) != {row["id"] for row, _ in items}:
        raise ValueError("enrollment selection does not cover exactly the fitted targets")
    candidates = {row["id"]: row for row in json.loads(corpus.read_bytes())["samples"]}
    selected = {}
    for row, ref in items:
        entries = source[row["id"]]
        if len(entries) != 3 or entries[0]["id"] != ref["id"] or len({entry["id"] for entry in entries}) != 3:
            raise ValueError("enrollment must keep the original reference and match its two alternatives")
        references = []
        for entry in entries:
            choice = candidates[entry["id"]]
            if (choice["speaker_id"] != row["speaker_id"] or choice["split"] != row["split"]
                    or choice["session_id"] == row["session_id"] or choice["text_verbatim"] == row["text_verbatim"]
                    or entry["session"] != choice["session_id"] or entry["sha256"] != choice["audio"]["sha256"]):
                raise ValueError("enrollment is outside the matched speaker, split or independent chapters")
            references.append(choice)
        selected[row["id"]] = references
    return selected


def load_frozen_decoder(args):
    scope = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if scope != args.gpu or not scope.startswith("GPU-") or "," in scope or torch.cuda.device_count() != 1:
        raise RuntimeError("the fit requires its exact broker-scoped GPU")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(args.seed)
    revision = subprocess.check_output(["git", "-C", args.upstream, "rev-parse", "HEAD"], text=True).strip()
    if revision != args.upstream_revision:
        raise ValueError("upstream revision changed")
    os.environ.update(SOPHON_MODEL_DIR=str(args.snapshot), E2V2_KVC="0", E2V2_CFG="0", SOPHON_MAX_REF_SECONDS="12")
    sys.path.insert(0, str(args.upstream))
    from sophon_expressive.e2_model import load_all
    from sophon_expressive.e2v2_stream import Stream, _PS

    source = args.upstream / "e2e/plugin/sophon_realtime/clone.py"
    spec = importlib.util.spec_from_file_location("audited_sophon_clone", source)
    clone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clone)
    Stream.use_graph = False
    adapter, decoder, speaker, hift, config = load_all("cuda")
    if config["soft_g"] != 0 or config["cfg"] != 0 or config["res_cap"] <= 0:
        raise ValueError("the oracle requires the original hard-code E2 setup and its residual cap")
    for module in (adapter, decoder, speaker, hift):
        module.eval().requires_grad_(False)
    return adapter, decoder, speaker, hift, config, Stream, _PS, clone


@torch.no_grad()
def human_features(corpus, row, frontend, extract):
    path = (corpus / row["audio"]["path"]).resolve(strict=True)
    if not path.is_relative_to(corpus.resolve()):
        raise ValueError("oracle input is outside its admitted corpus")
    verify(path, row["audio"]["sha256"])
    return path, extract(str(path), str(frontend))


@torch.no_grad()
def code_conditioning(features, adapter):
    codes = features["speech_token"].cuda().long()
    if not codes.numel() or int(codes.min()) < 0 or int(codes.max()) >= adapter.emb.num_embeddings:
        raise ValueError("human codes are outside the released decoder inventory")
    mu = adapter.pla(adapter.emb(codes)).repeat_interleave(2, dim=1).transpose(1, 2).float()
    measured = features["speech_feat"].transpose(1, 2).cuda().float()
    if measured.shape != mu.shape:
        raise ValueError("human timing does not match the released decoder cadence")
    return mu, measured, codes


def write_waveform(path, waveform, mel_frames):
    import numpy as np

    if waveform.shape != (1, HOP * mel_frames) or not torch.isfinite(waveform).all():
        raise RuntimeError("original HiFT returned invalid PCM in a human residual trial")
    audio = waveform.squeeze(0).mul(32768).round().clamp(-32768, 32767).cpu().numpy().astype("<i2")
    with wave.open(str(path), "wb") as stream_out:
        stream_out.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        stream_out.writeframes(audio.tobytes())
    return {"file": path.name, "sha256": sha256(path), "samples": len(audio)}


def run(args):
    from safetensors.torch import save_file

    corpus, items = qualified_inputs(args)
    admitted = json.loads((args.hift_reference / "renders/run.json").read_bytes())
    enrollment = load_enrollment(args.enrollment_selection, Path(admitted["corpus"]), items)
    adapter, decoder, speaker, hift, config, stream_type, prompt_cache, clone = load_frozen_decoder(args)
    stats = native_residual_scale(adapter, args.native_capture)
    if stats["rms"] <= 0:
        raise RuntimeError("native residual calibration produced no signal")

    output = args.out
    output.mkdir(mode=0o700)
    arms = ["centroid_codes", "centroid_refit"] if args.enrollment_selection else ["human_codes", "human_oracle_residual"]
    contract = {
        "scope": "frozen 2-step E2, per-utterance correction against measured reference features",
        "gpu_uuid": args.gpu, "source_revision": args.upstream_revision, "model_revision": args.snapshot.name,
        "inputs_sha256": sha256(args.inputs), "cases": [item["id"] for item, _ in items],
        "sample_rate_hz": SAMPLE_RATE, "mel_hop_samples": HOP, "arms": arms,
        "steps_per_chunk": args.steps, "rate": args.rate, "seed": args.seed, "decoder_steps": 2,
        "frozen_weights": True, "native_residual_stats": stats, "residual_cap": config["res_cap"],
    }
    if args.enrollment_selection:
        contract["enrollment_selection_sha256"] = sha256(args.enrollment_selection)
    (output / "run.json").write_text(json.dumps(contract, indent=2) + "\n")

    with (output / "waveforms.jsonl").open("x", encoding="utf-8", buffering=1) as ledger:
        for index, (row, reference) in enumerate(items, 1):
            _, ref = human_features(corpus, reference, args.frontend, clone.from_clip)
            prompt, ref_mel, _ = code_conditioning(ref, adapter)
            path, features = human_features(corpus, row, args.frontend, clone.from_clip)
            mu, target, codes = code_conditioning(features, adapter)
            with torch.no_grad():
                enrollment_vector = F.normalize(ref["embedding"].cuda().float(), dim=-1)
                if args.enrollment_selection:
                    vectors = [enrollment_vector]
                    for item in enrollment[row["id"]][1:]:
                        _, extra = human_features(corpus, item, args.frontend, clone.from_clip)
                        vectors.append(F.normalize(extra["embedding"].cuda().float(), dim=-1))
                    enrollment_vector = F.normalize(torch.stack(vectors).mean(dim=0), dim=-1)
                identity = speaker(enrollment_vector)
                prompt_cache.clear()
                stream = stream_type(decoder, prompt, ref_mel, identity, ch=16, left=12, nt=2, cfg=0)
            start = perf_counter()
            baseline_mel = render_codes(stream, mu)
            baseline_elapsed = perf_counter() - start
            if index == 1:
                (output / "ready").touch()
            with torch.no_grad():
                fitted_stream = stream_type(decoder, prompt, ref_mel, identity, ch=16, left=12, nt=2, cfg=0)
            start = perf_counter()
            fitted_mel, residual = fit_residual(fitted_stream, mu, target, cap=config["res_cap"],
                                                scale=stats["rms"], steps=args.steps, rate=args.rate)
            fitted_elapsed = perf_counter() - start
            path_to_features = output / f"{row['id']}-fit.safetensors"
            save_file({"codes": codes.cpu(), "residual": residual.cpu().contiguous()}, path_to_features)
            candidate = {}
            for arm, features, elapsed in zip(contract["arms"], (baseline_mel, fitted_mel), (baseline_elapsed, fitted_elapsed), strict=True):
                torch.cuda.manual_seed(args.seed + index)
                waveform, _ = hift.inference(features, finalize=True)
                wav = output / f"{row['id']}-{arm}.wav"
                candidate[arm] = {**write_waveform(wav, waveform, target.shape[-1]),
                                  "source_log_mel_mae": (target - features).abs().mean().item(), "render_s": elapsed}
            witness = {"id": row["id"], "speaker": row["speaker_id"], "reference": row["text_verbatim"],
                       "source": str(path), "source_sha256": row["audio"]["sha256"], "source_samples": row["audio"]["frames"],
                       "features_sha256": sha256(path_to_features), "residual_rms": residual.square().mean().sqrt().item(),
                       "residual_abs_max": residual.abs().max().item(), "arms": candidate}
            print(json.dumps(witness, ensure_ascii=False), file=ledger)
            print(f"{index}/{len(items)} {row['id']} loss {candidate[arms[0]]['source_log_mel_mae']:.3f} -> "
                  f"{candidate[arms[1]]['source_log_mel_mae']:.3f}", flush=True)
    (output / "completed").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "upstream", "snapshot", "frontend", "native-capture", "hift-reference", "selection", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--upstream-revision", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--enrollment-selection", type=Path, help="Use the pinned three-clip E2 enrollment selection")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--rate", type=float, default=.04)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    if not 1 <= args.steps <= 32 or not 0 < args.rate <= .2 or args.memory_mib < 1:
        parser.error("require a bounded fit of 1–32 steps and a positive rate and memory budget")
    run(args)


if __name__ == "__main__":
    main()
