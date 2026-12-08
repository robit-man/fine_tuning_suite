"""Compare speaker enrollment with fixed human codes, E2 prompts, and residuals."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from fit_e2_reference_residual import (
    code_conditioning, human_features, load_frozen_decoder, qualified_inputs,
    render_codes, write_waveform,
)
from hift_reference_oracle import HOP, SAMPLE_RATE, sha256, verify


ARMS = ("reference_vector", "independent_centroid", "target_vector_oracle")


def independent_enrollment(target, reference, candidates):
    """Choose three digest-ranked same-speaker clips outside the target chapter."""
    eligible = [row for row in candidates
                if (row["speaker_id"] == target["speaker_id"] and row["split"] == target["split"]
                    and row["session_id"] != target["session_id"] and row["id"] != reference["id"]
                    and row["text_verbatim"] not in (target["text_verbatim"], reference["text_verbatim"])
                    and 60000 <= row["audio"]["frames"] <= 260000)]
    ordered = sorted(eligible, key=lambda row: (row["audio"]["sha256"], row["id"]))
    output = [reference]
    for row in ordered:
        if (any(row["audio"]["sha256"] == item["audio"]["sha256"] for item in output)
                or any(row["text_verbatim"] == item["text_verbatim"] for item in output)):
            continue
        output.append(row)
        if len(output) == 3:
            break
    if len(output) != 3:
        raise ValueError("three independent enrollment clips are required")
    return output


def run(args):
    from safetensors.torch import load_file

    corpus, items = qualified_inputs(args)
    source_run = json.loads((args.saved_fit / "run.json").read_bytes())
    if (not (args.saved_fit / "completed").is_file() or not source_run["frozen_weights"]
            or source_run["source_revision"] != args.upstream_revision or source_run["model_revision"] != args.snapshot.name
            or source_run["cases"] != [row["id"] for row, _ in items] or source_run["decoder_steps"] != 2):
        raise ValueError("enrollment ablation requires the matching frozen residual fit")
    args.seed = source_run["seed"]
    base_rows = {row["id"]: row for row in map(json.loads, (args.saved_fit / "waveforms.jsonl").read_text().splitlines())}
    base_corpus = json.loads((args.hift_reference / "renders/run.json").read_bytes())
    corpus_manifest = Path(base_corpus["corpus"])
    by_speaker = defaultdict(list)
    for row in json.loads(corpus_manifest.read_bytes())["samples"]:
        if row["language"] == "en" and row["split"] == "dev":
            by_speaker[row["speaker_id"]].append(row)
    enrollment = {row["id"]: independent_enrollment(row, ref, by_speaker[row["speaker_id"]]) for row, ref in items}

    adapter, decoder, speaker, hift, config, stream_type, prompt_cache, clone = load_frozen_decoder(args)
    args.out.mkdir(mode=0o700)
    contract = {
        "scope": "speaker enrollment ablation with fixed human codes, target-derived residual and reference prompt",
        "gpu_uuid": args.gpu, "source_revision": args.upstream_revision, "model_revision": args.snapshot.name,
        "inputs_sha256": sha256(args.inputs), "residual_ledger_sha256": sha256(args.saved_fit / "waveforms.jsonl"),
        "feature_fit_original": str(args.saved_fit), "sample_rate_hz": SAMPLE_RATE, "mel_hop_samples": HOP,
        "arms": list(ARMS), "seed": args.seed, "cases": source_run["cases"],
        "target_vector_contains_target_audio": True,
    }
    (args.out / "run.json").write_text(json.dumps(contract, indent=2) + "\n")
    (args.out / "selection.json").write_text(json.dumps({identifier: [
        {"id": row["id"], "session": row["session_id"], "sha256": row["audio"]["sha256"]}
        for row in rows] for identifier, rows in enrollment.items()}, indent=2) + "\n")

    features = {}

    def load_voice(row):
        identifier = row["id"]
        if identifier not in features:
            features[identifier] = human_features(corpus, row, args.frontend, clone.from_clip)
        return features[identifier]

    with (args.out / "waveforms.jsonl").open("x", encoding="utf-8", buffering=1) as ledger, torch.inference_mode():
        for index, (row, ref) in enumerate(items, 1):
            identifier = row["id"]
            saved = base_rows[identifier]
            _, prompt_voice = load_voice(ref)
            prompt_mu, prompt_mel, _ = code_conditioning(prompt_voice, adapter)
            source, target_voice = load_voice(row)
            mu, target, codes = code_conditioning(target_voice, adapter)
            latent = args.saved_fit / f"{identifier}-fit.safetensors"
            verify(latent, saved["features_sha256"])
            data = load_file(latent, device="cuda")
            correction = data["residual"]
            if (not torch.equal(codes, data["codes"]) or mu.shape != correction.shape
                    or not torch.isfinite(correction).all() or float(correction.abs().max()) > config["res_cap"]):
                raise ValueError("saved acoustic fit no longer matches the native code sequence or bounds")

            vectors = [F.normalize(load_voice(ref_row)[1]["embedding"].cuda().float(), dim=-1)
                       for ref_row in enrollment[identifier]]
            target_vector = F.normalize(target_voice["embedding"].cuda().float(), dim=-1)
            centroid = F.normalize(torch.stack(vectors).mean(dim=0), dim=-1)
            candidate = {}
            parity = {}
            for label, vec in zip(ARMS, (vectors[0], centroid, target_vector), strict=True):
                started = perf_counter()
                projected = speaker(vec)
                prompt_cache.clear()
                stream = stream_type(decoder, prompt_mu, prompt_mel, projected, ch=16, left=12, nt=2, cfg=0)
                mel = render_codes(stream, mu + correction)
                torch.cuda.manual_seed(args.seed + index)
                waveform, _ = hift.inference(mel, finalize=True)
                wav = args.out / f"{identifier}-{label}.wav"
                candidate[label] = {**write_waveform(wav, waveform, target.shape[-1]),
                                    "source_log_mel_mae": (target - mel).abs().mean().item(),
                                    "render_s": perf_counter() - started}
                if label == "reference_vector":
                    old = saved["arms"]["human_oracle_residual"]
                    parity = {"pcm_digest_matches": candidate[label]["sha256"] == old["sha256"],
                              "mel_error_abs_delta": abs(candidate[label]["source_log_mel_mae"] - old["source_log_mel_mae"])}
                    if parity["mel_error_abs_delta"] > 1e-5:
                        raise ValueError(f"reference-vector replay diverged from its source solve for {identifier}")

            evidence = {"id": identifier, "speaker": row["speaker_id"], "reference": row["text_verbatim"],
                        "source": str(source), "source_sha256": row["audio"]["sha256"], "source_samples": row["audio"]["frames"],
                        "reference_replay": parity, "input_cosines_to_target": {
                            "reference_vector": float((vectors[0] * target_vector).sum()),
                            "independent_centroid": float((centroid * target_vector).sum()),
                        }, "arms": candidate}
            print(json.dumps(evidence, ensure_ascii=False), file=ledger)
            print(f"{index}/{len(items)} {identifier} {parity}", flush=True)
            if index == 1:
                (args.out / "ready").touch()
    (args.out / "completed").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "upstream", "snapshot", "frontend", "hift-reference", "selection", "saved-fit", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--upstream-revision", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    args = parser.parse_args()
    if args.memory_mib < 1:
        parser.error("GPU memory budget must be positive")
    run(args)


if __name__ == "__main__":
    main()
