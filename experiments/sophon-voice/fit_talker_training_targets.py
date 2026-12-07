"""Recover native frame targets for the disjoint human Talker training cohort."""

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save
from torch.nn import functional as F

from fit_talker_code_targets import emit, fit
from hift_reference_oracle import sha256, verify
from training_suite.training.sophon_voice.analysis_encoder import _atomic, _json, native_scale
from training_suite.training.sophon_voice.decoder_alignment import _load_adapter


def run(args):
    verify(args.pairs, args.pairs_sha256)
    verify(args.audit, args.audit_sha256)
    pairs = json.loads(args.pairs.read_text())
    audit = json.loads(args.audit.read_text())
    if (not pairs or len({pair["id"] for pair in pairs}) != len(pairs)
            or any(not pair["id"].replace("-", "").isalnum() for pair in pairs)):
        raise ValueError("expected unique training pair IDs")
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or not args.gpu.startswith("GPU-")
            or torch.cuda.device_count() != 1):
        raise RuntimeError("training target fit requires its exact broker-scoped GPU")
    capacity = torch.cuda.get_device_properties(0).total_memory
    if not 0 < args.memory_mib * 1024**2 <= capacity:
        raise ValueError("invalid CUDA memory budget")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / capacity)
    torch.manual_seed(args.seed)
    _, scale = native_scale(args.snapshot / "talker220/model.safetensors", audit)
    scale = scale.cuda()
    adapter = _load_adapter(args.upstream, args.snapshot / "e2/config.json",
                            args.snapshot / "e2/model.safetensors", audit, torch.device("cuda"))
    args.out.mkdir(mode=0o700, exist_ok=args.resume)
    contract = {"scope": "training-only per-utterance native Talker frame targets, frozen shared weights",
                "pairs_sha256": args.pairs_sha256, "audit_sha256": args.audit_sha256,
                "fit_sha256": sha256(Path(__file__).with_name("fit_talker_code_targets.py")),
                "script_sha256": sha256(Path(__file__)), "steps": args.steps, "rate": args.rate, "seed": args.seed}
    source = args.out / "contract.json"
    if args.resume:
        if json.loads(source.read_text()) != contract:
            raise ValueError("training target resume requires the original fit contract")
    else:
        _json(source, contract)
    _json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    records = []
    for pair in pairs:
        identifier = pair["id"]
        frames_out = args.out / f"{identifier}.safetensors"
        state = args.out / f"{identifier}.json"
        if state.is_file():
            receipt = json.loads(state.read_text())
            verify(frames_out, receipt["fitted_sha256"])
            if receipt["pair"] != pair:
                raise ValueError(f"paired target changed on resume: {identifier}")
            records.append(receipt)
            continue
        if len(pair["text_alignment"]["duration_aligned_cursors"]) != pair["target_frames"]:
            raise ValueError(f"missing duration-aligned cursor per frame: {identifier}")
        native, features = (Path(pair[key]) for key in ("native_latent_file", "human_features"))
        verify(native, pair["native_latent_sha256"])
        verify(features, pair["human_features_sha256"])
        seed = load_file(native, device="cuda")["frames"].float()
        labels = load_file(features, device="cuda")["speech_token"].flatten().long()
        if (seed.shape != (pair["native_frames"], len(scale)) or not torch.isfinite(seed).all()
                or labels.shape != (pair["target_codes"],) or not labels.numel()
                or int(labels.min()) < 0 or int(labels.max()) >= adapter.emb.num_embeddings):
            raise ValueError(f"invalid native frames or measured speech codes: {identifier}")
        resized = F.interpolate(seed.T[None], size=pair["target_frames"], mode="linear", align_corners=True)
        anchor = resized[0].T.contiguous()
        fitted = fit(adapter, anchor, scale, labels, None, args.steps, args.rate, 0.)
        with torch.no_grad():
            logits = [emit(adapter, frames, len(labels))[0] for frames in (anchor, fitted)]
            before, after = (int((values.argmax(dim=-1) == labels).sum()) for values in logits)
        _atomic(frames_out, lambda stream: stream.write(save({"frames": fitted.cpu().contiguous()})))
        record = {"pair": pair, "seed_code_exact": before, "fitted_code_exact": after,
                  "fitted_file": frames_out.name, "fitted_sha256": sha256(frames_out)}
        _json(state, record)
        records.append(record)
        print(f"{len(records)}/{len(pairs)} {identifier} {before}->{after}/{len(labels)}", flush=True)
    _json(args.out / "summary.json", {
        **contract, "completed": len(records), "target_codes": sum(record["pair"]["target_codes"] for record in records),
        "seed_code_exact": sum(record["seed_code_exact"] for record in records),
        "fitted_code_exact": sum(record["fitted_code_exact"] for record in records), "rows": records,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pairs", "audit", "upstream", "snapshot", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("pairs-sha256", "audit-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--rate", type=float, default=.055)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.steps <= 96 or not 0 < args.rate <= .2:
        parser.error("invalid fit budget")
    run(args)


if __name__ == "__main__":
    main()
