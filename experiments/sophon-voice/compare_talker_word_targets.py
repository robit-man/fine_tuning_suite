"""Check whether a measured word clock improves matched native Talker target fitting."""

import argparse
import os
from pathlib import Path

from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from fit_talker_code_targets import emit, fit, warp_frames
from training_suite.training.sophon_voice.analysis_encoder import native_scale
from training_suite.training.sophon_voice.decoder_alignment import _load_adapter


def score(adapter, seed, scale, labels, steps, rate):
    with torch.no_grad():
        initial = emit(adapter, seed, len(labels))[0]
        initial_count = int((initial.argmax(dim=-1) == labels).sum())
    fitted = fit(adapter, seed, scale, labels, None, steps, rate, 0.)
    with torch.no_grad():
        scores = emit(adapter, fitted, len(labels))[0]
        return {"seed_codes_exact": initial_count,
                "fitted_codes_exact": int((scores.argmax(dim=-1) == labels).sum()),
                "fit_cross_entropy": F.cross_entropy(scores, labels).item(),
                "normalized_adjustment_rms": ((fitted - seed) / scale).square().mean().sqrt().item()}


def run(args):
    pairs = {row["id"]: row for row in read_pinned(args.pairs, args.pairs_sha256)}
    alignment = read_pinned(args.clock, args.clock_sha256)
    split = read_pinned(args.split, args.split_sha256)
    audit = read_pinned(args.audit, args.audit_sha256)
    if alignment["pairs_sha256"] != args.pairs_sha256 or split["pairs_sha256"] != args.pairs_sha256:
        raise ValueError("clock and registered speaker folds must match the same paired targets")
    groups = {name: split["groups"][name] for name in ("train", "validation")}
    assigned = {case: group for group, cases in groups.items() for case in cases}
    if (set(assigned) != set(pairs) or sum(map(len, groups.values())) != len(pairs)
            or {pairs[case]["speaker"] for case in groups["validation"]}
            & {pairs[case]["speaker"] for case in groups["train"]}):
        raise ValueError("registered split must cover every pair with disjoint speakers")
    if {row["id"] for row in alignment["rows"]} != set(pairs) or len(alignment["rows"]) != len(pairs):
        raise ValueError("clock completeness differs from the registered pairs")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("target comparison requires its exact broker-scoped GPU")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 /
                                              torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(20261206)
    torch.set_num_threads(2)
    _, scale = native_scale(args.snapshot / "talker220/model.safetensors", audit)
    scale = scale.cuda()
    adapter = _load_adapter(args.upstream, args.snapshot / "e2/config.json", args.snapshot / "e2/model.safetensors",
                            audit, torch.device("cuda"))
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    records = []
    order = sorted(alignment["rows"], key=lambda row: (assigned[row["id"]] != "validation", row["id"]))
    with (args.out / "progress.jsonl").open("x", buffering=1) as ledger:
        for item in order:
            case = item["id"]
            pair = pairs[case]
            row = {"id": case, "status": item["status"], "group": assigned[case], "code_count": pair["target_codes"]}
            if item["status"] == "screened":
                native, features = (Path(pair[name]) for name in ("native_latent_file", "human_features"))
                if (digest(native) != pair["native_latent_sha256"] or digest(features) != pair["human_features_sha256"]
                        or pair["speaker"] != item["speaker"]):
                    raise ValueError(f"source identity changed for {case}")
                seed = load_file(native, device="cuda")["frames"].float()
                labels = load_file(features, device="cuda")["speech_token"].flatten().long()
                if seed.shape != (pair["native_frames"], len(scale)) or labels.numel() != pair["target_codes"]:
                    raise ValueError(f"unexpected latent geometry for {case}")
                control = F.interpolate(seed.T[None], size=pair["target_frames"], mode="linear",
                                        align_corners=True)[0].T.contiguous()
                candidate = warp_frames(seed, item["native_frame_map"], pair["target_frames"])
                row["duration_linear"] = score(adapter, control, scale, labels, args.steps, args.rate)
                row["word_anchored"] = score(adapter, candidate, scale, labels, args.steps, args.rate)
            records.append(row)
            print(json.dumps(row, allow_nan=False), file=ledger, flush=True)
    write_json(args.out / "summary.json", {"scope": "Per-utterance held-output code fit with frozen native adapter",
              "clock_sha256": args.clock_sha256, "pairs_sha256": args.pairs_sha256, "split_sha256": args.split_sha256,
              "audit_sha256": args.audit_sha256, "steps": args.steps, "rate": args.rate, "gpu": args.gpu,
              "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2, "rows": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pairs", "clock", "split", "audit"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    for name in ("upstream", "snapshot", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--rate", type=float, default=.055)
    args = parser.parse_args()
    if not 1 <= args.steps <= 36 or not 0 < args.rate <= .2 or args.memory_mib <= 0:
        parser.error("invalid target fit budget")
    run(args)
