"""Fit and render uniform and word-weighted native targets for contextual pronunciation."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

from safetensors.torch import load_file, save
import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from fit_icsi_native_lexical_targets import render_target
from fit_shared_talker import verify_capture_model
from fit_talker_code_targets import emit, fit
from prepare_talker_codec_alignment import minimum_talker_frames
from training_suite.training.sophon_voice.analysis_encoder import _atomic, native_scale
from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.decoder_alignment import _load_adapter


ARMS = ("duration-seed", "uniform", "word-weighted")


def load_panel(args):
    panel = read_pinned(args.selection, args.selection_sha256)
    source = read_pinned(args.native / "source.json", args.native_source_sha256)
    capture = read_pinned(args.native / "summary.json", panel["native_summary_sha256"])
    cases = panel["cases"]
    native = capture["rows"]
    if (source["audit_sha256"] != args.audit_sha256 or source["voice_sha256"] != args.audit_data["conditioning"]["sha256"]
            or source["arm"] != "stock" or not capture["planned"] == capture["completed"] == capture["replay_exact"]
            == len(cases) == len(native)):
        raise ValueError("Training targets require the complete original Talker capture and replay")
    render_cases = []
    for case, row in zip(cases, native, strict=True):
        codec = Path(case["codec_file"])
        latent = args.selection.parent / case["native_latent"]
        if (case["id"] != row["id"] or not row["native_replay_exact"] or row["language"] != "en"
                or latent.resolve() != (args.native / f'{case["id"]}.safetensors').resolve()
                or case["latent_sha256"] != row["latent_sha256"] or digest(latent) != row["latent_sha256"]
                or digest(codec) != case["codec_file_sha256"]):
            raise ValueError(f'Contextual target lineage changed for {case["id"]}')
        render_cases.append({**case, "reference": row["tagged_text"], "split": "train"})
    args.native_summary_sha256 = panel["native_summary_sha256"]
    return render_cases, native


def metrics(adapter, frames, labels, focus):
    with torch.no_grad():
        logits, _, _ = emit(adapter, frames, len(labels))
        losses = F.cross_entropy(logits, labels, reduction="none")
        correct = logits.argmax(dim=-1) == labels
        return {"codes": len(labels), "code_exact": int(correct.sum()), "focus_codes": int(focus.sum()),
                "focus_code_exact": int(correct[focus].sum()), "outside_codes": int((~focus).sum()),
                "outside_code_exact": int(correct[~focus].sum()), "mean_nll": float(losses.mean()),
                "focus_nll": float(losses[focus].mean()), "outside_nll": float(losses[~focus].mean())}


def fit_panel(args, cases):
    _, scale = native_scale(args.model / "talker220/model.safetensors", args.audit_data)
    scale = scale.cuda()
    adapter = _load_adapter(args.upstream, args.model / "e2/config.json", args.model / "e2/model.safetensors",
                            args.audit_data, torch.device("cuda"))
    args.out.mkdir(mode=0o700, exist_ok=args.resume)
    contract = {"selection_sha256": args.selection_sha256, "native_summary_sha256": args.native_summary_sha256,
                "native_source_sha256": args.native_source_sha256, "audit_sha256": args.audit_sha256,
                "optimizer_sha256": digest(Path(__file__).with_name("fit_talker_code_targets.py")),
                "script_sha256": digest(Path(__file__)), "steps": args.steps, "rate": args.rate,
                "word_weight": args.word_weight, "seed": args.seed, "torch_version": torch.__version__}
    contract_path = args.out / "contract.json"
    if args.resume:
        if json.loads(contract_path.read_bytes()) != contract:
            raise ValueError("Resume requires the original contextual fit contract")
    else:
        write_json(contract_path, contract)
    (args.out / "ready").touch()
    rows = []
    for number, case in enumerate(cases, 1):
        key = case["id"]
        receipt = args.out / f"{key}.json"
        if receipt.is_file():
            row = json.loads(receipt.read_bytes())
            if (row["id"] != key or tuple(row["arms"]) != ARMS
                    or any(digest(args.out / item["file"]) != item["sha256"] for item in row["arms"].values())):
                raise ValueError(f"Existing contextual fit receipt changed for {key}")
        else:
            original = load_file(args.native / f"{key}.safetensors", device="cuda")["frames"].float()
            labels = load_file(case["codec_file"], device="cuda")["speech_token"].flatten().long()
            indices = case["word_code_indices"]
            if (len(labels) != case["code_count"] or not 0 < len(indices) < len(labels)
                    or sorted(set(indices)) != indices or indices[0] < 0 or indices[-1] >= len(labels)
                    or labels.min() < 0 or labels.max() >= adapter.emb.num_embeddings):
                raise ValueError(f"Invalid human target codes or focus indices for {key}")
            target_count = minimum_talker_frames(len(labels))
            anchor = F.interpolate(original.T[None], size=target_count, mode="linear", align_corners=True)[0].T.contiguous()
            focus = torch.zeros_like(labels, dtype=torch.bool)
            focus[indices] = True
            weights = torch.ones_like(labels, dtype=torch.float32)
            weights[focus] = args.word_weight
            arms = {}
            for arm in ARMS:
                fitted = anchor if arm == "duration-seed" else fit(
                    adapter, anchor, scale, labels, None, args.steps, args.rate, 0.,
                    code_weights=weights if arm == "word-weighted" else None,
                )
                file = args.out / f"{key}-{arm}.safetensors"
                _atomic(file, lambda stream: stream.write(save({"frames": fitted.cpu().contiguous()})))
                arms[arm] = {"file": file.name, "sha256": digest(file), "frames": len(fitted),
                             **metrics(adapter, fitted, labels, focus)}
            row = {"id": key, "focus": case["focus"], "role": case["role"], "arms": arms,
                   "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2}
            payload = (json.dumps(row, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
            _atomic(receipt, lambda stream: stream.write(payload))
        rows.append(row)
        by_arm = {name: (item["focus_code_exact"], item["outside_code_exact"]) for name, item in row["arms"].items()}
        print(f"{number}/{len(cases)} {key} {by_arm}", flush=True)
    summary = {**contract, "rows": rows, "scope": "Training-only inverse fits targeting known original human speech codes",
               "peak_reserved_mib": max(row["peak_reserved_mib"] for row in rows)}
    output = args.out / "summary.json"
    if output.is_file():
        if json.loads(output.read_bytes()) != summary:
            raise ValueError("Existing contextual fit summary changed")
    else:
        payload = (json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
        _atomic(output, lambda stream: stream.write(payload))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "render"))
    for name in ("selection", "audit", "model", "upstream", "native", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("selection-sha256", "audit-sha256", "native-source-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--rate", type=float, default=.055)
    parser.add_argument("--word-weight", type=float, default=4.)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--fit-summary-sha256")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.phase == "render" and (not args.fit or not args.fit_summary_sha256 or args.resume):
        parser.error("Rendering requires a sealed fit and a fresh output directory")
    if args.steps < 1 or not 0 < args.rate <= .2 or not 1 < args.word_weight <= 16:
        parser.error("Invalid contextual inverse-fit objective")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("Contextual fits require the broker-scoped device")
    capacity = torch.cuda.get_device_properties(0).total_memory
    if not 0 < args.memory_mib * 1024**2 <= capacity:
        raise ValueError("CUDA limit exceeds the leased device")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / capacity)
    torch.manual_seed(args.seed)
    args.audit_data = read_pinned(args.audit, args.audit_sha256)
    if _verified_sources(args.upstream, args.audit_data["source_revision"]) != args.audit_data["upstream_sources"]:
        raise ValueError("The original Talker sources changed")
    verify_capture_model(args.model, args.audit_data, None)
    cases, native = load_panel(args)
    if args.phase == "fit":
        fit_panel(args, cases)
    else:
        render_target(args, cases, native)


if __name__ == "__main__":
    main()
