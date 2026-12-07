"""Compare shared low-rank Talker output updates with the frozen native worker."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
import json
import math
import os
from pathlib import Path
from random import Random
import sys

import torch
from safetensors.torch import load_file, save
from torch import Tensor, nn
from torch.nn import functional as F

from fit_talker_code_targets import emit
from hift_reference_oracle import sha256, verify
from training_suite.training.sophon_voice.analysis_encoder import _atomic, _json
from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.decoder_alignment import _load_adapter
from training_suite.training.sophon_voice.latent_targets import capture_targets, read_panel
from training_suite.training.sophon_voice.talker import projection_frame_delta, teacher_forced_frames


CODEC_WEIGHT = {"latent": 0.0, "latent-and-codec": 0.1}


@dataclass(frozen=True)
class Utterance:
    hidden: Tensor
    stock: Tensor
    fitted: Tensor
    labels: Tensor


def load_manifest(path: Path, expected: str) -> dict:
    verify(path, expected)
    return json.loads(path.read_bytes())


def split_rows(targets: dict, split: dict) -> dict[str, list]:
    rows = {row["pair"]["id"]: row for row in targets["rows"]}
    groups = {part: split["groups"][part] for part in ("train", "validation")}
    all_ids = groups["train"] + groups["validation"]
    if (targets["completed"] != len(all_ids) or len(set(all_ids)) != len(all_ids)
            or set(all_ids) != rows.keys() or targets["pairs_sha256"] != split["pairs_sha256"]
            or any(not group for group in groups.values())):
        raise ValueError("shared fit requires the complete registered training and validation cohorts")
    result = {part: [rows[identifier] for identifier in group] for part, group in groups.items()}
    train = {row["pair"]["speaker"] for row in result["train"]}
    validation = {row["pair"]["speaker"] for row in result["validation"]}
    if train & validation or any(row["pair"]["human_features_sha256"] != split["train_sources"][row["pair"]["id"]]
                                 for row in result["train"]):
        raise ValueError("shared fit speaker split or training source identity changed")
    return result


def verify_assets(model_dir: Path, audit: dict, *, talker_digest: str | None = None) -> None:
    for name, entry in audit["assets"].items():
        expected = entry["sha256"]
        if name == "voices/chelsie.safetensors":
            expected = audit["conditioning"]["sha256"]
        elif name == "talker220/model.safetensors" and talker_digest is not None:
            expected = talker_digest
        verify(model_dir / name, expected)


def base_loader_metadata(model_dir: Path) -> dict[str, str]:
    directory = model_dir / "base"
    files = {file.name: sha256(file) for file in sorted(directory.glob("*.json")) if file.is_file()}
    if not {"config.json", "tokenizer.json", "tokenizer_config.json"} <= files.keys():
        raise ValueError("native Talker imports require the base loader metadata")
    return files


@torch.no_grad()
def encode_utterance(row, target_dir, spec, compiler, model, tokenizer) -> Utterance:
    pair = row["pair"]
    filename = row["fitted_file"]
    if filename != f"{pair['id']}.safetensors" or Path(filename).name != filename:
        raise ValueError("unexpected cached frame filename")
    fitted_path = target_dir / filename
    feature_path = Path(pair["human_features"])
    verify(fitted_path, row["fitted_sha256"])
    verify(feature_path, pair["human_features_sha256"])
    fitted = load_file(fitted_path, device="cuda")["frames"].float()
    labels = load_file(feature_path, device="cuda")["speech_token"].flatten().long()
    clock = pair["text_alignment"]
    ids, cursors = clock["token_ids"], clock["duration_aligned_cursors"]
    device = fitted.device
    if (fitted.shape != (pair["target_frames"], model.mu.numel()) or not torch.isfinite(fitted).all()
            or labels.shape != (pair["target_codes"],) or not labels.numel()
            or len(cursors) != len(fitted) or any(not 0 <= cursor < len(ids) for cursor in cursors)
            or not 0 <= clock["register"] < model.reg.num_embeddings):
        raise ValueError("shared fit target does not match the native text and frame geometry")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        memory, token_count, offset, condition = compiler.prep(
            model, tokenizer, [""], ["en"], [{"ids": ids}],
        )[0]
        if token_count != len(ids) or offset != clock["text_context_length"]:
            raise ValueError("shared fit text conditioning differs from the captured native context")
        response = teacher_forced_frames(
            model, memory[None], torch.zeros((1, len(memory)), dtype=torch.bool, device=device),
            torch.tensor([offset], device=device), fitted[None],
            torch.ones((1, len(fitted)), dtype=torch.bool, device=device),
            torch.tensor([cursors], device=device), torch.tensor([clock["register"]], device=device),
            spec.sinus(len(fitted), model.bos.numel(), device), lookahead=spec.LA,
            condition=condition[None] if condition is not None else None,
        )
        hidden = response.hidden[0].float()
        stock = model.fm.sample(hidden, 0., model.fm.to_z(response.base_frames[0]))
    return Utterance(hidden, stock, fitted, labels)


class Projection(nn.Module):
    def __init__(self, width: int, channels: int, rank: int):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, channels, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden):
        return self.up(self.down(hidden))

    def merged_delta(self):
        return self.up.weight @ self.down.weight


def predict(projection, utterance, scale, tail):
    return utterance.stock + projection_frame_delta(projection(utterance.hidden), scale, tail)


@torch.no_grad()
def evaluate(projection, utterances, adapter, scale, tail):
    residual = lexical = 0.
    codes = exact = 0
    for utterance in utterances:
        predicted = utterance.stock if projection is None else predict(projection, utterance, scale, tail)
        residual += F.smooth_l1_loss(predicted / scale, utterance.fitted / scale).item()
        logits = emit(adapter, predicted, len(utterance.labels))[0]
        lexical += F.cross_entropy(logits, utterance.labels, reduction="sum").item()
        exact += int((logits.argmax(-1) == utterance.labels).sum())
        codes += len(utterance.labels)
    latent = residual / len(utterances)
    cross_entropy = lexical / codes
    return {"latent_huber": latent, "codec_cross_entropy": cross_entropy, "exact_codes": exact, "codes": codes,
            "selection_loss": latent + .1 * cross_entropy}


def fit_arm(name, args, dimensions, datasets, adapter, scale, tail):
    torch.manual_seed(args.seed)
    projection = Projection(*dimensions, args.rank).cuda()
    optimizer = torch.optim.AdamW(projection.parameters(), lr=args.rate)
    path = args.out / f"{name}.pt"
    epochs = []
    best = None
    if args.resume and path.is_file():
        state = torch.load(path, map_location="cuda", weights_only=True)
        projection.load_state_dict(state["projection"])
        optimizer.load_state_dict(state["optimizer"])
        epochs, best = state["epochs"], state["best"]
    for epoch in range(len(epochs), args.epochs):
        indices = list(range(len(datasets["train"])))
        Random(args.seed + epoch).shuffle(indices)
        for index in indices:
            utterance = datasets["train"][index]
            optimizer.zero_grad(set_to_none=True)
            predicted = predict(projection, utterance, scale, tail)
            loss = F.smooth_l1_loss(predicted / scale, utterance.fitted / scale)
            loss += .02 * ((predicted - utterance.stock) / scale).square().mean()
            if weight := CODEC_WEIGHT[name]:
                logits = emit(adapter, predicted, len(utterance.labels))[0]
                loss += weight * F.cross_entropy(logits, utterance.labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(projection.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        score = evaluate(projection, datasets["validation"], adapter, scale, tail)
        epochs.append({"epoch": epoch + 1, **score})
        if best is None or score["selection_loss"] < best["score"]["selection_loss"]:
            best = {"score": epochs[-1], "delta": projection.merged_delta().detach().cpu()}
        state = {"projection": projection.state_dict(), "optimizer": optimizer.state_dict(),
                 "epochs": epochs, "best": best}
        _atomic(path, lambda stream: torch.save(state, stream))
        print(json.dumps({"arm": name, **epochs[-1]}), flush=True)
    candidate = args.out / f"{name}.safetensors"
    if not torch.isfinite(best["delta"]).all() or not torch.count_nonzero(best["delta"]):
        raise RuntimeError(f"{name} projection is empty or nonfinite")
    _atomic(candidate, lambda stream: stream.write(save({"out.weight.delta": best["delta"].cpu().contiguous()})))
    return {"candidate": candidate.name, "sha256": sha256(candidate), "selected": best["score"], "epochs": epochs}


def train(args):
    audit = load_manifest(args.audit, args.audit_sha256)
    split = load_manifest(args.split, args.split_sha256)
    targets = load_manifest(args.targets, args.targets_sha256)
    if targets["audit_sha256"] != args.audit_sha256:
        raise ValueError("shared target weights do not match their original audit")
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or not args.gpu.startswith("GPU-")
            or torch.cuda.device_count() != 1):
        raise RuntimeError("the shared fit requires its exact broker-scoped GPU")
    capacity = torch.cuda.get_device_properties(0).total_memory
    if not 0 < args.memory_mib * 1024**2 <= capacity:
        raise ValueError("invalid shared fit CUDA budget")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / capacity)
    torch.manual_seed(args.seed)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("native Talker source differs from its immutable audit")
    verify_assets(args.model_dir, audit)
    sources = args.upstream / "sophon_expressive"
    sys.path.insert(0, str(sources))
    spec = importlib.import_module("talker220_model")
    compiler = importlib.import_module("talker220_engine")
    if any(Path(module.__file__).resolve().parent != sources.resolve() for module in (spec, compiler)):
        raise ValueError("Talker module imported outside of its pinned checkout")
    model, tokenizer = spec.load(str(args.model_dir), "cuda")
    model.eval().requires_grad_(False)
    adapter = _load_adapter(args.upstream, args.model_dir / "e2/config.json",
                            args.model_dir / "e2/model.safetensors", audit, torch.device("cuda"))
    args.out.mkdir(mode=0o700, exist_ok=args.resume)
    contract = {"scope": "speaker-disjoint shared Talker output projection under teacher forcing",
                "audit_sha256": args.audit_sha256, "targets_sha256": args.targets_sha256, "split_sha256": args.split_sha256,
                "script_sha256": sha256(Path(__file__)), "base_talker_sha256": audit["assets"]["talker220/model.safetensors"]["sha256"],
                "voice_sha256": audit["conditioning"]["sha256"], "rank": args.rank,
                "epochs": args.epochs, "learning_rate": args.rate, "seed": args.seed}
    path = args.out / "contract.json"
    if args.resume and json.loads(path.read_bytes()) != contract:
        raise ValueError("shared fit resume requires the original contract")
    _json(path, contract)
    groups = split_rows(targets, split)
    _json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    datasets = {part: [encode_utterance(row, args.targets.parent, spec, compiler, model, tokenizer) for row in rows]
                for part, rows in groups.items()}
    scale, tail = model.sd.detach().float(), model.fm.U[:, model.fm.K:].detach().float().contiguous()
    baseline = evaluate(None, datasets["validation"], adapter, scale, tail)
    print(json.dumps({"arm": "stock", **baseline}), flush=True)
    dimensions = model.out.in_features, model.out.out_features
    metrics = {name: fit_arm(name, args, dimensions, datasets, adapter, scale, tail) for name in CODEC_WEIGHT}
    _json(args.out / "summary.json", {**contract, "groups": {k: len(v) for k, v in groups.items()},
                                     "frozen_baseline": baseline, "arms": metrics})


def stage(args):
    torch.set_num_threads(2)
    audit = load_manifest(args.audit, args.audit_sha256)
    summary = load_manifest(args.fit_summary, args.fit_summary_sha256)
    if summary["audit_sha256"] != args.audit_sha256:
        raise ValueError("speech projection and base audit differ")
    verify_assets(args.model_dir, audit)
    base_metadata = base_loader_metadata(args.model_dir)
    candidate = summary["arms"][args.arm]
    projection = args.fit_summary.parent / candidate["candidate"]
    verify(projection, candidate["sha256"])
    values = load_file(args.model_dir / "talker220/model.safetensors")
    delta = load_file(projection)["out.weight.delta"]
    base = values["out.weight"]
    if delta.shape != base.shape or not torch.isfinite(delta).all():
        raise ValueError("projection delta differs from the audited Talker output ABI")
    values["out.weight"] = (base.float() + delta).to(base.dtype)
    if torch.equal(values["out.weight"], base):
        raise ValueError("projection does not change the native weight")
    args.out.mkdir(mode=0o700)
    # The engine imports the older Talker definition, which reads the base tokenizer at import.
    (args.out / "base").symlink_to((args.model_dir / "base").resolve(strict=True), target_is_directory=True)
    for name in audit["assets"]:
        dest = args.out / name
        dest.parent.mkdir(exist_ok=True)
        if name != "talker220/model.safetensors":
            dest.symlink_to((args.model_dir / name).resolve(strict=True))
    merged = args.out / "talker220/model.safetensors"
    _atomic(merged, lambda stream: stream.write(save(values)))
    _json(args.out / "overlay.json", {"arm": args.arm, "fit_summary_sha256": args.fit_summary_sha256,
                                     "delta_sha256": candidate["sha256"], "base_sha256": summary["base_talker_sha256"],
                                     "merged_sha256": sha256(merged), "voice_sha256": summary["voice_sha256"],
                                     "changed_tensor": "out.weight", "base_loader_metadata": base_metadata})


def capture(args):
    audit = load_manifest(args.audit, args.audit_sha256)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("native Talker source differs from its immutable audit")
    overlay = None
    if args.overlay_sha256:
        overlay = load_manifest(args.model_dir / "overlay.json", args.overlay_sha256)
        if (overlay["base_sha256"] != audit["assets"]["talker220/model.safetensors"]["sha256"]
                or overlay["voice_sha256"] != audit["conditioning"]["sha256"]
                or overlay["changed_tensor"] != "out.weight"
                or overlay["base_loader_metadata"] != base_loader_metadata(args.model_dir)):
            raise ValueError("native capture overlay differs from the verified voice and Talker ABI")
    verify_assets(args.model_dir, audit, talker_digest=overlay["merged_sha256"] if overlay else None)
    panel = read_panel(args.panel, args.panel_sha256)
    capture_targets(
        upstream=args.upstream, model_dir=args.model_dir, output=args.out, panel=panel, seed=args.seed,
        lease_gpu=args.gpu, memory_mib=args.memory_mib, max_audio_hours=.25, resume=args.resume, track_cursors=True,
        identity={"audit_sha256": args.audit_sha256, "panel_sha256": args.panel_sha256,
                  "overlay_sha256": args.overlay_sha256, "arm": overlay["arm"] if overlay else "stock",
                  "model": audit["model"], "upstream_commit": audit["source_revision"],
                  "voice_sha256": audit["conditioning"]["sha256"]},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    fit = commands.add_parser("train")
    stage_parser = commands.add_parser("stage")
    capture_parser = commands.add_parser("capture")
    for command in (fit, stage_parser, capture_parser):
        for name in ("audit", "model-dir", "out"):
            command.add_argument(f"--{name}", required=True, type=Path)
        command.add_argument("--audit-sha256", required=True)
    for command in (fit, capture_parser):
        command.add_argument("--upstream", required=True, type=Path)
        command.add_argument("--gpu", required=True)
        command.add_argument("--memory-mib", required=True, type=int)
        command.add_argument("--seed", default=20261206, type=int)
        command.add_argument("--resume", action="store_true")
    for name in ("targets", "split"):
        fit.add_argument(f"--{name}", required=True, type=Path)
    for name in ("targets-sha256", "split-sha256"):
        fit.add_argument(f"--{name}", required=True)
    fit.add_argument("--epochs", default=4, type=int)
    fit.add_argument("--rank", default=16, type=int)
    fit.add_argument("--rate", default=.0005, type=float)
    stage_parser.add_argument("--fit-summary", required=True, type=Path)
    stage_parser.add_argument("--fit-summary-sha256", required=True)
    stage_parser.add_argument("--arm", required=True, choices=CODEC_WEIGHT)
    capture_parser.add_argument("--panel", required=True, type=Path)
    capture_parser.add_argument("--panel-sha256", required=True)
    capture_parser.add_argument("--overlay-sha256")
    args = parser.parse_args()
    if args.command == "stage":
        stage(args)
    elif args.command == "capture":
        capture(args)
    else:
        if not 1 <= args.epochs <= 12 or not 1 <= args.rank <= 64 or not (math.isfinite(args.rate) and 0 < args.rate <= .01):
            parser.error("invalid shared fit budget")
        train(args)


if __name__ == "__main__":
    main()
