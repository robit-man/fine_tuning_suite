"""Compare decoder-aware auxiliary losses on frozen native-generated Sophon pairs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256 as digest
import importlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F

from training_suite.training.sophon_voice.analysis_encoder import (
    AnalysisEncoder, _atomic, _batch, _json, native_scale, read_native_pairs,
)
from training_suite.training.sophon_voice.audit import _verified_sources, sha256

_WEIGHTS = {"latent": (0., 0.), "conditioning": (1., 0.), "conditioning-codes": (1., .05)}
_SCHEMA = "robit.sophon-voice-decoder-alignment.v1"


@dataclass(frozen=True)
class AdapterWindow:
    start: int
    stop: int
    first: int
    last: int


def read_windows(plans: list, frame_count: int) -> tuple[AdapterWindow, ...]:
    """Recover the emitted span and its native left/right adapter context."""
    if not isinstance(plans, list) or not plans:
        raise ValueError("native adapter plan is missing")
    windows = []
    previous = 0
    for plan in plans:
        if not isinstance(plan, list) or len(plan) != 4 or any(type(x) is not int for x in plan):
            raise ValueError("malformed native adapter plan")
        start, stop, first, last = plan
        if (first != previous or not 0 <= start <= first < last <= stop <= frame_count
                or stop - start > 30 or last - first > 2):
            raise ValueError("native adapter plan violates its emission coverage or window bounds")
        windows.append(AdapterWindow(start, stop, first, last))
        previous = last
    if previous != frame_count:
        raise ValueError("native adapter plan did not cover all frames")
    return tuple(windows)


def project_window(adapter: nn.Module, frames: Tensor, window: AdapterWindow) -> tuple[Tensor, Tensor]:
    """Project the exact original context and retain only emitted native rows."""
    if adapter.training or any(parameter.requires_grad for parameter in adapter.parameters()):
        raise ValueError("decoder-aware loss needs the frozen evaluation adapter")
    if frames.ndim != 2 or not 0 <= window.start <= window.first < window.last <= window.stop <= len(frames):
        raise ValueError("adapter window exceeds its native frame sequence")
    logits, mu, _ = adapter(frames[None, window.start:window.stop].float())
    count = window.stop - window.start
    if logits.ndim != 3 or logits.shape[::2] != (1, count * 4) or mu.shape != (1, 80, count * 8):
        raise ValueError("decoder adapter does not implement the pinned four-code/eight-mel interface")
    first, last = (window.first - window.start) * 4, (window.last - window.start) * 4
    retained = torch.arange(window.first * 4, window.last * 4, device=frames.device) % 26 != 25
    # Native Render.ad_apply removes global code 25 of each 26, together with its two mel rows.
    code_rows = logits[0, :, first:last].T[retained]
    conditioning = mu[0, :, first * 2:last * 2].T[retained.repeat_interleave(2)]
    return code_rows.float(), conditioning.float()


def auxiliary_losses(prediction: tuple[Tensor, Tensor], target: tuple[Tensor, Tensor]) -> dict[str, Tensor]:
    """Compare continuous hard-route conditioning and separate pre-argmax code logits."""
    logits, conditioning = prediction
    target_codes, target_conditioning = target
    if target_codes.shape != logits.shape[:1] or target_conditioning.shape != conditioning.shape:
        raise ValueError("target adapter rows do not align with the predicted emitted rows")
    return {
        "conditioning": F.smooth_l1_loss(conditioning, target_conditioning),
        "codes": F.cross_entropy(logits, target_codes),
        "code_accuracy": (logits.argmax(dim=-1) == target_codes).float().mean(),
    }


def _load_adapter(upstream: Path, config: Path, weights: Path, audit: dict, device: torch.device) -> nn.Module:
    if _verified_sources(upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("E2 adapter source differs from its immutable audit")
    for path, key in ((config, "e2/config.json"), (weights, "e2/model.safetensors")):
        if sha256(path) != audit["assets"][key]["sha256"]:
            raise ValueError(f"E2 adapter {key} differs from its audit")
    settings = json.loads(config.read_text(encoding="utf-8"))
    if settings["din"] != 5120 or settings["soft_g"] != 0:
        raise ValueError("experiment requires the pinned hard-code E2 adapter")
    sys.path.insert(0, str(upstream))
    try:
        original = importlib.import_module("sophon_expressive.e2_model")
    finally:
        sys.path.remove(str(upstream))
    if Path(original.__file__).resolve() != (upstream / "sophon_expressive/e2_model.py").resolve():
        raise ValueError("imported E2 module is outside the verified checkout")
    adapter = original.S2(
        nn.Embedding(6561, 80),
        original.PreLookaheadLayer(in_channels=80, channels=1024, pre_lookahead_len=3),
        settings,
    )
    with safe_open(str(weights), framework="pt", device="cpu") as source:
        adapter.load_state_dict({
            name.removeprefix("adapter."): source.get_tensor(name) for name in source.keys()
            if name.startswith("adapter.")
        }, strict=True)
    return adapter.to(device).eval().requires_grad_(False)


def _adapter_digest(adapter: nn.Module) -> str:
    fingerprint = digest()
    for name, tensor in adapter.state_dict().items():
        fingerprint.update(name.encode())
        fingerprint.update(tensor.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy())
    return fingerprint.hexdigest()


def fit(
    capture: Path, initial_fit: Path, audit_path: Path, talker_weights: Path, upstream: Path, e2_config: Path,
    e2_weights: Path, output: Path, *, device: torch.device, arm: str, epochs: int = 2,
    max_wall_minutes: float = 12.,
) -> dict:
    if arm not in _WEIGHTS or not 1 <= epochs <= 4 or not math.isfinite(max_wall_minutes) or not 0 < max_wall_minutes <= 30:
        raise ValueError("decoder alignment is bounded to registered arms, 1–4 epochs and at most 30 minutes")
    start = perf_counter()
    deadline = start + 60 * max_wall_minutes
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    previous = json.loads((initial_fit / "summary.json").read_text(encoding="utf-8"))
    checkpoint = initial_fit / "checkpoint.pt"
    initial_sha = sha256(checkpoint)
    if previous["audit_sha256"] != sha256(audit_path) or previous["checkpoint_sha256"] != initial_sha:
        raise ValueError("initial checkpoint or native audit changed")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    initial = saved["contract"]
    keys = ("train", "heldout", "summary_sha256", "source_sha256", "audit_sha256", "seed", "width")
    if any(initial[key] != previous[key] for key in keys):
        raise ValueError("initial analysis state differs from its summary")
    seed = initial["seed"]
    torch.manual_seed(seed)
    mean, scale = native_scale(talker_weights, audit)
    pairs, rejected, identity = read_native_pairs(capture, initial["summary_sha256"], audit, mean, scale, .25)
    if any(identity[key] != initial[key] for key in identity) or rejected != initial["replay_rejections"]:
        raise ValueError("analysis capture contract changed")
    admitted = {row.id: row for row in pairs}
    train, holdout = ([admitted[name] for name in initial[key]] for key in ("train", "heldout"))
    if (not train or not holdout or len(train) + len(holdout) != len(admitted)
            or len({item.id for item in [*train, *holdout]}) != len(admitted)
            or {item.group for item in train} & {item.group for item in holdout}):
        raise ValueError("decoder alignment split must match the complete frozen grouped cohort")
    records = json.loads((capture / "summary.json").read_text(encoding="utf-8"))["rows"]
    schedules = {row["id"]: read_windows(row["native_adapter_plans"], row["latent_shape"][0])
                 for row in records if row["id"] in admitted}
    adapter = _load_adapter(upstream, e2_config, e2_weights, audit, device)
    frozen_digest = _adapter_digest(adapter)
    model = AnalysisEncoder(mean, scale, initial["width"])
    model.load_state_dict(saved["model"], strict=True)
    if not torch.equal(model.mean, mean) or not torch.equal(model.scale, scale):
        raise ValueError("initial analysis model changed its native normalization")
    model.to(device)
    learning_rate = .0003
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, fused=False, foreach=False)
    coefficients = _WEIGHTS[arm]
    contract = {
        **initial, "schema": _SCHEMA, "device": str(device), "torch": str(torch.__version__),
        "bootstrap_code_sha256": initial["code_sha256"], "code_sha256": sha256(Path(__file__)),
        "initial_checkpoint_sha256": initial_sha, "frozen_e2_adapter_sha256": frozen_digest,
        "e2_weights_sha256": audit["assets"]["e2/model.safetensors"]["sha256"],
        "arm": arm, "learning_rate": learning_rate, "batch_size": 1, "epochs_planned": epochs,
        "weights": dict(latent=1., conditioning=coefficients[0], codes=coefficients[1]),
    }
    output.mkdir(mode=0o700)
    history = []
    child_checkpoint = output / "checkpoint.pt"

    def check_budget():
        if perf_counter() > deadline:
            raise TimeoutError("decoder alignment wall budget reached")

    def window_for(row, epoch):
        indices = schedules[row.id]
        index = int.from_bytes(digest(f"{seed}:{row.id}".encode()).digest()[:8], "little")
        return indices[(index + epoch) % len(indices)]

    teacher = {}

    def teacher_for(row, window):
        key = (row.id, window)
        if key not in teacher:
            with safe_open(str(capture / f"{row.id}.safetensors"), framework="pt", device="cpu") as source:
                frames = source.get_tensor("frames").to(device)
            with torch.no_grad():
                logits, mu = project_window(adapter, frames, window)
                teacher[key] = logits.argmax(dim=-1), mu
        return teacher[key]

    def loss_terms(row, epoch, use_decoder):
        features, targets, mask = _batch([row], device)
        prediction = model(features, mask)
        latent = F.mse_loss(prediction, targets)
        terms = {"latent": latent, "std_ratio": prediction.std() / targets.std().clamp_min(1.e-6)}
        if use_decoder:
            window = window_for(row, epoch)
            native = prediction[0] * model.scale + model.mean
            terms.update(auxiliary_losses(project_window(adapter, native, window), teacher_for(row, window)))
        return terms

    def run_holdout():
        cases = []
        model.eval()
        with torch.no_grad():
            for row in holdout:
                check_budget()
                # Keep the same fixed emitted window across all arms and epochs.
                window = window_for(row, -1)
                terms = loss_terms(row, -1, True)
                count = 4 * (window.last - window.first) - (4 * window.last // 26 - 4 * window.first // 26)
                cases.append({"id": row.id, "group": row.group,
                              "window": [window.start, window.stop, window.first, window.last],
                              "emitted_codes": count, "frames": len(row.target),
                              **{key: value.item() for key, value in terms.items()}})
        frames = sum(row["frames"] for row in cases)
        codes = sum(row["emitted_codes"] for row in cases)
        return {
            "normalized_mse": sum(row["latent"] * row["frames"] for row in cases) / frames,
            "mean_std_ratio": sum(row["std_ratio"] for row in cases) / len(cases),
            **{key: sum(row[key] * row["emitted_codes"] for row in cases) / codes
               for key in ("conditioning", "codes", "code_accuracy")},
            "rows": cases,
        }

    _json(output / "source.json", contract)
    _json(output / "ready.json", {"device": str(device), "arm": arm, "initial_checkpoint_sha256": initial_sha})
    try:
        check_budget()
        row = train[0]
        features, _, mask = _batch([row], device)
        native = model.native_frames(features, mask)[0].detach().requires_grad_(True)
        window = window_for(row, 0)
        terms = auxiliary_losses(project_window(adapter, native, window), teacher_for(row, window))
        norms = {
            key: torch.autograd.grad(terms[key], native, retain_graph=key == "conditioning")[0].norm().item()
            for key in ("conditioning", "codes")
        }
        if any(not math.isfinite(value) or value <= 0 for value in norms.values()):
            raise RuntimeError("decoder auxiliary gradient is missing or nonfinite at the selected native frame sequence")
        _json(output / "gradients.json", {"case": row.id,
                                        "window": [window.start, window.stop, window.first, window.last],
                                        "native_input_gradient_l2": norms, "adapter_gradients": 0})
        for epoch in range(epochs):
            model.train()
            order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
            total = 0.
            for index in order:
                check_budget()
                optimizer.zero_grad(set_to_none=True)
                sample = loss_terms(train[index], epoch, arm != "latent")
                loss = sample["latent"]
                if arm != "latent":
                    loss = loss + coefficients[0] * sample["conditioning"] + coefficients[1] * sample["codes"]
                if not torch.isfinite(loss):
                    raise ValueError("decoder alignment training produced a nonfinite loss")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                total += loss.item()
            result = {"epoch": epoch + 1, "mean_train_objective": total / len(train), **run_holdout()}
            history.append(result)
            _atomic(child_checkpoint, lambda stream: torch.save({
                "contract": contract, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1, "history": history,
            }, stream))
        if any(parameter.grad is not None for parameter in adapter.parameters()) or _adapter_digest(adapter) != frozen_digest:
            raise RuntimeError("frozen decoder adapter acquired gradients or changed weights")
        report = {
            **contract, "status": "synthetic_native_decoder_alignment", "epochs_completed": len(history),
            "scope": "Native-generated pair continuation. Decoder metrics sample one fixed emitted window per held-out case.",
            "waveform_qualification": "pending_hard_decoder_replay_and_independent_recognition",
            "native_input_gradient_l2": norms, "adapter_gradients": 0, "adapter_state_unchanged": True,
            "wall_seconds": perf_counter() - start,
            "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None,
            "checkpoint_sha256": sha256(child_checkpoint), "metrics": history[-1], "history": history,
        }
        _json(output / "summary.json", report)
        return report
    except (TimeoutError, KeyboardInterrupt):
        _json(output / "interrupted.json", {"epochs_completed": len(history)})
        raise


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "initial-fit", "audit", "talker-weights", "upstream", "e2-config", "e2-weights", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--arm", required=True, choices=_WEIGHTS)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--memory-mib", type=int)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-wall-minutes", type=float, default=12.)
    args = parser.parse_args(argv)
    try:
        if args.device == "cuda":
            if not args.gpu_uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid:
                raise ValueError("decoder alignment requires the exact leased CUDA UUID")
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            if torch.cuda.device_count() != 1 or not args.memory_mib:
                raise ValueError("decoder alignment requires one leased GPU and an explicit memory limit")
            fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
            if not 0 < fraction <= 1:
                raise ValueError("decoder alignment memory limit exceeds its lease device")
            torch.cuda.set_per_process_memory_fraction(fraction)
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(2)
        report = fit(
            args.capture, args.initial_fit, args.audit, args.talker_weights, args.upstream.resolve(strict=True),
            args.e2_config, args.e2_weights, args.output,
            device=torch.device(args.device), arm=args.arm, epochs=args.epochs, max_wall_minutes=args.max_wall_minutes,
        )
        print(json.dumps({key: value for key, value in report.items() if key not in {"metrics", "history"}}, indent=2))
    except (KeyError, OSError, RuntimeError, ValueError, KeyboardInterrupt) as error:
        parser.exit(1, f"Sophon voice decoder alignment: {error}\n")


if __name__ == "__main__":
    main()
