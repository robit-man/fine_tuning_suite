from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

AUDIO_BRIDGE_PROJECTOR_SCHEMA = "robit.qwen3a-audio-bridge-projector.v1"
HOUSEKEEPING_FIELDS = {
    "GGUF.version",
    "GGUF.tensor_count",
    "GGUF.kv_count",
    "general.architecture",
}


class AudioBridgeProjectorError(RuntimeError):
    """Raised when a target-vision plus Omni-audio projector cannot be assembled."""


def _require_dependencies():
    try:
        import gguf  # type: ignore
        import ml_dtypes  # type: ignore
        import numpy as np  # type: ignore
        from safetensors.torch import load_file
    except Exception as exc:  # pragma: no cover - environment guard
        raise AudioBridgeProjectorError(
            "assembly requires gguf, ml_dtypes, numpy, torch, and safetensors"
        ) from exc
    return gguf, ml_dtypes, np, load_file


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _field_value(field: Any) -> Any:
    return field.contents()


def _metadata(reader: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, field in reader.fields.items():
        try:
            result[key] = _field_value(field)
        except Exception:  # noqa: BLE001,S112 - third-party decoder errors vary
            continue
    return result


def _copy_tensor(writer: Any, tensor: Any, np: Any) -> None:
    writer.add_tensor(
        tensor.name,
        np.asarray(tensor.data),
        raw_dtype=tensor.tensor_type,
    )


def _merged_metadata(
    base: Any | None, donor: Any, target_name: str, audio_projection_width: int
) -> dict[str, tuple[Any, Any]]:
    merged: dict[str, tuple[Any, Any]] = {}
    gguf, _, _, _ = _require_dependencies()
    if base is not None:
        for key, field in base.fields.items():
            if key in HOUSEKEEPING_FIELDS or key == "clip.projector_type":
                continue
            try:
                merged[key] = (_field_value(field), field.types[0])
            except Exception:  # noqa: BLE001,S112 - preserve readable metadata only
                continue
        base_values = _metadata(base)
        vision_projector_type = base_values.get("clip.vision.projector_type")
        if not vision_projector_type:
            vision_projector_type = base_values.get("clip.projector_type")
        if not vision_projector_type:
            raise AudioBridgeProjectorError("base projector has no vision projector type")
        merged["clip.vision.projector_type"] = (
            vision_projector_type,
            gguf.GGUFValueType.STRING,
        )

    for key, field in donor.fields.items():
        if key.startswith("clip.audio.") or key == "clip.has_audio_encoder":
            try:
                merged[key] = (_field_value(field), field.types[0])
            except Exception:  # noqa: BLE001,S112 - preserve readable metadata only
                continue

    merged["general.name"] = (target_name, gguf.GGUFValueType.STRING)
    merged["clip.has_vision_encoder"] = (base is not None, gguf.GGUFValueType.BOOL)
    merged["clip.has_audio_encoder"] = (True, gguf.GGUFValueType.BOOL)
    merged["clip.audio.projector_type"] = ("qwen3a", gguf.GGUFValueType.STRING)
    merged["clip.audio.projection_dim"] = (
        audio_projection_width,
        gguf.GGUFValueType.UINT32,
    )
    merged["robit.audio_bridge.schema"] = (
        AUDIO_BRIDGE_PROJECTOR_SCHEMA,
        gguf.GGUFValueType.STRING,
    )
    return merged


def _load_bridge(checkpoint_dir: Path, load_file: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    config_path = checkpoint_dir / "bridge_config.json"
    weights_path = checkpoint_dir / "bridge.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise AudioBridgeProjectorError(
            "checkpoint directory must contain bridge_config.json and bridge.safetensors"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    bridge = config.get("bridge") or {}
    architecture = bridge.get("architecture")
    if architecture not in {"qwen3a-final-projector", "qwen3a-two-layer-projector"}:
        raise AudioBridgeProjectorError("checkpoint is not a deployable Qwen3A projector")
    state = load_file(str(weights_path), device="cpu")
    source_width = int(bridge["source_width"])
    target_width = int(bridge["target_width"])
    layers = {
        "projection.weight": ("mm.a.mlp.2.weight", (target_width, source_width)),
        "projection.bias": ("mm.a.mlp.2.bias", (target_width,)),
    }
    if architecture == "qwen3a-two-layer-projector":
        layers["input_projection.weight"] = (
            "mm.a.mlp.1.weight", (source_width, int(bridge["input_width"])),
        )
        layers["input_projection.bias"] = ("mm.a.mlp.1.bias", (source_width,))
    if set(state) != set(layers):
        raise AudioBridgeProjectorError(
            f"unexpected bridge tensors: expected {sorted(layers)}, got {sorted(state)}"
        )
    learned = {}
    for key, (native_name, shape) in layers.items():
        tensor = state[key].detach().cpu()
        if tuple(tensor.shape) != shape:
            raise AudioBridgeProjectorError(
                f"bridge tensor {key} shape {tuple(tensor.shape)} does not match {shape}"
            )
        if not tensor.isfinite().all().item():
            raise AudioBridgeProjectorError(f"bridge tensor {key} has non-finite values")
        learned[native_name] = tensor
    return learned, config


def build_audio_bridge_projector(
    *,
    base_projector_gguf: Path | None = None,
    omni_projector_gguf: Path,
    bridge_checkpoint: Path,
    out_gguf: Path,
    target_name: str,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export Omni audio with a trained projection and optional target-native vision."""
    gguf, ml_dtypes, np, load_file = _require_dependencies()
    base_path = base_projector_gguf.expanduser().resolve() if base_projector_gguf else None
    donor_path = omni_projector_gguf.expanduser().resolve()
    checkpoint = bridge_checkpoint.expanduser().resolve()
    out = out_gguf.expanduser().resolve()
    for path in (base_path, donor_path):
        if path is not None and not path.is_file():
            raise AudioBridgeProjectorError(f"projector does not exist: {path}")
    if out in (base_path, donor_path):
        raise AudioBridgeProjectorError("output must not overwrite an input projector")
    if out.exists() and not overwrite:
        raise AudioBridgeProjectorError(f"output already exists: {out}")

    learned, checkpoint_config = _load_bridge(checkpoint, load_file)
    base = gguf.GGUFReader(str(base_path), "r") if base_path is not None else None
    donor = gguf.GGUFReader(str(donor_path), "r")
    donor_metadata = _metadata(donor)
    if base is not None and not _metadata(base).get("clip.has_vision_encoder"):
        raise AudioBridgeProjectorError("base projector has no vision encoder")
    if not donor_metadata.get("clip.has_audio_encoder"):
        raise AudioBridgeProjectorError("Omni projector has no audio encoder")

    base_tensors = base.tensors if base is not None else ()
    base_names = {tensor.name for tensor in base_tensors}
    if any(name.startswith(("a.", "mm.a.")) for name in base_names):
        raise AudioBridgeProjectorError("base projector already contains audio tensors")
    donor_audio = [
        tensor
        for tensor in donor.tensors
        if tensor.name.startswith(("a.", "mm.a."))
        and tensor.name not in {"mm.a.mlp.2.weight", "mm.a.mlp.2.bias"}
    ]
    if not donor_audio or not any(tensor.name.startswith("a.") for tensor in donor_audio):
        raise AudioBridgeProjectorError("Omni projector has no reusable audio tower tensors")
    donor_names = {tensor.name for tensor in donor_audio}
    first_stage = {name for name in learned if name.startswith("mm.a.mlp.1.")}
    if first_stage - donor_names:
        raise AudioBridgeProjectorError("Omni projector is missing the trained first-stage slots")
    for tensor in donor_audio:
        if tensor.name in first_stage and tuple(tensor.shape) != tuple(reversed(learned[tensor.name].shape)):
            raise AudioBridgeProjectorError(f"trained shape does not match donor slot {tensor.name}")

    def write_learned(name: str) -> None:
        value = learned[name].float().numpy()
        if name.endswith(".weight"):
            writer.add_tensor(name, value.astype(ml_dtypes.bfloat16), raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            writer.add_tensor(name, value.astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)

    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    if partial.exists():
        partial.unlink()
    writer = gguf.GGUFWriter(str(partial), arch="clip")
    audio_projection_width = int(learned["mm.a.mlp.2.weight"].shape[0])
    for key, (value, value_type) in _merged_metadata(
        base, donor, target_name, audio_projection_width
    ).items():
        if isinstance(value, list) and not value:
            continue
        writer.add_key_value(key, value, value_type)

    for tensor in base_tensors:
        _copy_tensor(writer, tensor, np)
    for tensor in donor_audio:
        if tensor.name in base_names:
            raise AudioBridgeProjectorError(f"duplicate tensor name: {tensor.name}")
        if tensor.name in first_stage:
            write_learned(tensor.name)
        else:
            _copy_tensor(writer, tensor, np)
    write_learned("mm.a.mlp.2.weight")
    write_learned("mm.a.mlp.2.bias")
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    partial.replace(out)

    inspection = gguf.GGUFReader(str(out), "r")
    tensors = {tensor.name: tensor for tensor in inspection.tensors}
    for name, expected in learned.items():
        saved = tensors.get(name)
        if saved is None or tuple(saved.shape) != tuple(reversed(expected.shape)):
            raise AudioBridgeProjectorError(f"written projector tensor {name} failed shape validation")
    if _metadata(inspection).get("clip.audio.projection_dim") != audio_projection_width:
        raise AudioBridgeProjectorError("written audio projection width does not match its tensor")
    report = {
        "schema": AUDIO_BRIDGE_PROJECTOR_SCHEMA,
        "output": str(out),
        "size_bytes": out.stat().st_size,
        "sha256": _sha256(out),
        "base_projector": {
            "path": str(base_path),
            "size_bytes": base_path.stat().st_size,
            "sha256": _sha256(base_path),
            "tensor_count": len(base_tensors),
        } if base_path is not None else None,
        "omni_audio_donor": {
            "path": str(donor_path),
            "size_bytes": donor_path.stat().st_size,
            "sha256": _sha256(donor_path),
            "copied_tensor_count": len(donor_audio) - len(first_stage),
            "thinker_included": False,
            "vision_tensors_included": False,
        },
        "bridge": checkpoint_config["bridge"],
        "output_tensor_count": len(inspection.tensors),
        "modalities": ["vision", "audio"] if base is not None else ["audio"],
    }
    report_path = out.with_suffix(out.suffix + ".report.json")
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report["report"] = str(report_path)
    return report
