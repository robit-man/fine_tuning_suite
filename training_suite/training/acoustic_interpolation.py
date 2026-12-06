"""Interpolate pinned same-ABI affine acoustic checkpoints on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
from safetensors.numpy import load, save

from training_suite.training.omni_encoder_bridge import BRIDGE_SCHEMA, Qwen3AFinalProjectorConfig

SCHEMA = "robit.sophon-affine-interpolation.v1"
TRAINING_SCHEMA = "robit.sophon-connector-state.v1"
CHECKPOINT_SCHEMA = "robit.sophon-native-acoustic-smoke.v1"
QWEN4_CHECKPOINT_SCHEMA = "robit.qwen4-native-acoustic-connector-checkpoint.v1"
PRISM_CONTINUATION_SCHEMA = "robit.prism-native-auditory-fit.v1"
WEIGHTS = "bridge.safetensors"
CONFIG = "bridge_config.json"
MODEL_PINS = ("model_revision", "model_config_sha256", "donor_config_sha256", "audio_projector_sha256")
FEATURE_FIELDS = {
    "donor_config_sha256", "audio_projector_sha256", "processor_sha256", "capture", "torch",
    "cuda_compute_capability", "transformers", "dtype", "sample_rate_hz",
}


@dataclass(frozen=True)
class CheckpointPin:
    path: Path
    weights_sha256: str
    config_sha256: str


@dataclass(frozen=True)
class NativeRecipePin:
    path: Path
    sha256: str


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_hex(value: str, length: int = 64) -> None:
    if not isinstance(value, str) or not re.fullmatch(rf"[0-9a-f]{{{length}}}", value):
        raise ValueError(f"expected {length}-digit lowercase hexadecimal fingerprint")


def _pinned_bytes(path: Path, digest: str) -> bytes:
    _check_hex(digest)
    value = path.read_bytes()
    if _digest(value) != digest:
        raise ValueError(f"checkpoint file does not match its pinned SHA-256: {path}")
    return value


def _normalized_features(provenance: dict) -> tuple[dict, str]:
    raw = dict(provenance["feature_extractor"])
    sha = raw.pop("sha256")
    _check_hex(sha)
    if _digest(json.dumps(raw, sort_keys=True).encode()) != sha:
        raise ValueError("feature extractor does not match its fingerprint")
    # This field describes resampling for the earlier teacher rows only.
    raw.pop("teacher_resampler", None)
    if (raw.keys() != FEATURE_FIELDS or raw["capture"] != "before_second_projection"
            or raw["sample_rate_hz"] != 16_000
            or any(raw[key] != provenance[key] for key in ("donor_config_sha256", "audio_projector_sha256"))):
        raise ValueError("invalid affine input feature ABI")
    _check_hex(raw["processor_sha256"])
    return raw, sha


def _read_affine_config(pin: CheckpointPin) -> tuple[dict, dict]:
    payload = json.loads(_pinned_bytes(pin.path / CONFIG, pin.config_sha256))
    if payload["schema"] != BRIDGE_SCHEMA or payload["frozen_model_weights_included"] is not False:
        raise ValueError("expected a compact encoder bridge checkpoint")
    config = payload["bridge"]
    source, target = config["source_width"], config["target_width"]
    if (type(source) is not int or type(target) is not int
            or config != Qwen3AFinalProjectorConfig(source, target).to_dict()):
        raise ValueError("expected the exact Qwen3A affine projector architecture")
    return payload, config


def _training_state(payload: dict, checkpoint_schema: str) -> dict:
    manifest = payload["manifest"]
    training = manifest["training"]
    steps = training["steps"]
    if (manifest["schema"] != checkpoint_schema or training["schema"] != TRAINING_SCHEMA
            or not steps or any(type(row["step"]) is not int or row["step"] != i for i, row in enumerate(steps, 1))):
        raise ValueError("expected a complete ordered endpoint training receipt")
    return training


def _read_affine_weights(pin: CheckpointPin, config: dict) -> dict[str, np.ndarray]:
    source, target = config["source_width"], config["target_width"]
    arrays = load(_pinned_bytes(pin.path / WEIGHTS, pin.weights_sha256))
    expected = {"projection.weight": (target, source), "projection.bias": (target,)}
    if arrays.keys() != expected.keys():
        raise ValueError("unexpected tensors in compact affine projector")
    for name, shape in expected.items():
        value = arrays[name]
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"{name} must have shape {shape} and finite float32 values")
    return arrays


def _read_endpoint(pin: CheckpointPin) -> tuple[dict, dict, dict, dict[str, np.ndarray]]:
    payload, config = _read_affine_config(pin)
    training = _training_state(payload, CHECKPOINT_SCHEMA)
    provenance = training["provenance"]
    _check_hex(provenance["model_revision"], 40)
    if payload["manifest"]["base_revision"] != provenance["model_revision"]:
        raise ValueError("checkpoint model revisions disagree")
    for key in (*MODEL_PINS[1:], "corpus_sha256"):
        _check_hex(provenance[key])
    _check_hex(training["input_sha256"])
    features, feature_sha = _normalized_features(provenance)
    endpoint = {
        "weights_sha256": pin.weights_sha256, "config_sha256": pin.config_sha256,
        "training_updates": len(training["steps"]), "training_input_sha256": training["input_sha256"],
        "training_corpus_sha256": provenance["corpus_sha256"], "feature_extractor_sha256": feature_sha,
        "initial_connector": provenance["initial_connector"],
    }
    abi = {key: provenance[key] for key in MODEL_PINS} | {"features": features}
    return config, abi, endpoint, _read_affine_weights(pin, config)


def _read_native_pair(parent: CheckpointPin, continuation: CheckpointPin, recipe: NativeRecipePin):
    """Verify the archived Prism initializer, profile and native donor feature contract."""
    raw_recipe = json.loads(_pinned_bytes(recipe.path, recipe.sha256))
    if raw_recipe["schema"] != PRISM_CONTINUATION_SCHEMA:
        raise ValueError("expected a Prism native auditory continuation recipe")
    inputs = raw_recipe["inputs"]
    if inputs.keys() != {"retention", "profile", "pairs", "features"}:
        raise ValueError("the native recipe must pin retention, profile, pairs and acoustic features")
    archived = {role: json.loads(_pinned_bytes(Path(pin["path"]), pin["sha256"])) for role, pin in inputs.items()}
    retention = archived["retention"]
    profile = archived["profile"]
    features = archived["features"]
    initializer = Path(retention["initial_connector"]).resolve(strict=True)
    ancestors = {Path(path).resolve(): value for path, value in retention["sha256"].items()}
    if (initializer != parent.path.resolve() or initializer != Path(profile["connector"]).resolve()
            or ancestors.get(initializer / WEIGHTS) != parent.weights_sha256
            or ancestors.get(initializer / CONFIG) != parent.config_sha256):
        raise ValueError("native continuation does not descend from the exact pinned initializer")
    if (archived["pairs"]["schema"] != "robit.prism-auditory-pair-fit.v1"
            or features["manifest_sha256"] != inputs["pairs"]["sha256"]
            or features["audio_items"] != len(archived["pairs"]["audio"])
            or features["provenance"]["features"] != "native_omni_before_proj2"
            or features["provenance"]["resampling"] != "suite_read_resampled"
            or features["provenance"]["donor"] != profile["donor_safetensors"]
            or features["extractor_sha256"] != _digest(json.dumps(features["provenance"], sort_keys=True).encode())):
        raise ValueError("native continuation feature provenance differs from its pinned donor and pair set")
    codec = {name: profile["qwen4"][name] for name in ("tokenizer_sha256", "encoder_sha256")}
    for fingerprint in codec.values():
        _check_hex(fingerprint)
    if "adapter" in profile["qwen4"]:
        raise ValueError("native continuation requires the frozen, pinned Qwen4 trunk")
    parent_export, config = _read_affine_config(parent)
    continuation_export, continuation_config = _read_affine_config(continuation)
    if config != continuation_config:
        raise ValueError("native acoustic checkpoint ABI mismatch")
    left_training = _training_state(parent_export, QWEN4_CHECKPOINT_SCHEMA)
    right_training = _training_state(continuation_export, QWEN4_CHECKPOINT_SCHEMA)
    left_recipe = parent_export["manifest"]["recipe_sha256"]
    _check_hex(left_recipe)
    if (left_training["input_sha256"] != left_recipe
            or continuation_export["manifest"]["recipe_sha256"] != recipe.sha256
            or right_training["input_sha256"] != recipe.sha256
            or len(right_training["steps"]) != raw_recipe["updates"]):
        raise ValueError("native endpoint training receipts differ from the pinned continuation recipe")
    abi = {
        "native_profile_sha256": inputs["profile"]["sha256"],
        "model_config_sha256": _digest((Path(profile["model"]) / "config.json").read_bytes()),
        "native_codec": codec,
        "features": features["provenance"],
        "feature_extractor_sha256": features["extractor_sha256"],
    }

    def endpoint(pin, training):
        return {"weights_sha256": pin.weights_sha256, "config_sha256": pin.config_sha256,
                "training_updates": len(training["steps"]), "training_input_sha256": training["input_sha256"]}

    return (config, abi, endpoint(parent, left_training), endpoint(continuation, right_training),
            _read_affine_weights(parent, config), _read_affine_weights(continuation, config))


def _parse_alpha(raw: str) -> tuple[str, np.float32]:
    try:
        decimal = Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError("mixing weight must be a finite decimal between zero and one") from exc
    if not decimal.is_finite() or not 0 < decimal < 1:
        raise ValueError("mixing weight must be a finite decimal between zero and one")
    weight = np.float32(float(decimal))
    if not 0 < weight < 1:
        raise ValueError("mixing weight rounds to an endpoint in float32")
    return format(decimal.normalize(), "f"), weight


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def interpolate(
    parent: CheckpointPin, continuation: CheckpointPin, alphas: list[str], output: Path, *,
    native_recipe: NativeRecipePin | None = None,
) -> dict:
    """Stage compact control checkpoints from a pinned parent and its continuation."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    parsed = [_parse_alpha(raw) for raw in alphas]
    if not parsed or len({weight for _, weight in parsed}) != len(parsed):
        raise ValueError("at least one distinct float32 mixing weight is required")
    if native_recipe is None:
        config, abi, left, parent_arrays = _read_endpoint(parent)
        right_config, right_abi, right, continuation_arrays = _read_endpoint(continuation)
        if right["initial_connector"] != left["weights_sha256"]:
            raise ValueError("continuation does not descend from the pinned parent checkpoint")
        if config != right_config or abi != right_abi:
            raise ValueError("affine checkpoint architecture, model, donor, or feature ABI mismatch")
    else:
        config, abi, left, right, parent_arrays, continuation_arrays = _read_native_pair(parent, continuation, native_recipe)
    if left["weights_sha256"] == right["weights_sha256"]:
        raise ValueError("parent and continuation have identical pinned weights")

    identity = {"schema": SCHEMA, "qualification": "diagnostic selection control", "abi": abi,
                "parent": left, "continuation": right, "dtype": "float32"}
    revision = {"base_revision": abi["model_revision"]} if "model_revision" in abi else {}
    receipt = {**identity, "candidates": []}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staged = Path(temporary) / "candidates"
        staged.mkdir(mode=0o700)
        for label, weight in sorted(parsed, key=lambda pair: pair[1]):
            name = f"alpha-{label}"
            destination = staged / name
            destination.mkdir(mode=0o700)
            tensors = {k: (np.float32(1) - weight) * v + weight * continuation_arrays[k]
                       for k, v in parent_arrays.items()}
            if not all(np.isfinite(value).all() for value in tensors.values()):
                raise ValueError("interpolation produced a nonfinite tensor")
            weights = save(tensors, metadata={"schema": BRIDGE_SCHEMA})
            (destination / WEIGHTS).write_bytes(weights)
            mixing = {"continuation_fraction": label, "continuation_fraction_float32": float(weight)}
            _write_json(destination / CONFIG, {
                "schema": BRIDGE_SCHEMA, "bridge": config, "frozen_model_weights_included": False,
                "manifest": {**identity, **revision, **mixing},
            })
            receipt["candidates"].append({"directory": name, **mixing, "weights_sha256": _digest(weights),
                                          "config_sha256": _digest((destination / CONFIG).read_bytes())})
        _write_json(staged / "receipt.json", receipt)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staged.rename(output)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for stem in ("parent", "continuation"):
        parser.add_argument(f"--{stem}", type=Path, required=True)
        parser.add_argument(f"--{stem}-weights-sha256", required=True)
        parser.add_argument(f"--{stem}-config-sha256", required=True)
    parser.add_argument("--alpha", action="append", required=True, help="Continuation coefficient; repeat for multiple mixtures")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-recipe", type=Path, help="Pinned Prism native auditory continuation recipe")
    parser.add_argument("--native-recipe-sha256")
    args = parser.parse_args()
    if bool(args.native_recipe) != bool(args.native_recipe_sha256):
        parser.error("--native-recipe and --native-recipe-sha256 must be provided together")
    parent = CheckpointPin(args.parent, args.parent_weights_sha256, args.parent_config_sha256)
    continuation = CheckpointPin(args.continuation, args.continuation_weights_sha256, args.continuation_config_sha256)
    recipe = NativeRecipePin(args.native_recipe, args.native_recipe_sha256) if args.native_recipe else None
    try:
        receipt = interpolate(parent, continuation, args.alpha, args.output, native_recipe=recipe)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"affine interpolation failed: {exc}\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
