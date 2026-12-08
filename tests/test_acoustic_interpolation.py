import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from training_suite.training.acoustic_interpolation import (
    CHECKPOINT_SCHEMA,
    CONFIG,
    PRISM_CONTINUATION_SCHEMA,
    QWEN4_CHECKPOINT_SCHEMA,
    TRAINING_SCHEMA,
    WEIGHTS,
    CheckpointPin,
    NativeRecipePin,
    interpolate,
)
from training_suite.training.omni_encoder_bridge import BRIDGE_SCHEMA, Qwen3AFinalProjectorConfig


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_endpoint(root, *, value, updates, initial="seed", model_hash="1" * 64, resampler=False,
                   dtype=np.float32, feature_override=None):
    root.mkdir()
    arrays = {"projection.weight": np.full((3, 2), value, dtype=dtype),
              "projection.bias": np.full(3, -value, dtype=dtype)}
    save_file(arrays, root / WEIGHTS, metadata={"schema": BRIDGE_SCHEMA})
    features = {"donor_config_sha256": "2" * 64, "audio_projector_sha256": "3" * 64,
                "processor_sha256": "4" * 64, "capture": "before_second_projection", "torch": "2.12.0+cu130",
                "transformers": "5.9.0", "dtype": "torch.bfloat16", "sample_rate_hz": 16_000,
                "cuda_compute_capability": [8, 0]}
    if resampler:
        features["teacher_resampler"] = {"scipy": "1.18.1", "soundfile": "0.14.0"}
    features.update(feature_override or {})
    features["sha256"] = hashlib.sha256(json.dumps(features, sort_keys=True).encode()).hexdigest()
    provenance = {"model_revision": "5" * 40, "model_config_sha256": model_hash,
                  "donor_config_sha256": "2" * 64, "audio_projector_sha256": "3" * 64,
                  "corpus_sha256": "6" * 64, "initial_connector": initial, "feature_extractor": features}
    (root / CONFIG).write_text(json.dumps({
        "schema": BRIDGE_SCHEMA, "frozen_model_weights_included": False,
        "bridge": Qwen3AFinalProjectorConfig(2, 3).to_dict(),
        "manifest": {"schema": CHECKPOINT_SCHEMA, "base_revision": "5" * 40, "training": {
            "schema": TRAINING_SCHEMA, "input_sha256": "7" * 64,
            "steps": [{"step": i} for i in range(1, updates + 1)], "provenance": provenance,
        }},
    }))
    return CheckpointPin(root, digest(root / WEIGHTS), digest(root / CONFIG))


def test_exact_convex_coefficients_and_runtime_format(tmp_path):
    from training_suite.training.acoustic_projection import load_acoustic_connector

    torch = pytest.importorskip("torch")
    parent = write_endpoint(tmp_path / "parent", value=2, updates=3, resampler=True)
    continuation = write_endpoint(tmp_path / "continuation", value=6, updates=5, initial=parent.weights_sha256)
    output = tmp_path / "controls"
    receipt = interpolate(parent, continuation, ["0.75", "0.25", "0.50"], output)
    assert [row["continuation_fraction"] for row in receipt["candidates"]] == ["0.25", "0.5", "0.75"]
    assert receipt["parent"]["training_updates"] == 3
    assert receipt["continuation"]["training_updates"] == 5
    assert receipt["parent"]["feature_extractor_sha256"] != receipt["continuation"]["feature_extractor_sha256"]
    for value, row in enumerate(receipt["candidates"], 3):
        checkpoint = output / row["directory"]
        weights = load_file(checkpoint / WEIGHTS)
        assert row["weights_sha256"] == digest(checkpoint / WEIGHTS)
        assert row["config_sha256"] == digest(checkpoint / CONFIG)
        np.testing.assert_array_equal(weights["projection.weight"], np.full((3, 2), value, np.float32))
        loaded = load_acoustic_connector(checkpoint, device="cpu", dtype=torch.float32)
        torch.testing.assert_close(loaded.projection.bias, torch.full((3,), -float(value)))
    for endpoint in (parent, continuation):
        assert endpoint.weights_sha256 == digest(endpoint.path / WEIGHTS)
        assert endpoint.config_sha256 == digest(endpoint.path / CONFIG)
    with pytest.raises(FileExistsError):
        interpolate(parent, continuation, ["0.25"], output)


@pytest.mark.parametrize(("change", "match"), [
    ({"initial": "8" * 64}, "does not descend"),
    ({"model_hash": "8" * 64}, "ABI mismatch"),
    ({"feature_override": {"processor_sha256": "8" * 64}}, "ABI mismatch"),
    ({"feature_override": {"capture": "before_first_projection"}}, "input feature ABI"),
    ({"dtype": np.float16}, "finite float32"),
    ({"value": float("nan")}, "finite float32"),
])
def test_reject_wrong_lineage_abi_or_dtype(tmp_path, change, match):
    parent = write_endpoint(tmp_path / "parent", value=2, updates=3)
    options = {"value": 6, "updates": 5, "initial": parent.weights_sha256} | change
    continuation = write_endpoint(tmp_path / "continuation", **options)
    output = tmp_path / "controls"
    with pytest.raises(ValueError, match=match):
        interpolate(parent, continuation, ["0.25"], output)
    assert not output.exists()


def test_refuses_drift_after_hash_binding(tmp_path):
    parent = write_endpoint(tmp_path / "parent", value=2, updates=3)
    continuation = write_endpoint(tmp_path / "continuation", value=6, updates=5, initial=parent.weights_sha256)
    with (continuation.path / CONFIG).open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="pinned SHA-256"):
        interpolate(parent, continuation, ["0.25"], tmp_path / "controls")


@pytest.mark.parametrize("failure", [None, "initializer", "features"])
def test_native_interpolation_verifies_archived_initializer_and_features(tmp_path, failure):
    def native_endpoint(endpoint, recipe_sha256):
        config = endpoint.path / CONFIG
        data = json.loads(config.read_text())
        data["manifest"].update(schema=QWEN4_CHECKPOINT_SCHEMA, recipe_sha256=recipe_sha256)
        data["manifest"]["training"]["input_sha256"] = recipe_sha256
        config.write_text(json.dumps(data))
        return CheckpointPin(endpoint.path, endpoint.weights_sha256, digest(config))

    parent = native_endpoint(write_endpoint(tmp_path / "parent", value=2, updates=3), "7" * 64)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")

    def write_input(role, data):
        path = tmp_path / f"{role}.json"
        path.write_text(json.dumps(data))
        return {"path": str(path), "sha256": digest(path)}

    donor = {"index_sha256": "a" * 64}
    pairs = write_input("pairs", {"schema": "robit.prism-auditory-pair-fit.v1", "audio": {"sample": {}}})
    provenance = {"donor": donor, "features": "native_omni_before_proj2", "resampling": "suite_read_resampled"}
    extractor = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    recipe = write_input("recipe", {
        "schema": PRISM_CONTINUATION_SCHEMA,
        "updates": 5,
        "inputs": {
            "pairs": pairs,
            "retention": write_input("retention", {
                "initial_connector": str(parent.path),
                "sha256": {str(parent.path / WEIGHTS): "9" * 64 if failure == "initializer" else parent.weights_sha256,
                           str(parent.path / CONFIG): parent.config_sha256},
            }),
            "profile": write_input("profile", {"connector": str(parent.path), "model": str(model),
                                              "donor_safetensors": {} if failure == "features" else donor,
                                              "qwen4": {"tokenizer_sha256": "b" * 64, "encoder_sha256": "c" * 64}}),
            "features": write_input("features", {"manifest_sha256": pairs["sha256"], "audio_items": 1,
                                                "extractor_sha256": extractor, "provenance": provenance}),
        },
    })
    pin = NativeRecipePin(Path(recipe["path"]), recipe["sha256"])
    continuation = native_endpoint(write_endpoint(tmp_path / "continuation", value=6, updates=5), pin.sha256)
    output = tmp_path / "native-controls"
    if failure:
        with pytest.raises(ValueError, match="pinned initializer" if failure == "initializer" else "feature provenance"):
            interpolate(parent, continuation, ["0.5"], output, native_recipe=pin)
        assert not output.exists()
        return
    result = interpolate(parent, continuation, ["0.5"], output, native_recipe=pin)
    assert result["continuation"]["training_input_sha256"] == pin.sha256
    assert result["abi"]["feature_extractor_sha256"] == extractor
    np.testing.assert_array_equal(load_file(output / "alpha-0.5" / WEIGHTS)["projection.weight"],
                                  np.full((3, 2), 4, np.float32))


@pytest.mark.parametrize("alphas", [["NaN"], ["1"], ["0.5", "0.50"], ["1e-400"]])
def test_rejects_degenerate_alpha_before_opening_inputs(tmp_path, alphas):
    dummy = CheckpointPin(tmp_path / "absent", "0" * 64, "0" * 64)
    with pytest.raises(ValueError, match="mixing weight"):
        interpolate(dummy, dummy, alphas, tmp_path / "controls")
