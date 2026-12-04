import hashlib
import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from training_suite.training.acoustic_interpolation import (
    CHECKPOINT_SCHEMA,
    CONFIG,
    TRAINING_SCHEMA,
    WEIGHTS,
    CheckpointPin,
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


@pytest.mark.parametrize("alphas", [["NaN"], ["1"], ["0.5", "0.50"], ["1e-400"]])
def test_rejects_degenerate_alpha_before_opening_inputs(tmp_path, alphas):
    dummy = CheckpointPin(tmp_path / "absent", "0" * 64, "0" * 64)
    with pytest.raises(ValueError, match="mixing weight"):
        interpolate(dummy, dummy, alphas, tmp_path / "controls")
