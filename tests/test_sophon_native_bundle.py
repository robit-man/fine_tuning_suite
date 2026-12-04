import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from training_suite.models import sophon_native_bundle as bundle
from training_suite.models.sophon_components import acquire_speech_assets
from training_suite.sophon_native_server import read_profile


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def entry(path):
    content = path.read_bytes()
    return {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}


@pytest.fixture
def pinned_inputs(tmp_path, monkeypatch):
    speech, qwen, donor, connector = (tmp_path / name for name in ("speech", "qwen", "donor", "connector"))
    for root, names in ((speech, bundle.SPEECH_FILES), (qwen, bundle.QWEN_FILES), (donor, bundle.DONOR_FILES)):
        for name in names:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
    (speech / "thinker/model.safetensors").write_bytes(b"excluded original language weights")
    (donor / "model.safetensors").write_bytes(b"excluded second language trunk")
    write_json(qwen / "config.json", {"model_type": "qwen3", "hidden_size": 2560})
    write_json(qwen / "model.safetensors.index.json", {
        "weight_map": {str(i): name for i, name in enumerate(sorted(bundle.SHARDS))},
    })
    generation = qwen / "generation_config.json"
    write_json(generation, {"eos_token_id": [151645, 151643], "pad_token_id": 151643})
    monkeypatch.setattr(bundle, "GENERATION_CONFIG_PIN", entry(generation))
    projector = tmp_path / "projector.gguf"
    projector.write_bytes(b"projector")
    projector_sha = entry(projector)["sha256"]
    donor_sha = entry(donor / "config.json")["sha256"]
    model_sha = entry(qwen / "config.json")["sha256"]
    connector.mkdir()
    weights = connector / "bridge.safetensors"
    weights.write_bytes(b"trained affine weights")
    config = connector / "bridge_config.json"
    write_json(config, {
        "frozen_model_weights_included": False,
        "bridge": {"architecture": "qwen3a-final-projector", "source_width": 1280, "target_width": 2560},
        "manifest": {"base_revision": "1" * 40, "training": {
            "steps": [{"step": i} for i in range(1, 5001)],
            "provenance": {"model_revision": "1" * 40, "model_config_sha256": model_sha,
                           "donor_config_sha256": donor_sha, "audio_projector_sha256": projector_sha},
        }},
    })
    monkeypatch.setattr(bundle, "CONNECTOR_SHA256", entry(weights)["sha256"])
    monkeypatch.setattr(bundle, "CONNECTOR_CONFIG_SHA256", entry(config)["sha256"])
    source = tmp_path / "SOURCE_MANIFEST.json"
    write_json(source, {
        "schema": bundle.SOURCE_SCHEMA,
        "hub": {
            bundle.QWEN: {"revision": "1" * 40, "license": "apache-2.0", "sha256_inventory": {
                name: entry(qwen / name) for name in bundle.QWEN_FILES}},
            bundle.DONOR: {"revision": "2" * 40, "license": "other", "sha256_inventory": {
                name: entry(donor / name) for name in bundle.DONOR_FILES}},
            bundle.SOPHON: {"revision": "3" * 40, "license": "apache-2.0"},
        },
        "standalone_speech": {"repository": bundle.SOPHON, "revision": "3" * 40, "runtime_sha": "4" * 40,
                              "files": {name: entry(speech / name) for name in bundle.SPEECH_FILES}},
        "git": {bundle.SPEECH_RUNTIME: "4" * 40, bundle.DONOR_RUNTIME: "5" * 40},
        "local_runtime": {
            "sophon_standalone": {"torch": "2.14.1"},
            "native_tool_validation": {"jsonschema": "4.25.1", "referencing": "0.36.2"},
            "qwen4b_pilot_feature_extractor": {
                "audio_projector_sha256": projector_sha, "donor_config_sha256": donor_sha,
                "torch": "2.12.0+cu130", "transformers": "5.9.0",
            },
            "qwen4b_ridge_alignment_sources": {"source_audio_projector_sha256": projector_sha},
        },
    })
    return {
        "snapshot": speech, "source_manifest": source, "qwen_snapshot": qwen, "donor_config": donor,
        "donor_projector": projector, "connector": connector, "suite_revision": "6" * 40,
        "output": tmp_path / "candidate",
    }


def test_stage_and_verify_relocated_bundle_without_sources(pinned_inputs):
    receipt = bundle.stage_bundle(**pinned_inputs)
    path = pinned_inputs["output"].rename(pinned_inputs["output"].with_name("relocated"))
    for name in ("snapshot", "qwen_snapshot", "donor_config", "connector", "donor_projector", "source_manifest"):
        source = pinned_inputs[name]
        source.rename(source.with_name(f"unavailable-{source.name}"))

    assert bundle.verify_bundle(path, expected_manifest_sha256=receipt["manifest_sha256"]) == receipt
    assert receipt["qualification"] == "experimental"
    assert receipt["publication"] == "local-only"
    assert set(receipt["files"]) == bundle.FILES
    assert not any(p.is_symlink() for p in path.rglob("*"))
    assert read_profile(path / bundle.PROFILE)["model"] == path / "qwen"
    assert set(json.loads((path / bundle.PROFILE).read_text())) == set(bundle.PORTABLE_PROFILE)
    lock = json.loads((path / bundle.SOURCE_LOCK).read_text())
    assert lock["language_model"]["license"] == "apache-2.0"
    assert json.loads((path / bundle.GENERATION_CONFIG).read_text())["eos_token_id"] == [151645, 151643]
    assert lock["language_model"]["generation_config"]["sha256"] == receipt["files"][bundle.GENERATION_CONFIG]["sha256"]
    assert lock["audio_donor"]["license"] == "other"
    assert lock["speech_worker"]["runtime_revision"] == "4" * 40
    names = [line.split("  ")[1] for line in (path / bundle.SUMS).read_text().splitlines()]
    assert names == sorted(bundle.FILES | {bundle.MANIFEST})
    subprocess.run(["sha256sum", "-c", bundle.SUMS], cwd=path, check=True, capture_output=True)


def test_acquire_uses_immutable_speech_only_snapshot(pinned_inputs, monkeypatch, tmp_path):
    import huggingface_hub

    cache = tmp_path / "hub"
    output = tmp_path / "speech-layout"
    expected = {
        "repo_id": bundle.SOPHON, "revision": "3" * 40,
        "allow_patterns": sorted(bundle.SPEECH_FILES), "cache_dir": cache, "local_files_only": True,
    }

    def download(**kwargs):
        assert kwargs == expected
        return str(pinned_inputs["snapshot"])

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    acquire_speech_assets(pinned_inputs["source_manifest"], output, cache_dir=cache, offline=True, materialize=True)
    assert output.joinpath("base/tokenizer.json").is_file()
    assert not output.joinpath("base/tokenizer.json").is_symlink()
    assert not output.joinpath("base/model.safetensors").exists()
    assert json.loads(output.joinpath("extraction.json").read_text())["revision"] == "3" * 40

    snapshot = pinned_inputs["snapshot"]
    snapshot.joinpath("e2/config.json").write_bytes(b"E2/config.json")
    rejected = tmp_path / "candidate-rejected"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        acquire_speech_assets(pinned_inputs["source_manifest"], rejected, cache_dir=cache, offline=True)
    assert not rejected.exists()

    manifest = pinned_inputs["source_manifest"]
    source = json.loads(manifest.read_text())
    source["standalone_speech"]["revision"] = "main"
    write_json(manifest, source)
    with pytest.raises(ValueError, match="full commit SHA"):
        acquire_speech_assets(manifest, rejected, cache_dir=cache, offline=True)


def test_reject_modified_asset_and_unexpected_path(pinned_inputs):
    receipt = bundle.stage_bundle(**pinned_inputs)
    path = pinned_inputs["output"]
    with pytest.raises(ValueError, match="manifest SHA-256 mismatch"):
        bundle.verify_bundle(path, expected_manifest_sha256="0" * 64)
    extra = path / "donor/model.safetensors"
    extra.symlink_to(pinned_inputs["connector"] / "bridge.safetensors")
    with pytest.raises(ValueError, match="portable regular file"):
        bundle.verify_bundle(path)
    extra.unlink()
    path.joinpath(bundle.PROJECTOR).write_bytes(b"counterfeit")
    with pytest.raises(ValueError, match="digest or size mismatch"):
        bundle.verify_bundle(path, expected_manifest_sha256=receipt["manifest_sha256"])


def test_failed_stage_leaves_no_bundle(pinned_inputs):
    pinned_inputs["connector"].joinpath("bridge.safetensors").write_bytes(b"other affine weights")
    with pytest.raises(ValueError, match="digest or size mismatch"):
        bundle.stage_bundle(**pinned_inputs)
    assert not pinned_inputs["output"].exists()
    assert not list(pinned_inputs["output"].parent.glob(".candidate-*"))


def test_pinned_midpoint_has_its_own_bundle_lineage(pinned_inputs, monkeypatch):
    connector = pinned_inputs["connector"]
    weights = connector / "bridge.safetensors"
    config = connector / "bridge_config.json"
    payload = json.loads(config.read_text())
    base = payload["manifest"]["base_revision"]
    abi = payload["manifest"]["training"]["provenance"]
    parent_sha = "a" * 64
    payload["manifest"] = {
        "base_revision": base, "abi": abi, "continuation_fraction": "0.5",
        "parent": {"weights_sha256": parent_sha},
        "continuation": {"weights_sha256": bundle.CONNECTOR_SHA256, "initial_connector": parent_sha},
    }
    weights.write_bytes(b"midpoint weights")
    write_json(config, payload)
    monkeypatch.setattr(bundle, "MIDPOINT_SHA256", entry(weights)["sha256"])
    monkeypatch.setattr(bundle, "MIDPOINT_CONFIG_SHA256", entry(config)["sha256"])
    receipt = bundle.stage_bundle(**pinned_inputs, connector_variant="midpoint")
    lock = json.loads((pinned_inputs["output"] / bundle.SOURCE_LOCK).read_text())
    assert lock["connector"]["variant"] == "midpoint"
    assert lock["connector"]["continuation_fraction"] == "0.5"
    assert bundle.verify_bundle(pinned_inputs["output"], expected_manifest_sha256=receipt["manifest_sha256"]) == receipt


def test_reject_inconsistent_source_projector_pins(pinned_inputs):
    source = pinned_inputs["source_manifest"]
    evidence = json.loads(source.read_text())
    evidence["local_runtime"]["qwen4b_ridge_alignment_sources"]["source_audio_projector_sha256"] = "0" * 64
    write_json(source, evidence)
    with pytest.raises(ValueError, match="source pins disagree"):
        bundle.stage_bundle(**pinned_inputs)
    assert not pinned_inputs["output"].exists()


def test_cli_help_exposes_staging_and_offline_verification():
    for command, option in (("stage", "--qwen-snapshot"), ("verify", "--expected-manifest-sha256")):
        result = subprocess.run(
            [sys.executable, "-m", "training_suite", f"sophon-{command}-native-bundle", "--help"],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True,
        )
        assert option in result.stdout
