from hashlib import sha256
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def bundle(monkeypatch):
    experiments = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(experiments))
    return importlib.import_module("stage_prism_acoustic_bundle")


def stage_inputs(bundle, location, files):
    sources = {}
    for index, (name, content) in enumerate(files.items()):
        source = location / f"source-{index}"
        source.write_bytes(content)
        sources[name] = {"source": str(source), "size": len(content), "sha256": sha256(content).hexdigest()}
    plan = location / "plan.json"
    plan.write_text(json.dumps({"schema": bundle.PLAN_SCHEMA, "files": sources, "sources": {"test": "fixture"}}))
    output = location / "bundle"
    receipt = bundle.stage(plan, output)
    return output, receipt


def test_bundle_is_independent_of_source_files_and_rejects_tampering(bundle, tmp_path):
    output, receipt = stage_inputs(bundle, tmp_path, {"weights/model.bin": b"frozen", "runtime/py.typed": b""})
    for path in tmp_path.glob("source-*"):
        path.unlink()
    assert receipt == bundle.verify(output, expected_manifest=receipt["manifest_sha256"])
    assert receipt["verified_files"] == 2
    (output / "weights/model.bin").write_bytes(b"alterd")
    with pytest.raises(ValueError, match="digest or size"):
        bundle.verify(output)


def test_staging_resumes_after_failed_copy_without_admitting_unverified_bytes(bundle, tmp_path):
    saved, incomplete = tmp_path / "first.bin", tmp_path / "second.bin"
    saved.write_bytes(b"first")
    incomplete.write_bytes(b"wrong")
    files = {name: {"source": str(source), "size": len(body), "sha256": sha256(body).hexdigest()}
             for name, (source, body) in {"a.bin": (saved, b"first"), "b.bin": (incomplete, b"right")}.items()}
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"schema": bundle.PLAN_SCHEMA, "files": files, "sources": {}}))
    output = tmp_path / "bundle"
    with pytest.raises(ValueError, match="digest or size"):
        bundle.stage(plan, output)
    assert not output.exists()
    incomplete.write_bytes(b"right")
    assert bundle.stage(plan, output)["verified_files"] == 2
    assert bundle.verify(output)["verified_bytes"] == 10


def test_packaged_profile_uses_external_token_and_leaves_sealed_bundle_intact(bundle, tmp_path):
    from training_suite.sophon_native_server import PROFILE_SCHEMA

    template = {"schema": PROFILE_SCHEMA, "model": "qwen4", "donor_config": "donor", "connector": "bridge",
                "system_prompt": "Use the configured tools.", "speech_worker_url": "ws://127.0.0.1:8120/tts",
                "qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64},
                "donor_safetensors": {"config_sha256": "3" * 64, "preprocessor_sha256": "4" * 64,
                                     "index_sha256": "5" * 64, "shards": {"source.safetensors": "6" * 64}},
                "phosphor_harness": {"url": "http://127.0.0.1:8300", "token_file": "portal.token"}}
    files = {"profile.json": json.dumps(template).encode(), "qwen4/config.json": b"{}", "donor/config.json": b"{}",
             "bridge/bridge_config.json": b"{}", "qwen4/tokenization_qwen4.py": b"from .encoding_qwen4 import encode",
             "qwen4/encoding_qwen4.py": b""}
    root, receipt = stage_inputs(bundle, tmp_path, files)
    token = tmp_path / "runtime.token"
    token.write_text("local-fixture-token-at-least-24-bytes")
    token.chmod(0o600)
    dest = tmp_path / "profile.active.json"
    bundle.local_profile(root, token, dest)
    active = json.loads(dest.read_text())
    assert active["model"] == str(root / "qwen4")
    assert active["phosphor_harness"]["token_file"] == str(token)
    assert token.read_text() not in dest.read_text()
    assert bundle.verify(root) == receipt
    with pytest.raises(ValueError, match="outside the sealed bundle"):
        bundle.local_profile(root, token, root / "active.json")


def test_dynamic_video_imports_must_exist_next_to_the_processor(bundle, tmp_path):
    profile = {"model": "qwen4", "prism_video": {"processor": "processor"}}
    files = {
        "profile.json": json.dumps(profile).encode(), "qwen4/tokenization_qwen4.py": b"", "qwen4/encoding_qwen4.py": b"",
        "processor/processing_qwen4.py": b"if TYPE_CHECKING:\n    from .tokenization_qwen4 import Qwen4Tokenizer\n",
    }
    with pytest.raises(ValueError, match="processor/tokenization_qwen4.py"):
        stage_inputs(bundle, tmp_path, files)
