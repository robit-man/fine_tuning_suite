import json

import pytest

from training_suite.sophon_native_server import PROFILE_SCHEMA, read_profile


@pytest.fixture
def profile_file(tmp_path):
    for name in ("language-model", "donor", "bridge"):
        (tmp_path / name).mkdir()
    (tmp_path / "projector.gguf").touch()
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({
        "schema": PROFILE_SCHEMA, "model": "language-model", "donor_config": "donor",
        "donor_projector": "projector.gguf", "connector": "bridge", "system_prompt": "Listen to the caller.",
        "speech_worker_url": "ws://127.0.0.1:8120/tts",
    }))
    return path


def test_profile_resolves_weights_relative_to_profile(profile_file):
    profile = read_profile(profile_file)
    assert profile["model"] == profile_file.parent / "language-model"
    assert profile["connector"] == profile_file.parent / "bridge"
    assert profile["donor_projector"] == profile_file.parent / "projector.gguf"
    assert profile["language"] == "en" and profile["max_new_tokens"] == 160


def test_profile_accepts_pinned_qwen4_codec(profile_file):
    pins = {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64}
    profile_file.write_text(json.dumps({**json.loads(profile_file.read_text()), "qwen4": pins}))
    assert read_profile(profile_file)["qwen4"] == pins


@pytest.mark.parametrize("invalid", [
    {"unknown": True}, {"language": ["en"]}, {"max_new_tokens": True}, {"system_prompt": " "},
    {"max_input_frames": False}, {"max_input_frames": 6001},
    {"mcp": {"command": "fixture", "args": [], "allowlist": []}},
    {"mcp": {"command": "fixture", "args": "argument", "allowlist": ["read_fixture"]}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "latest"}},
])
def test_profile_rejects_invalid_settings_before_cuda(profile_file, invalid):
    profile_file.write_text(json.dumps({**json.loads(profile_file.read_text()), **invalid}))
    with pytest.raises(ValueError):
        read_profile(profile_file)
