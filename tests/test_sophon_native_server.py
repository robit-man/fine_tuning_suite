import json

import pytest

from training_suite.sophon_native_server import PROFILE_SCHEMA, _speech_prompt, read_profile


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


def test_speech_worker_variants_are_operator_named_and_loopback_only(profile_file):
    profile = json.loads(profile_file.read_text())
    guard = "ws://127.0.0.1:8121/tts"
    profile["speech_worker_variants"] = {"guard": guard}
    profile_file.write_text(json.dumps(profile))
    assert read_profile(profile_file)["speech_worker_variants"] == {"guard": guard}

    for name, url in (("../guard", guard), ("guard", "ws://example.com:8121/tts")):
        profile["speech_worker_variants"] = {name: url}
        profile_file.write_text(json.dumps(profile))
        with pytest.raises(ValueError, match="speech variant names|loopback"):
            read_profile(profile_file)


def test_native_speech_variant_pacing_is_explicitly_scoped(profile_file):
    from training_suite.sophon_native_server import _speech_variant_settings
    from training_suite.sophon_segment_pacing import SegmentPacing

    profile = json.loads(profile_file.read_text())
    worker = "ws://127.0.0.1:8122/tts"
    paced = {"url": worker, "segment_pacing": {"style": "happy", "strength": .5}}
    profile["speech_worker_variants"] = {"legacy": worker, "paced": paced}
    profile_file.write_text(json.dumps(profile))
    variants = read_profile(profile_file)["speech_worker_variants"]
    assert _speech_variant_settings(variants["legacy"], "en") == (worker, None)
    assert _speech_variant_settings(variants["paced"], "en") == (worker, SegmentPacing("happy", .5))

    for invalid, message in (
        ({**paced, "url": "ws://example.test:8122/tts"}, "loopback"),
        ({**paced, "segment_pacing": {"style": "happy", "strength": 2}}, "between 0 and 1.5"),
    ):
        profile["speech_worker_variants"]["paced"] = invalid
        profile_file.write_text(json.dumps(profile))
        with pytest.raises(ValueError, match=message):
            read_profile(profile_file)
    profile["speech_worker_variants"]["paced"] = paced
    profile_file.write_text(json.dumps({**profile, "language": "ja"}))
    with pytest.raises(ValueError, match="English speech profile"):
        read_profile(profile_file)


def test_profile_accepts_pinned_qwen4_codec(profile_file):
    pins = {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64}
    profile_file.write_text(json.dumps({**json.loads(profile_file.read_text()), "qwen4": pins}))
    assert read_profile(profile_file)["qwen4"] == pins


def test_profile_accepts_opt_in_single_token_host_dispatch(profile_file):
    pins = {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64,
            "host_expert_layers": 20, "single_token_host_experts": True}
    profile_file.write_text(json.dumps({**json.loads(profile_file.read_text()), "qwen4": pins}))
    assert read_profile(profile_file)["qwen4"] == pins


def test_profile_accepts_cpu_expert_decode_with_reference_recurrent_kernels(profile_file):
    pins = {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64,
            "host_expert_layers": 20, "host_expert_cpu_threads": 12, "reference_recurrent_kernels": True}
    profile = json.loads(profile_file.read_text())
    profile_file.write_text(json.dumps({**profile, "qwen4": pins}))
    assert read_profile(profile_file)["qwen4"] == pins
    for incompatible in ({"host_expert_layers": 0}, {"host_expert_cache_mib": 512},
                         {"single_token_host_experts": True}, {"host_expert_cpu_threads": True}):
        profile_file.write_text(json.dumps({**profile, "qwen4": {**pins, **incompatible}}))
        with pytest.raises(ValueError, match="host_expert_cpu_threads"):
            read_profile(profile_file)
    profile_file.write_text(json.dumps({**profile, "qwen4": {**pins, "host_expert_cpu_prefill": True}}))
    assert read_profile(profile_file)["qwen4"]["host_expert_cpu_prefill"] is True
    profile_file.write_text(json.dumps({**profile, "qwen4": {**pins, "host_expert_cpu_prefill": True, "host_expert_cpu_threads": 0}}))
    with pytest.raises(ValueError, match="host_expert_cpu_prefill"):
        read_profile(profile_file)


def test_profile_validates_native_qwen4_reasoning_effort(profile_file):
    profile = json.loads(profile_file.read_text())
    profile["qwen4"] = {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64, "reasoning_effort": "low"}
    profile_file.write_text(json.dumps(profile))
    assert read_profile(profile_file)["qwen4"]["reasoning_effort"] == "low"
    profile["qwen4"]["reasoning_effort"] = "medium"
    profile_file.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="reasoning_effort"):
        read_profile(profile_file)


def test_phosphor_profile_requires_private_token_and_bounds_foreground_shell(profile_file):
    pytest.importorskip("websockets")
    token = profile_file.parent / "portal.token"
    token.write_text("fixture-token-for-proof-of-config\n")
    token.chmod(0o600)
    profile = json.loads(profile_file.read_text())
    profile["qwen4"] = {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64}
    settings = {"url": "http://127.0.0.1:19693", "token_file": token.name, "shell_timeout_s": 15}
    profile["phosphor_harness"] = settings
    profile_file.write_text(json.dumps(profile))
    resolved = read_profile(profile_file)
    assert resolved["qwen4"]["reasoning_effort"] == "low"
    assert resolved["phosphor_harness"]["token_file"] == token
    token.chmod(0o644)
    with pytest.raises(ValueError, match="readable only by its owner"):
        read_profile(profile_file)
    token.chmod(0o600)
    settings["shell_timeout_s"] = 271
    profile_file.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="foreground shell timeout"):
        read_profile(profile_file)


def test_native_mcp_result_binding_references_only_operator_allowlisted_tools(profile_file):
    profile = json.loads(profile_file.read_text())
    binding = {"tool": "hours", "argument": "code", "source_tool": "lookup",
               "result_path": ["structuredContent", "site_code"]}
    profile["mcp"] = {"command": "fixture", "args": [], "allowlist": ["lookup", "hours"],
                      "result_bindings": [binding]}
    profile_file.write_text(json.dumps(profile))
    assert read_profile(profile_file)["mcp"]["result_bindings"] == [binding]
    binding["source_tool"] = "unregistered"
    profile_file.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="registered tools"):
        read_profile(profile_file)


def test_native_expression_is_opt_in_and_instructs_only_spoken_delivery(profile_file):
    profile = json.loads(profile_file.read_text())
    assert "speech_expression" not in read_profile(profile_file)
    assert _speech_prompt(profile["system_prompt"], None) == profile["system_prompt"]
    for level in range(5):
        profile_file.write_text(json.dumps({**profile, "speech_expression": level}))
        assert read_profile(profile_file)["speech_expression"] == level
    assert "flat and steady" in _speech_prompt(profile["system_prompt"], 0)
    prompt = _speech_prompt(profile["system_prompt"], 4)
    assert prompt.startswith(profile["system_prompt"])
    assert "final spoken reply" in prompt and "[gasp]" in prompt and "<strong>" in prompt


def test_profile_accepts_pinned_safetensors_without_legacy_projector(profile_file):
    profile = json.loads(profile_file.read_text())
    del profile["donor_projector"]
    pins = {"index_sha256": "1" * 64, "config_sha256": "2" * 64, "preprocessor_sha256": "3" * 64,
            "shards": {"model-00001-of-00015.safetensors": "4" * 64}}
    profile["donor_safetensors"] = pins
    profile["qwen4"] = {"tokenizer_sha256": "5" * 64, "encoder_sha256": "6" * 64, "host_expert_layers": 8}
    profile_file.write_text(json.dumps(profile))
    loaded = read_profile(profile_file)
    assert loaded["donor_safetensors"] == pins and loaded["qwen4"]["host_expert_layers"] == 8
    profile["donor_projector"] = "projector.gguf"
    profile_file.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="exactly one acoustic donor"):
        read_profile(profile_file)


def test_profile_accepts_resident_int8_with_native_qwen4_pins(profile_file):
    profile = json.loads(profile_file.read_text())
    profile["qwen4"] = {"tokenizer_sha256": "5" * 64, "encoder_sha256": "6" * 64, "resident_int8_experts": True}
    profile_file.write_text(json.dumps(profile))
    assert read_profile(profile_file)["qwen4"]["resident_int8_experts"] is True


def test_profile_accepts_fused_decode_for_resident_int8(profile_file):
    profile = json.loads(profile_file.read_text())
    profile["qwen4"] = {"tokenizer_sha256": "5" * 64, "encoder_sha256": "6" * 64,
                       "resident_int8_experts": True, "fused_int8_decode": True}
    profile_file.write_text(json.dumps(profile))
    assert read_profile(profile_file)["qwen4"]["fused_int8_decode"] is True


def test_profile_accepts_grouped_prefill_independently_of_decode(profile_file):
    profile = json.loads(profile_file.read_text())
    profile["qwen4"] = {"tokenizer_sha256": "5" * 64, "encoder_sha256": "6" * 64,
                       "resident_int8_experts": True, "fused_int8_prefill": True}
    profile_file.write_text(json.dumps(profile))
    assert read_profile(profile_file)["qwen4"]["fused_int8_prefill"] is True


@pytest.mark.parametrize("flag", ["fused_bf16_decode", "fused_bf16_prefill"])
def test_profile_accepts_fused_bf16_on_resident_layers_only(profile_file, flag):
    profile = json.loads(profile_file.read_text())
    profile["qwen4"] = {"tokenizer_sha256": "5" * 64, "encoder_sha256": "6" * 64,
                       "host_expert_layers": 2, flag: True}
    profile_file.write_text(json.dumps(profile))
    assert read_profile(profile_file)["qwen4"][flag] is True


def test_profile_accepts_selected_int8_with_both_resident_kernels(profile_file):
    profile = json.loads(profile_file.read_text())
    profile["qwen4"] = {"tokenizer_sha256": "5" * 64, "encoder_sha256": "6" * 64,
                       "int8_expert_layers": [0, 38], "fused_int8_prefill": True, "fused_bf16_prefill": True}
    profile_file.write_text(json.dumps(profile))
    assert read_profile(profile_file)["qwen4"] == profile["qwen4"]


def test_profile_accepts_cache_on_eager_host_expert_layers(profile_file):
    profile = json.loads(profile_file.read_text())
    profile["qwen4"] = {"tokenizer_sha256": "5" * 64, "encoder_sha256": "6" * 64,
                       "host_expert_layers": 28, "host_expert_cache_mib": 2048}
    profile_file.write_text(json.dumps(profile))
    assert read_profile(profile_file)["qwen4"]["host_expert_cache_mib"] == 2048


@pytest.mark.parametrize(("settings", "message"), [
    ({"int8_expert_layers": [40]}, "exceeds the native depth"),
    ({"host_expert_layers": 2, "int8_expert_layers": [38]}, "placement overlap"),
    ({"host_expert_layers": 39, "int8_expert_layers": [0], "fused_bf16_decode": True}, "one resident BF16 layer"),
])
def test_mixed_expert_placement_validates_before_cuda(settings, message):
    from types import SimpleNamespace
    from training_suite.sophon_native_server import _place_qwen4_experts

    model = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=40))
    with pytest.raises(ValueError, match=message):
        _place_qwen4_experts(model, set(), settings)


def test_video_profile_requires_native_backplane_and_pins(profile_file):
    path = profile_file.parent
    (path / "video.safetensors").touch()
    (path / "video-processor").mkdir()
    profile = json.loads(profile_file.read_text())
    profile.pop("donor_projector")
    pins = {"index_sha256": "1" * 64, "config_sha256": "2" * 64, "preprocessor_sha256": "3" * 64,
            "shards": {"model-00001-of-00015.safetensors": "4" * 64}}
    profile["donor_safetensors"] = pins
    profile["prism_video"] = {"projector": "video.safetensors", "processor": "video-processor",
                              "projector_sha256": "5" * 64, "processor_sha256": "6" * 64,
                              "preprocessor_sha256": "7" * 64, "shards": pins["shards"]}
    profile_file.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="Prism video requires"):
        read_profile(profile_file)
    profile["qwen4"] = {"tokenizer_sha256": "8" * 64, "encoder_sha256": "9" * 64}
    profile_file.write_text(json.dumps(profile))
    projected = read_profile(profile_file)["prism_video"]
    assert projected["projector"] == path / "video.safetensors"
    assert projected["frame_size"] == 128
    profile["prism_video"]["image_preprocessor_sha256"] = "0" * 64
    profile_file.write_text(json.dumps(profile))
    assert read_profile(profile_file)["prism_video"]["image_preprocessor_sha256"] == "0" * 64
    profile["prism_video"]["image_preprocessor_sha256"] = "unversioned"
    profile_file.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="source and pinned configuration"):
        read_profile(profile_file)
    del profile["prism_video"]["image_preprocessor_sha256"]
    for size in (256, 384):
        profile["prism_video"]["frame_size"] = size
        profile_file.write_text(json.dumps(profile))
        assert read_profile(profile_file)["prism_video"]["frame_size"] == size

    (path / "layerwise.safetensors").touch()
    profile["prism_video"]["layerwise_projector"] = "layerwise.safetensors"
    profile["prism_video"]["layerwise_projector_sha256"] = "a" * 64
    profile_file.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="requires the Omni DeepStack layout"):
        read_profile(profile_file)
    profile["prism_video"]["features"] = "pooler_deepstack"
    profile_file.write_text(json.dumps(profile))
    assert read_profile(profile_file)["prism_video"]["layerwise_projector"] == path / "layerwise.safetensors"

    native_residual = {key: value for key, value in profile["prism_video"].items()
                       if key not in {"projector", "projector_sha256"}}
    native_residual["source"] = "qwen4_with_omni_residuals"
    profile_file.write_text(json.dumps({**profile, "prism_video": native_residual}))
    assert read_profile(profile_file)["prism_video"]["layerwise_projector"] == path / "layerwise.safetensors"
    del native_residual["layerwise_projector_sha256"]
    profile_file.write_text(json.dumps({**profile, "prism_video": native_residual}))
    with pytest.raises(ValueError, match="source and pinned configuration"):
        read_profile(profile_file)

    native = {name: profile["prism_video"][name] for name in ("processor", "processor_sha256", "preprocessor_sha256")}
    profile["prism_video"] = {**native, "source": "qwen4_original", "frame_size": 256}
    profile_file.write_text(json.dumps(profile))
    loaded = read_profile(profile_file)["prism_video"]
    assert loaded["source"] == "qwen4_original" and loaded["processor"] == path / "video-processor"
    assert loaded["frame_size"] == 256
    for invalid_size in (224, "256", True):
        profile["prism_video"]["frame_size"] = invalid_size
        profile_file.write_text(json.dumps(profile))
        with pytest.raises(ValueError, match="frame size"):
            read_profile(profile_file)
    profile["prism_video"]["frame_size"] = 256
    profile["prism_video"]["projector"] = "video.safetensors"
    profile_file.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="source and pinned configuration"):
        read_profile(profile_file)


@pytest.mark.parametrize("invalid", [
    {"unknown": True}, {"language": ["en"]}, {"max_new_tokens": True}, {"system_prompt": " "},
    {"max_input_frames": False}, {"max_input_frames": 6001},
    {"speech_expression": False}, {"speech_expression": -1}, {"speech_expression": 5},
    {"speech_expression": "2"}, {"speech_expression": None},
    {"mcp": {"command": "fixture", "args": [], "allowlist": []}},
    {"mcp": {"command": "fixture", "args": "argument", "allowlist": ["read_fixture"]}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "latest"}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64, "host_expert_layers": -1}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64, "resident_int8_experts": 1}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64, "fused_int8_decode": True}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64, "fused_int8_prefill": True}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64,
               "resident_int8_experts": True, "fused_int8_prefill": 1}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64,
               "resident_int8_experts": True, "fused_int8_decode": 1}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64, "fused_bf16_decode": 1}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64,
               "resident_int8_experts": True, "fused_bf16_prefill": True}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64, "int8_expert_layers": [0, 0]}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64, "int8_expert_layers": [True]}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64, "int8_expert_layers": [-1]}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64,
               "resident_int8_experts": True, "int8_expert_layers": [3]}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64, "resident_int8_experts": True,
               "host_expert_layers": 8}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64, "single_token_host_experts": True}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64,
               "host_expert_layers": 20, "single_token_host_experts": 1}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64, "host_expert_cache_mib": 512}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64,
               "host_expert_layers": 20, "host_expert_cache_mib": True}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64,
               "host_expert_layers": 20, "host_expert_cache_mib": 512, "single_token_host_experts": True}},
    {"qwen4": {"tokenizer_sha256": "1" * 64, "encoder_sha256": "2" * 64, "defer_eos_in_native_blocks": "yes"}},
])
def test_profile_rejects_invalid_settings_before_cuda(profile_file, invalid):
    profile_file.write_text(json.dumps({**json.loads(profile_file.read_text()), **invalid}))
    with pytest.raises(ValueError):
        read_profile(profile_file)
