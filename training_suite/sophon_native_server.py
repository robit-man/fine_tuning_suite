"""Serve a native acoustic backplane with the original standalone Sophon worker."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import signal
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

PROFILE_SCHEMA = "robit.sophon-native-server.v1"
_REQUIRED = {"schema", "model", "donor_config", "connector", "system_prompt", "speech_worker_url"}
_OPTIONAL = {"language", "voice", "max_new_tokens", "max_input_frames", "mcp", "qwen4",
             "donor_projector", "donor_safetensors", "prism_video", "speech_expression", "phosphor_harness",
             "speech_end_fade_ms", "speech_worker_variants", "speech_affect"}
_QWEN4_PINS = {"tokenizer_sha256", "encoder_sha256"}
_QWEN4_INT8_KERNEL_FLAGS = ("fused_int8_decode", "fused_int8_prefill")
_QWEN4_BF16_KERNEL_FLAGS = ("fused_bf16_decode", "fused_bf16_prefill")
_DONOR_PINS = {"index_sha256", "config_sha256", "preprocessor_sha256"}
_VIDEO_PROCESSOR_PINS = {"processor_sha256", "preprocessor_sha256"}
_DEFAULT_INPUT_FRAMES = 1_500
managed_task_service = None
_GPU_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
_EXPRESSION_LEVELS = (
    "Keep the delivery flat and steady. Use plain words and punctuation without expression cues.",
    "Keep the delivery restrained. Use one focused emphasis span only when needed.",
    "Keep the delivery natural. Use a brief expressive cue or emphasis when it fits.",
    "Use animated delivery with clear emphasis and a brief cue where the situation supports it.",
    "Use vivid, exuberant delivery when the mood supports it. For difficult emotions, convey the requested "
    "feeling strongly and appropriately. A cue and a focused emphasis span can work together.",
)
def _speech_prompt(prompt: str, level: int | None, allow_affect: bool = False) -> str:
    from training_suite.sophon_affect import AFFECT_GUIDANCE, POINT_CUE_GUIDANCE

    if level is None:
        return f"{prompt.rstrip()}\n\n{POINT_CUE_GUIDANCE}\n{AFFECT_GUIDANCE}" if allow_affect else prompt
    policy = "For the final spoken reply, preserve the requested words, facts, and tool results. " + _EXPRESSION_LEVELS[level]
    if level > 0:
        policy += " " + POINT_CUE_GUIDANCE
        if allow_affect:
            policy += " " + AFFECT_GUIDANCE
    return f"{prompt.rstrip()}\n\n{policy}"


def _valid_sha256(value) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _speech_variant_settings(value, language):
    from training_suite.sophon_segment_pacing import SegmentPacing

    if isinstance(value, str):
        return value, None
    if (not isinstance(value, dict) or set(value) != {"url", "segment_pacing"}
            or not isinstance(value["url"], str)):
        raise ValueError("speech_worker_variants requires named loopback Sophon URLs")
    pacing = value["segment_pacing"]
    if language != "en":
        raise ValueError("segment pacing requires an English speech profile")
    if not isinstance(pacing, dict) or set(pacing) != {"style", "strength"}:
        raise ValueError("speech variant segment pacing requires style and strength")
    return value["url"], SegmentPacing(**pacing)


def read_profile(path: Path) -> dict:
    """Resolve local profile paths and check the operator-owned settings before CUDA load."""
    from training_suite.sophon_speech import LANGUAGES

    path = path.resolve(strict=True)
    profile = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(profile, dict) or not _REQUIRED <= profile.keys() <= _REQUIRED | _OPTIONAL
            or profile["schema"] != PROFILE_SCHEMA):
        raise ValueError("invalid Sophon native server profile")
    if type(profile.get("speech_affect", False)) is not bool:
        raise ValueError("speech_affect must be a boolean")
    donor_sources = profile.keys() & {"donor_projector", "donor_safetensors"}
    if len(donor_sources) != 1:
        raise ValueError("choose exactly one acoustic donor source")
    path_fields = ("model", "donor_config", "connector", "donor_projector")
    for name in (field for field in path_fields if field in profile):
        value = profile[name]
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} requires a local path")
        target = (path.parent / value).resolve(strict=True)
        if not (target.is_file() if name == "donor_projector" else target.is_dir()):
            raise ValueError(f"{name} has an unexpected file type")
        profile[name] = target
    if "donor_safetensors" in profile:
        pins = profile["donor_safetensors"]
        if (not isinstance(pins, dict) or pins.keys() != _DONOR_PINS | {"shards"}
                or not all(_valid_sha256(pins[name]) for name in _DONOR_PINS)
                or not isinstance(pins["shards"], dict) or not pins["shards"]
                or not all(Path(name).name == name and name.endswith(".safetensors") and _valid_sha256(digest)
                           for name, digest in pins["shards"].items())):
            raise ValueError("native Qwen3-Omni audio requires SHA-256 pins for its metadata and exact shards")
    language = profile.setdefault("language", "en")
    if not isinstance(language, str) or language not in LANGUAGES:
        raise ValueError("unsupported Sophon speech language")
    prompt = profile["system_prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("the native acoustic profile requires an application prompt")
    if "speech_expression" in profile:
        level = profile["speech_expression"]
        if type(level) is not int or level not in range(len(_EXPRESSION_LEVELS)):
            raise ValueError("speech_expression must be an integer from 0 to 4")
    fade = profile.get("speech_end_fade_ms", 0)
    if type(fade) is not int or not 0 <= fade <= 20:
        raise ValueError("speech_end_fade_ms must be an integer from 0 to 20")
    budget = profile.setdefault("max_new_tokens", 160)
    if type(budget) is not int or budget <= 0:
        raise ValueError("max_new_tokens requires a positive integer")
    if not isinstance(profile["speech_worker_url"], str):
        raise ValueError("speech_worker_url requires a loopback Sophon URL")
    if "speech_worker_variants" in profile:
        from training_suite.sophon_acoustic_websocket import speech_variant_path
        from training_suite.sophon_speech import SophonSpeech

        variants = profile["speech_worker_variants"]
        if not isinstance(variants, dict):
            raise ValueError("speech_worker_variants requires named loopback Sophon URLs")
        for name, settings in variants.items():
            speech_variant_path(name)
            url, pacing = _speech_variant_settings(settings, language)
            SophonSpeech(url, segment_pacing=pacing)
    frames = profile.get("max_input_frames", _DEFAULT_INPUT_FRAMES)
    if type(frames) is not int or not 0 < frames <= 6_000:
        raise ValueError("native acoustic input capacity must be between 1 and 6000 frames")
    if "qwen4" in profile:
        from training_suite.models.qwen4_audio_backplane import QWEN4_REASONING_EFFORTS

        pins = profile["qwen4"]
        optional = {"host_expert_layers", "resident_int8_experts", "int8_expert_layers", "single_token_host_experts",
                    "host_expert_cache_mib", "host_expert_cpu_threads", "host_expert_cpu_prefill",
                    *_QWEN4_INT8_KERNEL_FLAGS, *_QWEN4_BF16_KERNEL_FLAGS,
                    "adapter", "reasoning_effort", "defer_eos_in_native_blocks", "attention",
                    "sampling", "thinking_budget", "incremental_speech", "native_direct_stream", "stable_native_prefix",
                    "reference_recurrent_kernels"}
        if (not isinstance(pins, dict) or not _QWEN4_PINS <= pins.keys() <= _QWEN4_PINS | optional
                or not all(_valid_sha256(pins[name]) for name in _QWEN4_PINS)):
            raise ValueError("Qwen4 requires exact native tokenizer and encoder code SHA-256 pins")
        if pins.get("reasoning_effort", "off") not in QWEN4_REASONING_EFFORTS:
            raise ValueError("Qwen4 reasoning_effort must be off, low, high, or xhigh")
        if pins.get("attention", "eager") not in ("eager", "sdpa"):
            raise ValueError("Qwen4 attention must be eager or sdpa")
        from training_suite.models.qwen4_audio_backplane import validate_sampling

        validate_sampling(pins.get("sampling"))
        budget = pins.get("thinking_budget")
        if budget is not None and (type(budget) is not int or not 0 < budget < profile["max_new_tokens"]):
            raise ValueError("Qwen4 thinking_budget must be a positive integer below max_new_tokens")
        if type(pins.get("defer_eos_in_native_blocks", False)) is not bool:
            raise ValueError("Qwen4 defer_eos_in_native_blocks requires a boolean")
        if type(pins.get("incremental_speech", False)) is not bool:
            raise ValueError("Qwen4 incremental_speech requires a boolean")
        if type(pins.get("native_direct_stream", False)) is not bool:
            raise ValueError("Qwen4 native_direct_stream requires a boolean")
        if type(pins.get("stable_native_prefix", False)) is not bool or (
                pins.get("stable_native_prefix") and not pins.get("native_direct_stream")):
            raise ValueError("Qwen4 stable_native_prefix requires native direct streaming")
        if type(pins.get("reference_recurrent_kernels", False)) is not bool:
            raise ValueError("Qwen4 reference_recurrent_kernels requires a boolean")
        expert_layers = pins.get("host_expert_layers", 0)
        if type(expert_layers) is not int or expert_layers < 0:
            raise ValueError("Qwen4 host expert layers require a nonnegative integer")
        single_token = pins.get("single_token_host_experts", False)
        if type(single_token) is not bool or (single_token and not expert_layers):
            raise ValueError("Qwen4 single_token_host_experts requires a boolean and host expert layers when enabled")
        cache_mib = pins.get("host_expert_cache_mib", 0)
        if type(cache_mib) is not int or cache_mib < 0 or (cache_mib and (not expert_layers or single_token)):
            raise ValueError("Qwen4 host_expert_cache_mib requires a nonnegative integer and eager host experts when enabled")
        cpu_threads = pins.get("host_expert_cpu_threads", 0)
        if type(cpu_threads) is not int or cpu_threads < 0 or (cpu_threads and (not expert_layers or single_token or cache_mib)):
            raise ValueError("Qwen4 host_expert_cpu_threads requires host layers and excludes other decode dispatch or cache")
        cpu_prefill = pins.get("host_expert_cpu_prefill", False)
        if type(cpu_prefill) is not bool or (cpu_prefill and not cpu_threads):
            raise ValueError("Qwen4 host_expert_cpu_prefill requires CPU expert threads")
        resident_int8 = pins.get("resident_int8_experts", False)
        if type(resident_int8) is not bool or (resident_int8 and expert_layers):
            raise ValueError("Qwen4 resident_int8_experts requires a boolean and excludes host expert storage")
        selected_int8 = pins.get("int8_expert_layers", [])
        if (not isinstance(selected_int8, list) or any(type(index) is not int or index < 0 for index in selected_int8)
                or len(set(selected_int8)) != len(selected_int8) or (resident_int8 and selected_int8)):
            raise ValueError("Qwen4 int8_expert_layers requires unique nonnegative indices and excludes all-int8 mode")
        for name in _QWEN4_INT8_KERNEL_FLAGS:
            enabled = pins.get(name, False)
            if type(enabled) is not bool or (enabled and not (resident_int8 or selected_int8)):
                raise ValueError(f"Qwen4 {name} requires a boolean and resident int8 expert weights")
        for name in _QWEN4_BF16_KERNEL_FLAGS:
            enabled = pins.get(name, False)
            if type(enabled) is not bool or (enabled and resident_int8):
                raise ValueError(f"Qwen4 {name} requires a boolean and resident BF16 expert weights")
        if "adapter" in pins:
            adapter = pins["adapter"]
            if (not isinstance(adapter, dict) or adapter.keys() != {"path", "sha256"}
                    or not _valid_sha256(adapter["sha256"]) or not isinstance(adapter["path"], str)):
                raise ValueError("Qwen4 adapter requires a local artifact and SHA-256 pin")
            path_to_adapter = (path.parent / adapter["path"]).resolve(strict=True)
            if not path_to_adapter.is_file() or path_to_adapter.suffix != ".safetensors":
                raise ValueError("Qwen4 adapter must be a local safetensors file")
            adapter["path"] = path_to_adapter
    if "prism_video" in profile:
        video = profile["prism_video"]
        if "qwen4" not in profile or "donor_safetensors" not in profile or not isinstance(video, dict):
            raise ValueError("Prism video requires the pinned Qwen4 and Omni towers, metadata and projection")
        source = video.get("source", "qwen3_omni_projected")
        if source not in ("qwen4_original", "qwen3_omni_projected", "qwen4_with_omni_residuals"):
            raise ValueError("Prism video requires a supported encoder source")
        pinned = set(_VIDEO_PROCESSOR_PINS)
        paths = {"processor"}
        optional = {"source", "frame_size"}
        if "image_preprocessor_sha256" in video:
            pinned.add("image_preprocessor_sha256")
        if source != "qwen4_original":
            optional.add("features")
            if source == "qwen3_omni_projected":
                pinned.add("projector_sha256")
                paths.add("projector")
            if video.get("features", "pooler") not in ("pooler", "pooler_deepstack"):
                raise ValueError("Prism Omni video requires a supported feature layout")
            if (source == "qwen4_with_omni_residuals" or "layerwise_projector" in video
                    or "layerwise_projector_sha256" in video):
                if video.get("features") != "pooler_deepstack":
                    raise ValueError("Prism layerwise video requires the Omni DeepStack layout")
                paths.add("layerwise_projector")
                pinned.add("layerwise_projector_sha256")
            shards = video.get("shards")
            if (not isinstance(shards, dict) or not shards
                    or not all(Path(name).name == name and name.endswith(".safetensors") and _valid_sha256(digest)
                               for name, digest in shards.items())):
                raise ValueError("Prism projected video requires exact Omni vision shard pins")
        required = pinned | paths | ({"shards"} if source != "qwen4_original" else set())
        if (not required <= video.keys() <= required | optional
                or not all(_valid_sha256(video[name]) for name in pinned)):
            raise ValueError("Prism video source and pinned configuration do not match")
        frame_size = video.setdefault("frame_size", 128)
        if type(frame_size) is not int or frame_size not in (128, 256, 384):
            raise ValueError("Prism video frame size must be 128, 256, or 384 pixels")
        for name in paths:
            value = video[name]
            if not isinstance(value, str) or not value:
                raise ValueError(f"Prism video {name} requires a local path")
            target = (path.parent / value).resolve(strict=True)
            if not (target.is_dir() if name == "processor" else target.is_file()):
                raise ValueError(f"Prism video {name} has an unexpected file type")
            if name == "layerwise_projector" and target.suffix != ".safetensors":
                raise ValueError("Prism layerwise video needs a local safetensors artifact")
            video[name] = target
    if "mcp" in profile:
        mcp = profile["mcp"]
        required = {"command", "args", "allowlist"}
        if (not isinstance(mcp, dict) or not required <= mcp.keys() <= required | {"result_bindings"}
                or not isinstance(mcp["command"], str) or not mcp["command"]
                or not isinstance(mcp["args"], list) or not all(isinstance(value, str) for value in mcp["args"])
                or not isinstance(mcp["allowlist"], list) or not mcp["allowlist"]
                or not all(isinstance(name, str) and name for name in mcp["allowlist"])):
            raise ValueError("MCP requires a local stdio command, an argument list, and an explicit tool allowlist")
        if "result_bindings" in mcp:
            from training_suite.sophon_runtime import parse_tool_result_bindings

            parse_tool_result_bindings(mcp["result_bindings"], mcp["allowlist"])
    if "phosphor_harness" in profile:
        from training_suite.sophon_acoustic_websocket import read_acoustic_token

        settings = profile["phosphor_harness"]
        required = {"url", "token_file"}
        if ("mcp" in profile or not isinstance(settings, dict) or not required <= settings.keys() <= required | {"shell_timeout_s"}
                or not all(isinstance(settings[key], str) and settings[key] for key in required)):
            raise ValueError("the Phosphor harness requires a local portal URL and token file instead of an MCP profile")
        timeout = settings.get("shell_timeout_s", 15)
        if type(timeout) is not int or not 1 <= timeout <= 270:
            raise ValueError("the foreground shell timeout must be 1 to 270 seconds")
        settings["token_file"] = (path.parent / settings["token_file"]).resolve(strict=True)
        read_acoustic_token(settings["token_file"])
        if "qwen4" in profile:
            profile["qwen4"].setdefault("reasoning_effort", "low")
    return profile


def configure_scoped_cuda(memory_limit_mib: int) -> None:
    """Check the exact broker device and set its PyTorch allocator limit before any model load."""
    import torch

    if not _GPU_UUID.fullmatch(os.environ.get("CUDA_VISIBLE_DEVICES", "")) or torch.cuda.device_count() != 1:
        raise RuntimeError("start the native workload with one CUDA UUID from its broker lease")
    if type(memory_limit_mib) is not int or memory_limit_mib <= 0:
        raise ValueError("a positive CUDA allocator limit is required")
    fraction = memory_limit_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if fraction > 1:
        raise ValueError("CUDA allocator limit exceeds the selected device")
    torch.cuda.set_per_process_memory_fraction(fraction, device=0)


def load_native_acoustic_components(profile: dict, target_width: int):
    """Load the pinned microphone encoder and trained connector on the scoped CUDA device."""
    import torch
    from transformers import AutoFeatureExtractor

    from training_suite.training.acoustic_projection import load_acoustic_connector

    connector = load_acoustic_connector(profile["connector"], device="cuda:0", dtype=torch.float32)
    if connector.config.target_width != target_width:
        raise ValueError("acoustic connector width does not match the selected backplane")
    metadata = {}
    if "donor_safetensors" in profile:
        from training_suite.models.native_omni_towers import load_pinned_omni_audio_tower

        encoder, count = load_pinned_omni_audio_tower(profile["donor_config"], profile["donor_safetensors"], device="cuda:0")
        metadata["acoustic_donor"] = {"format": "safetensors", "tensors": count}
    else:
        from training_suite.training.omni_encoder_bridge import load_omni_audio_encoder_from_gguf

        encoder, _ = load_omni_audio_encoder_from_gguf(
            profile["donor_projector"], omni_source=str(profile["donor_config"]), dtype=torch.bfloat16, device="cuda:0",
        )
    extractor = AutoFeatureExtractor.from_pretrained(profile["donor_config"], local_files_only=True)
    return extractor, encoder, connector, metadata


def load_native_acoustic_embedder(profile: dict, target_width: int):
    from training_suite.models.acoustic_input import qwen_pcm_embedder

    extractor, encoder, connector, metadata = load_native_acoustic_components(profile, target_width)
    return qwen_pcm_embedder(extractor, encoder, connector), metadata


def load_acoustic_stack(profile: dict, memory_limit_mib: int, *, mapped_lookups=False):
    """Load the same scoped native backplane and microphone encoder for serving and evaluation."""
    from training_suite.models.backplane import load_cuda_backplane

    if profile.get("qwen4", {}).get("host_expert_cache_mib", 0) >= memory_limit_mib:
        raise ValueError("Qwen4 host expert cache must leave room in the scoped CUDA allocator for the model")
    configure_scoped_cuda(memory_limit_mib)
    backplane, metadata = _load_backplane(profile, load_cuda_backplane, mapped_lookups=mapped_lookups)
    embed_pcm, donor_metadata = load_native_acoustic_embedder(profile, backplane.signature.hidden_width)
    return backplane, embed_pcm, {**metadata, **donor_metadata}


def load_sessions(profile: dict, memory_limit_mib: int, *, trace_input_digests: bool = False,
                  trace_turn_timing: bool = False, trace_input_pcm_dir: Path | None = None, progressive_speech: bool = False,
                  cache_system_prefix: bool = False, speak_tool_prefaces: bool = True):
    from training_suite.sophon_acoustic_session import AcousticTurnSession, prepare_input_pcm_directory
    from training_suite.sophon_acoustic_websocket import AcousticWebSocketSession
    from training_suite.sophon_addressee import configured_addressee
    from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime, _tool_validators
    from training_suite.sophon_speech import SophonSpeech

    trace_input_pcm_dir = prepare_input_pcm_directory(trace_input_pcm_dir)
    addressee = configured_addressee()
    if progressive_speech and ("qwen4" not in profile or profile["language"] != "en"):
        raise ValueError("progressive speech requires a native Qwen4 profile with English output")
    if cache_system_prefix and "qwen4" not in profile:
        raise ValueError("system prefix caching requires the native Qwen4 backplane")
    prompt = profile["system_prompt"]
    harness_settings = profile.get("phosphor_harness")
    if harness_settings is not None:
        from threading import Lock

        from sophon_harness.tools import FILE_TOOL_ROUNDS, PortalTools, active_tools
        from training_suite.sophon_harness_session import PhosphorConversation, phosphor_live_prompt, phosphor_round_prompt

        class PrismPortalTools(PortalTools):
            def __init__(self, url, token_file):
                self.shell_timeout = harness_settings.get("shell_timeout_s", 15)
                super().__init__(url, token_file, tool_timeout_s=self.shell_timeout + 8)
                self.shell_lock = Lock()
                self.uncertain_shell_calls = set()

            def run_committed_turn(self, runtime, messages, **options):
                self.uncertain_shell_calls = set()
                yield from super().run_committed_turn(runtime, messages, **options)

            def dispatch(self, call, cancelled, **options):
                if call.name != "shell":
                    return super().dispatch(call, cancelled, **options)
                key = json.dumps(call.arguments, sort_keys=True)
                uncertain = self.uncertain_shell_calls
                with self.shell_lock:
                    if key in uncertain:
                        return NativeToolResult(call, "error", {
                            "error": "shell_outcome_unconfirmed", "dispatched": False,
                            "message": "Check the relevant workspace state before making another attempt.",
                        })
                    result = super().dispatch(call, cancelled, **options)
                    if result.status == "error" and isinstance(result.data, dict) and (
                        result.data.get("timed_out") or result.data.get("error") == "tool_transport_unavailable"
                    ):
                        uncertain.add(key)
                    return result

            def _adapter_result(self, name, arguments):
                if name != "shell":
                    return super()._adapter_result(name, arguments)
                timeout = min(arguments.get("timeout_seconds", self.shell_timeout), self.shell_timeout)
                result = super()._adapter_result(name, {**arguments, "timeout_seconds": timeout})
                return {**result, "foreground_timeout_s": timeout}

            def _camera_result(self, call, observe, question, cancelled):
                if observe is not None:
                    observe = partial(observe, cancelled=cancelled)
                return super()._camera_result(call, observe, question, cancelled)

        prompt = phosphor_live_prompt(prompt)
        with PortalTools(harness_settings["url"], harness_settings["token_file"]) as portal:
            definitions = portal.definitions
            _tool_validators(definitions)
            names = sorted(tool["function"]["name"] for tool in definitions)
            harness_metadata = {"tool_count": len(names), "tool_names": names,
                                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    expression = profile.get("speech_expression")
    worker_options = {"voice": profile.get("voice"), "allow_expression": expression != 0,
                      "end_fade_ms": profile.get("speech_end_fade_ms", 0),
                      "allow_affect": profile.get("speech_affect", False)}
    variants = profile.get("speech_worker_variants", {})
    speech_workers = {None: SophonSpeech(profile["speech_worker_url"], **worker_options)}
    for name, settings in variants.items():
        url, pacing = _speech_variant_settings(settings, profile["language"])
        speech_workers[name] = SophonSpeech(url, segment_pacing=pacing, **worker_options)
    native_floor = os.environ.get("PHOSPHOR_TEST_MODEL_FLOOR") == "prism"
    backplane, embed_pcm, metadata = load_acoustic_stack(profile, memory_limit_mib, mapped_lookups=native_floor)
    if variants:
        metadata["speech_worker_variants"] = sorted(variants)
    if harness_settings is not None:
        metadata["phosphor_harness"] = harness_metadata
    if progressive_speech:
        metadata["progressive_speech"] = True
    if cache_system_prefix:
        metadata["system_prefix_cache"] = True
    if not speak_tool_prefaces:
        metadata["speak_tool_prefaces"] = False
    accepts_current_image = getattr(backplane, "accepts_current_image", getattr(backplane, "processor", None) is not None)
    accepts_current_video = getattr(backplane, "accepts_current_video", False)
    if accepts_current_image:
        metadata["current_image"] = True
    if expression is not None:
        metadata["speech_expression"] = expression
    if profile.get("speech_end_fade_ms", 0):
        metadata["speech_end_fade_ms"] = profile["speech_end_fade_ms"]
    messages = [{"role": "system", "content": _speech_prompt(prompt, expression, profile.get("speech_affect", False))},
                {"role": "user", "content": ""}]
    options = {"language": profile["language"], "max_new_tokens": profile["max_new_tokens"]}
    mcp_settings = profile.get("mcp")
    if mcp_settings is not None:
        from mcp import StdioServerParameters

        from training_suite.sophon_mcp import open_local_mcp_tools

        mcp_server = StdioServerParameters(command=mcp_settings["command"], args=mcp_settings["args"])
        result_bindings = mcp_settings.get("result_bindings", ())
        if result_bindings:
            metadata["tool_result_bindings"] = len(result_bindings)

    assess_turn = None
    if native_floor:
        from threading import Event
        from training_suite.sophon_model_floor import ModelTurnPolicy

        if not harness_settings or not getattr(backplane, "direct_acoustic_streaming", False):
            raise ValueError("native Prism floor requires the direct acoustic backplane")

        backplane.native_duplex = True
        floor_embed = getattr(embed_pcm, "floor_embed", embed_pcm)

        def assess_turn(pcm, *, previous_reply=""):
            media = floor_embed(pcm, Event())
            return backplane.native_floor(media, previous_reply=previous_reply)

        ModelTurnPolicy(assess_turn).warmup(lambda **fields: print(json.dumps(fields), flush=True))
        metadata["native_floor"] = "qwen4"

    warmed_prefix = None
    if cache_system_prefix and harness_settings is not None and getattr(backplane, "stable_native_prefix", False):
        import torch
        from training_suite.models.qwen4_audio_backplane import Qwen4SystemPrefixCache
        from training_suite.sophon_runtime import _TASK_SPEECH_GUIDANCE, _UPDATE_NAME, _UPDATE_TOOL, _with_system_notice

        print(json.dumps({"status": "models-resident", "phase": "native-system-prefix-warmup"}), flush=True)
        with PrismPortalTools(harness_settings["url"], harness_settings["token_file"]) as tools:
            definitions = tools.definitions
            warm_messages = messages
            inventory = getattr(tools, "native_prefix_context", None)
            if callable(inventory):
                definitions, context = inventory(visual_session=callable(getattr(backplane, "observe_camera", None)))
                if context:
                    system, *history = messages
                    warm_messages = [{**system, "content": f"{system['content']}\n\n{context}"}, *history]
            visible = active_tools(definitions, warm_messages, 1)
            task_speech = bool(definitions) and speak_tool_prefaces
            if task_speech and not any(tool["function"]["name"] == _UPDATE_NAME for tool in visible):
                visible = [*visible, _UPDATE_TOOL]
            prompt = phosphor_round_prompt(warm_messages, visible, 1)
            index = 1
            if task_speech:
                prompt, index = _with_system_notice(prompt, index, _TASK_SPEECH_GUIDANCE)
            direct, direct_tools, _ = backplane.direct_acoustic_prompt(prompt, visible, index)
            warmed_prefix = Qwen4SystemPrefixCache()
            with torch.inference_mode():
                from training_suite.models.qwen4_audio_backplane import TURN_REASONING
                token = TURN_REASONING.set("off") if getattr(backplane, "native_duplex", False) else None
                try:
                    packed = backplane.pack(direct, tools=direct_tools, cache_system_prefix=True)
                finally:
                    if token is not None:
                        TURN_REASONING.reset(token)
                metadata["native_warmed_prefix_tokens"] = backplane.warm_system_prefix(packed, warmed_prefix)
                # The initial addressed-turn decision exposes a conversational
                # control tool. Later native rounds have a distinct catalog.
                if task_speech and direct_tools != visible:
                    task = backplane.pack(prompt, tools=visible, cache_system_prefix=True)
                    task_prefix = Qwen4SystemPrefixCache()
                    if tokens := backplane.warm_system_prefix(task, task_prefix):
                        warmed_prefix.task_prefix = task_prefix
                        metadata["native_warmed_task_prefix_tokens"] = tokens

    tasks = None
    if managed_task_service is not None and harness_settings is not None and "qwen4" in profile:
        tasks = managed_task_service(backplane, harness_settings)
        embed_pcm = tasks.admission.foreground(embed_pcm)
        if assess_turn is not None:
            assess_turn = tasks.admission.foreground(assess_turn)

    @contextmanager
    def factory(*, speech_variant=None):
        prefix_cache = warmed_prefix
        if cache_system_prefix and prefix_cache is None:
            from training_suite.models.qwen4_audio_backplane import Qwen4SystemPrefixCache

            prefix_cache = Qwen4SystemPrefixCache()
        runtime = NativeTurnRuntime(backplane, speech_workers[speech_variant], progressive_speech=progressive_speech,
                                    system_prefix_cache=prefix_cache, speak_tool_prefaces=speak_tool_prefaces,
                                    addressee=addressee)
        with ExitStack() as stack:
            if harness_settings is not None:
                tools = stack.enter_context(PrismPortalTools(harness_settings["url"], harness_settings["token_file"]))
                run_turn = partial(tools.run_committed_turn, runtime, select_tools=active_tools,
                                   prepare_messages=phosphor_round_prompt, max_tool_rounds=FILE_TOOL_ROUNDS, **options)
                if "qwen4" in profile:
                    run_turn = PhosphorConversation(run_turn, conversation_visual=getattr(backplane, "conversation_visual", None))
                if tasks is not None:
                    run_turn = tasks.admission.foreground_stream(run_turn)
            elif mcp_settings is None:
                run_turn = partial(runtime.run_committed_turn, **options)
            else:
                tools = stack.enter_context(open_local_mcp_tools(mcp_server, allowlist=mcp_settings["allowlist"]))
                run_turn = partial(tools.run_committed_turn, runtime, tool_result_bindings=result_bindings, **options)
            session = stack.enter_context(AcousticTurnSession(
                run_turn, embed_pcm, max_input_frames=profile.get("max_input_frames", _DEFAULT_INPUT_FRAMES),
                trace_input_digests=trace_input_digests,
                trace_turn_timing=trace_turn_timing,
                trace_input_pcm_dir=trace_input_pcm_dir,
            ))
            yield AcousticWebSocketSession(session, messages, accepts_current_image=accepts_current_image,
                                           accepts_current_video=accepts_current_video, assess_turn=assess_turn)

    factory.tasks = tasks
    return factory, {"architecture": backplane.signature.architecture, **metadata}


def _place_qwen4_experts(model, host_tables, settings):
    from training_suite.models.qwen4_audio_backplane import enable_fused_bf16_experts, place_qwen4_compute

    storage_count = settings.get("host_expert_layers", 0)
    layer_count = model.config.num_hidden_layers
    if storage_count > layer_count:
        raise ValueError("Qwen4 host expert storage exceeds the native depth")
    host_layers = tuple(range(layer_count - storage_count, layer_count))
    int8_layers = (tuple(range(layer_count)) if settings.get("resident_int8_experts", False)
                   else tuple(sorted(settings.get("int8_expert_layers", []))))
    if any(index >= layer_count for index in int8_layers):
        raise ValueError("Qwen4 int8 expert storage exceeds the native depth")
    if set(host_layers).intersection(int8_layers):
        raise ValueError("Qwen4 int8 and host expert placement overlap")
    all_int8 = len(int8_layers) == layer_count
    single_token = settings.get("single_token_host_experts", False)
    cache_mib = settings.get("host_expert_cache_mib", 0)
    cpu_threads = settings.get("host_expert_cpu_threads", 0)
    cpu_prefill = settings.get("host_expert_cpu_prefill", False)
    int8_decode, int8_prefill = (settings.get(name, False) for name in _QWEN4_INT8_KERNEL_FLAGS)
    bf16_decode, bf16_prefill = (settings.get(name, False) for name in _QWEN4_BF16_KERNEL_FLAGS)
    if (bf16_decode or bf16_prefill) and len(host_layers) + len(int8_layers) == layer_count:
        raise ValueError("fused BF16 experts require at least one resident BF16 layer")
    metadata = {"native_host_expert_layers": list(host_layers)}
    if int8_layers:
        from training_suite.models.qwen4_int8_experts import prepare_resident_int8_experts

        int8_bytes = prepare_resident_int8_experts(model, layers=int8_layers,
                                                   fused_decode=int8_decode, fused_prefill=int8_prefill)
        if all_int8:
            metadata.update(native_expert_storage="int8_group128", native_routed_expert_weight_bytes=int8_bytes)
        else:
            metadata.update(native_expert_storage="mixed_bf16_int8_group128",
                            native_resident_int8_expert_layers=list(int8_layers),
                            native_resident_int8_expert_weight_bytes=int8_bytes)
    place_qwen4_compute(model, host_tables, host_expert_layers=host_layers, single_token_host_experts=single_token,
                        host_expert_cache_mib=cache_mib, host_expert_cpu_threads=cpu_threads,
                        host_expert_cpu_prefill=cpu_prefill)
    if single_token:
        metadata["native_single_token_host_experts"] = True
    if cache_mib:
        metadata["native_host_expert_cache_mib"] = cache_mib
    if cpu_threads:
        import torch

        metadata["native_host_expert_cpu_threads"] = torch.get_num_threads()
        metadata["native_host_expert_cpu_prefill"] = cpu_prefill
    if bf16_decode or bf16_prefill:
        metadata["native_fused_bf16_expert_layers"] = enable_fused_bf16_experts(
            model, host_expert_layers=host_layers, int8_expert_layers=int8_layers,
            decode=bf16_decode, prefill=bf16_prefill,
        )
    mixed = bool(int8_layers) and not all_int8
    for precision, do_decode, do_prefill in (
        ("int8", int8_decode, int8_prefill), ("bf16", bf16_decode, bf16_prefill),
    ):
        prefix = f"native_{precision}_expert" if mixed else "native_expert"
        if do_decode:
            metadata[f"{prefix}_decode_kernel"] = f"triton_{precision}_single_token"
        if do_prefill:
            metadata[f"{prefix}_prefill_kernel"] = f"triton_grouped_{precision}"
    return metadata


def _load_backplane(profile: dict, load_default, *, mapped_lookups=False):
    model_path = profile["model"]
    if "qwen4" not in profile:
        backplane, attention = load_default(model_path)
        return backplane, {"attention": attention}

    from training_suite.models.qwen4_audio_backplane import (
        Qwen4AudioBackplane,
        load_qwen4_conditional_checkpoint,
        load_qwen4_text_checkpoint,
        qwen4_text_trunk,
        verified_qwen4_codec,
    )

    settings = profile["qwen4"]
    if settings.get("reference_recurrent_kernels"):
        import inspect
        from transformers.models.qwen4_moe import modeling_qwen4_moe

        modeled = modeling_qwen4_moe.torch_recurrent_gated_delta_rule
        modeling_qwen4_moe.torch_recurrent_gated_delta_rule = inspect.unwrap(modeled)
        modeling_qwen4_moe.causal_conv1d_update = inspect.unwrap(modeling_qwen4_moe.causal_conv1d_update)
    attention = settings.get("attention", "eager")
    tokenizer, codec = verified_qwen4_codec(model_path, **{name: settings[name] for name in _QWEN4_PINS})
    video = profile.get("prism_video")
    if video is None:
        model, host_tables = load_qwen4_text_checkpoint(model_path, attention=attention)
    else:
        composite = load_qwen4_conditional_checkpoint(model_path, attention=attention)
        model, host_tables = qwen4_text_trunk(composite)
    # Release the concatenated CPU table before touching the expert banks.
    # Otherwise the two resident copies compete for host memory at startup.
    mapped_bytes = 0
    if mapped_lookups:
        from training_suite.models.qwen4_mapped_lookup import map_frozen_lookups

        mapped_bytes = map_frozen_lookups(model, model_path)
        host_tables = set()
    metadata = _place_qwen4_experts(model, host_tables, settings)
    if mapped_lookups:
        metadata["mapped_lookup_bytes"] = mapped_bytes
    if settings.get("reference_recurrent_kernels"):
        metadata["native_recurrent_kernels"] = "pytorch-reference"
    options = (model, tokenizer, codec.Qwen4ChatEncoder(tokenizer), codec.parse_assistant_response_ids)
    reasoning_effort = settings.get("reasoning_effort")
    defer_eos = settings.get("defer_eos_in_native_blocks", False)
    decoding = {key: settings[key] for key in ("sampling", "thinking_budget", "incremental_speech",
                                               "native_direct_stream", "stable_native_prefix") if key in settings}
    host_bytes = sum(tensor.nbytes for name, tensor in model.named_parameters() if name in host_tables)
    metadata.update(attention=attention, native_host_ngram_lookup_bytes=host_bytes + mapped_bytes)
    if reasoning_effort is not None:
        metadata["native_reasoning_effort"] = reasoning_effort
    if defer_eos:
        metadata["defer_eos_in_native_blocks"] = True
    if decoding:
        metadata["native_decoding"] = decoding
    if "adapter" in settings:
        from training_suite.models.qwen4_tool_adapter import load_attention_adapter

        adapter = settings["adapter"]
        metadata["native_attention_adapter_targets"] = load_attention_adapter(
            model, model_path, adapter["path"], adapter["sha256"],
        )
        metadata["native_attention_adapter_sha256"] = adapter["sha256"]
    if video is None:
        return Qwen4AudioBackplane(*options, reasoning_effort=reasoning_effort,
                                  defer_eos_in_native_blocks=defer_eos, **decoding), metadata
    from training_suite.models.qwen4_video_backplane import (
        Qwen4VideoBackplane, load_combined_video, load_original_image, load_original_video, load_video_projection,
    )

    source = video.get("source", "qwen3_omni_projected")
    if source == "qwen4_original":
        formatter, encode, count = load_original_video(video, composite, device="cuda:0")
    elif source == "qwen4_with_omni_residuals":
        formatter, encode, count = load_combined_video(
            video, composite, profile["donor_config"], profile["donor_safetensors"],
            device="cuda:0", model_root=model_path,
        )
        metadata["video_feature_layout"] = video["features"]
        metadata["video_layerwise_sha256"] = video["layerwise_projector_sha256"]
    else:
        formatter, encode, count = load_video_projection(video, profile["donor_config"], profile["donor_safetensors"],
                                                         composite.config.vision_config, width=model.config.hidden_size,
                                                         device="cuda:0", model_root=model_path)
        metadata["video_projection_sha256"] = video["projector_sha256"]
        metadata["video_feature_layout"] = video.get("features", "pooler")
        if "layerwise_projector" in video:
            metadata["video_layerwise_sha256"] = video["layerwise_projector_sha256"]
    metadata.update(current_video=True, native_video_tensors=count, video_encoder_source=source,
                    video_frame_size=video.get("frame_size", 128))
    encode_image = None
    if "image_preprocessor_sha256" in video:
        encode_image, image_count = load_original_image(video, composite, device="cuda:0")
        metadata.update(current_image=True, native_image_tensors=image_count,
                        image_encoder_source="qwen4_original", image_preprocessor_sha256=video["image_preprocessor_sha256"])
    return Qwen4VideoBackplane(*options, geometry=composite.model, formatter=formatter, encode_video=encode,
                              encode_image=encode_image, reasoning_effort=reasoning_effort,
                              defer_eos_in_native_blocks=defer_eos, **decoding), metadata


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--origin", action="append", default=[], help="Allowed loopback browser origin")
    parser.add_argument("--speech-expression", type=int, choices=range(len(_EXPRESSION_LEVELS)),
                        help="Override the profile's spoken delivery level, from 0 flat to 4 exuberant")
    parser.add_argument("--trace-input-digests", action="store_true",
                        help="Write committed audio frame counts and SHA-256 digests to the server diagnostic log")
    parser.add_argument("--trace-input-pcm-dir", type=Path,
                        help="Save the exact committed PCM in a private directory during controlled replay")
    parser.add_argument("--trace-turn-timing", action="store_true",
                        help="Write turn timestamps and native Qwen4 decode counts without recording content")
    parser.add_argument("--transcript-dir", type=Path,
                        help="Record each turn's input audio, raw model output with thinking, and reply text here")
    parser.add_argument("--progressive-speech", action="store_true",
                        help="Test committed Qwen4 sentence streaming with a stock Talker using T32_SPLIT=1")
    parser.add_argument("--cache-system-prefix", action="store_true",
                        help="Test native Qwen4 prompt prefill reuse within the current voice session")
    parser.add_argument("--no-tool-prefaces", action="store_true",
                        help="Publish spoken replies only after the model has completed its tool calls")


def run_cli(args: argparse.Namespace) -> None:
    if getattr(args, "transcript_dir", None) is not None:
        import os

        os.environ["PHOSPHOR_TRANSCRIPT_DIR"] = str(args.transcript_dir.resolve())
    from training_suite.sophon_acoustic_websocket import PATH, read_acoustic_token, serve_acoustic_websocket

    try:
        profile = read_profile(args.profile)
        harness = profile.get("phosphor_harness")
        token = read_acoustic_token(harness["token_file"]) if harness is not None else None
        if args.speech_expression is not None:
            profile["speech_expression"] = args.speech_expression
        factory, runtime = load_sessions(profile, args.cuda_memory_limit_mib, trace_input_digests=args.trace_input_digests,
                                         trace_turn_timing=args.trace_turn_timing,
                                         trace_input_pcm_dir=args.trace_input_pcm_dir,
                                         progressive_speech=args.progressive_speech,
                                         cache_system_prefix=args.cache_system_prefix,
                                         speak_tool_prefaces=not args.no_tool_prefaces)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Sophon native server startup failed: {exc}") from exc

    for suffix, enabled in (("input_digest", args.trace_input_digests or args.trace_input_pcm_dir is not None),
                            ("turn_timing", args.trace_turn_timing)):
        if not enabled:
            continue
        import logging

        logger = logging.getLogger(f"training_suite.sophon_acoustic_session.{suffix}")
        logger.addHandler(logging.StreamHandler())
        logger.setLevel(logging.INFO)
        logger.propagate = False

    async def run() -> None:
        # A single model lane also serializes the donor encoder's capture hooks.
        async with serve_acoustic_websocket(
            factory, port=args.port, allowed_origins=args.origin, max_sessions=1, token=token,
            accepts_current_image=runtime.get("current_image", False),
            accepts_current_video=runtime.get("current_video", False),
            speech_variants={name: partial(factory, speech_variant=name)
                             for name in runtime.get("speech_worker_variants", ())},
        ) as server:
            port = server.sockets[0].getsockname()[1]
            with ExitStack() as stack:
                stop_tasks = None
                if (tasks := getattr(factory, "tasks", None)) is not None:
                    try:
                        stack.enter_context(tasks.running())
                        runtime["background_task_workers"] = tasks.workers
                        stop_tasks = asyncio.Event()
                    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
                        import logging

                        logging.getLogger(__name__).warning("Durable Prism tasks could not start: %s", error)
                        runtime["background_task_workers"] = 0
                print(json.dumps({"status": "ready", "url": f"ws://127.0.0.1:{port}{PATH}", **runtime}), flush=True)
                if stop_tasks is None:
                    await server.serve_forever()
                else:
                    loop = asyncio.get_running_loop()
                    loop.add_signal_handler(signal.SIGTERM, stop_tasks.set)
                    try:
                        await stop_tasks.wait()
                    finally:
                        loop.remove_signal_handler(signal.SIGTERM)

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
