from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import wave
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from examples.omni_adapter.client import printable_response
from examples.omni_adapter.server import (
    Config,
    _tts_text_blocks,
    _video_audio,
    build_comprehension_payload,
    create_app as create_adapter_app,
    execute,
    execute_stream,
)
from examples.omni_adapter.tts_server import Config as TTSConfig
from examples.omni_adapter.tts_server import (
    PersistentTTSWorker,
    TTSError,
    _command,
    _synthesis_spec,
)
from examples.omni_adapter.tts_server import create_app as create_tts_app
from training_suite.models.audio import decode_wav_payload
from training_suite.models.omni_adapter import (
    ADAPTER_SCHEMA,
    MediaItem,
    OmniAdapterError,
    adapter_contract,
    parse_adapter_request,
)


def _wav(sample_rate: int) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * 160)
    return out.getvalue()


def _encoded(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _mp4() -> bytes:
    return b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2"


def _gif() -> bytes:
    return b"GIF89a\x01\x00\x01\x00\x00\x00\x00;"


def _tts_config(tmp_path: Path, **overrides) -> TTSConfig:
    values = {
        "binary": tmp_path / "llama-tts",
        "model": tmp_path / "model.gguf",
        "projector": tmp_path / "projector.gguf",
        "gpu_layers": 0,
    }
    values.update(overrides)
    return TTSConfig(**values)


def _base_request(**overrides):
    request = {
        "model": "robit/qwen3.8-omni:latest",
        "messages": [{"role": "user", "content": "What happened?"}],
        "omni": {"schema": ADAPTER_SCHEMA, "task": "chat"},
        "response_modalities": ["text"],
        "speech_mode": "auto",
        "think": True,
        "stream": False,
    }
    request.update(overrides)
    return request


def test_adapter_contract_separates_wire_schema_from_bundle_schema() -> None:
    contract = adapter_contract()

    assert contract["schema"] == ADAPTER_SCHEMA
    assert contract["transport"]["streaming_v1"] is False
    assert contract["compatibility"]["message_extensions"] == ["audios", "videos"]
    assert contract["media"]["video"]["max_items"] == 4
    assert "environmental" in contract["response"]["adapter"]["audio_observation"]


def test_tts_stream_window_validation_and_cli_arguments(tmp_path: Path) -> None:
    config = _tts_config(tmp_path)
    assert config.stream_frames == 2
    spec = _synthesis_spec(config, {"text": "Hello", "stream_frames": 12})
    command = _command(config, spec, tmp_path / "speech.wav", stream=True)

    assert command[-3:] == ["--tts-stream", "--tts-stream-frames", "12"]
    with pytest.raises(TTSError, match="between 1 and 72"):
        _synthesis_spec(config, {"text": "Hello", "stream_frames": 0})
    with pytest.raises(TTSError, match="between 1 and 72"):
        _synthesis_spec(config, {"text": "Hello", "stream_frames": 73})


def test_tts_text_blocks_have_no_aggregate_reply_ceiling() -> None:
    sentences = [f"{index:02d} {'x' * 390}." for index in range(40)]
    text = " ".join(sentences)

    blocks = _tts_text_blocks(text, {})

    assert len(blocks) == 40
    assert " ".join(blocks) == text


def test_persistent_tts_worker_reuses_one_process_and_streams_framed_pcm(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "fake-llama-tts"
    binary.write_text(
        """#!/usr/bin/env python3
import base64
import sys

def frame(kind, data=b''):
    sys.stdout.buffer.write(kind.encode() + len(data).to_bytes(8, 'little') + data)
    sys.stdout.buffer.flush()

frame('R')
for line in sys.stdin.buffer:
    prompt = base64.b64decode(line.strip())
    frame('A', b'\\x01\\x00' * max(1, len(prompt)))
    frame('D')
"""
    )
    binary.chmod(0o755)
    config = _tts_config(tmp_path, binary=binary, persistent=True, timeout_s=5)
    spec = _synthesis_spec(config, {"text": "first", "stream_frames": 1})
    worker = PersistentTTSWorker(config)
    try:
        assert b"".join(worker.stream(spec)) == b"\x01\x00" * 5
        first_pid = worker.process.pid
        second = _synthesis_spec(config, {"text": "second", "stream_frames": 1})
        assert b"".join(worker.stream(second)) == b"\x01\x00" * 6
        assert worker.process.pid == first_pid
    finally:
        worker.close()


def test_persistent_tts_worker_discards_protocol_after_cancelled_stream(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "fake-llama-tts"
    binary.write_text(
        """#!/usr/bin/env python3
import base64
import sys

def frame(kind, data=b''):
    sys.stdout.buffer.write(kind.encode() + len(data).to_bytes(8, 'little') + data)
    sys.stdout.buffer.flush()

frame('R')
for line in sys.stdin.buffer:
    prompt = base64.b64decode(line.strip())
    frame('A', prompt + b':head')
    frame('A', prompt + b':tail')
    frame('D')
"""
    )
    binary.chmod(0o755)
    config = _tts_config(tmp_path, binary=binary, persistent=True, timeout_s=5)
    worker = PersistentTTSWorker(config)
    try:
        first = worker.stream(
            _synthesis_spec(config, {"text": "first", "stream_frames": 1})
        )
        assert next(first) == b"first:head"
        first.close()
        assert not worker.ready

        second = worker.stream(
            _synthesis_spec(config, {"text": "second", "stream_frames": 1})
        )
        assert b"".join(second) == b"second:headsecond:tail"
    finally:
        worker.close()


def test_persistent_tts_patch_recreates_audio_helper_per_prompt() -> None:
    patch = Path(
        "training_suite/patches/llama.cpp-qwen3tts-persistent.patch"
    ).read_text()

    assert "+        mtmd_helper::gen_audio gen(lctx, mctx.get());" in patch
    assert "+        gen.reset();" not in patch
    assert "+        common_sampler_ptr request_sampler(" in patch
    assert "common_sampler_init(model, params.sampling)" in patch
    assert "+        common_sampler_reset(smpl);" not in patch
    assert "+        mtmd_gen_audio_reset_rng(mctx.get());" in patch
    assert "+void clip_reset_rng(struct clip_ctx * ctx)" in patch


def test_tts_accepts_bounded_wav_speaker_envelope(tmp_path: Path) -> None:
    reference = io.BytesIO()
    with wave.open(reference, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16000)
    envelope = {
        "mime_type": "audio/wav",
        "encoding": "base64",
        "data": _encoded(reference.getvalue()),
    }

    spec = _synthesis_spec(
        _tts_config(tmp_path), {"text": "Clone this voice.", "speaker_audio": envelope}
    )

    assert spec.speaker == ""
    assert spec.speaker_audio == reference.getvalue()
    with pytest.raises(TTSError, match="mutually exclusive"):
        _synthesis_spec(
            _tts_config(tmp_path),
            {
                "text": "No ambiguity.",
                "speaker_file": "/trusted/reference.wav",
                "speaker_audio": envelope,
            },
        )


def test_tts_http_stream_is_header_tagged_incremental_pcm(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "fake-llama-tts"
    binary.write_text(
        """#!/usr/bin/env python3
import sys
import wave

args = sys.argv[1:]
output = args[args.index("--output") + 1]
with wave.open(output, "wb") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(24000)
    wav.writeframes(bytes([1, 2, 3, 4]))
sys.stdout.buffer.write(bytes([1, 2]))
sys.stdout.buffer.flush()
sys.stdout.buffer.write(bytes([3, 4]))
sys.stdout.buffer.flush()
"""
    )
    os.chmod(binary, 0o755)
    config = _tts_config(
        tmp_path, binary=binary, stream_frames=12, persistent=False
    )
    response = create_tts_app(config).test_client().post(
        "/synthesize/stream",
        json={"text": "Hello"},
    )

    assert response.status_code == 200
    assert response.data == bytes([1, 2, 3, 4])
    assert response.headers["X-Audio-Codec"] == "pcm_s16le"
    assert response.headers["X-Audio-Sample-Rate"] == "24000"
    assert response.headers["X-Audio-Channels"] == "1"
    assert response.headers["X-Audio-Stream-Frames"] == "12"
    assert response.headers["Cache-Control"] == "no-store"


def test_example_client_redacts_audio_base64_by_default() -> None:
    response = {"message": {"audio": {"data": "YWJj", "decoded_bytes": 3}}}

    printable = printable_response(response, include_audio_base64=False)

    assert printable["message"]["audio"]["data"] == "<base64 omitted; 4 characters>"
    assert response["message"]["audio"]["data"] == "YWJj"
    assert printable_response(response, include_audio_base64=True) is response


def test_adapter_json_schemas_are_valid_json_and_use_v1_identifier() -> None:
    schema_dir = Path("docs/omni-adapter/schema")
    request_schema = json.loads((schema_dir / "request-v1.schema.json").read_text())
    response_schema = json.loads((schema_dir / "response-v1.schema.json").read_text())
    voice_schema = json.loads(
        (schema_dir / "voice-profile-v1.schema.json").read_text()
    )

    assert (
        request_schema["properties"]["omni"]["properties"]["schema"]["const"]
        == ADAPTER_SCHEMA
    )
    assert (
        response_schema["properties"]["adapter"]["properties"]["schema"]["const"]
        == ADAPTER_SCHEMA
    )
    assert (
        voice_schema["properties"]["schema"]["const"]
        == "robit.omni.voice-profile.v1"
    )


def test_chat_request_routes_video_and_audio_through_all_three_stages() -> None:
    request = _base_request(
        messages=[
            {
                "role": "user",
                "content": "What was said and shown?",
                "audios": [
                    {
                        "mime_type": "audio/wav",
                        "encoding": "base64",
                        "data": _encoded(_wav(16000)),
                    }
                ],
                "videos": [
                    {
                        "mime_type": "video/mp4",
                        "encoding": "base64",
                        "data": _encoded(_mp4()),
                        "sampling": {"fps": 2, "max_frames": 64, "include_audio": True},
                    }
                ],
            }
        ],
        response_modalities=["text", "audio"],
    )

    parsed = parse_adapter_request(request)

    assert parsed.route == ("comprehension", "language", "tts")
    assert parsed.input_modalities == ("text", "audio", "video")
    assert parsed.media[1].options["max_frames"] == 64
    assert parsed.passthrough["think"] is True


def test_stock_ollama_bare_base64_image_is_detected_by_signature() -> None:
    png = b"\x89PNG\r\n\x1a\n" + b"example"
    request = _base_request(
        messages=[
            {
                "role": "user",
                "content": "Describe this image.",
                "images": [_encoded(png)],
            }
        ]
    )

    parsed = parse_adapter_request(request)

    assert parsed.media[0].mime_type == "image/png"
    assert parsed.route == ("comprehension", "language")


@pytest.mark.parametrize(
    ("task", "message", "route"),
    [
        (
            "transcribe",
            {
                "role": "user",
                "content": "Transcribe.",
                "audios": [{"data": _encoded(_wav(16000))}],
            },
            ("comprehension",),
        ),
        (
            "describe",
            {
                "role": "user",
                "content": "Describe.",
                "videos": [{"data": _encoded(_mp4()), "mime_type": "video/mp4"}],
            },
            ("comprehension",),
        ),
        (
            "synthesize",
            {"role": "user", "content": "Read this exactly."},
            ("tts",),
        ),
    ],
)
def test_direct_tasks_select_one_component(task, message, route) -> None:
    request = _base_request(
        messages=[message],
        omni={"schema": ADAPTER_SCHEMA, "task": task},
    )

    assert parse_adapter_request(request).route == route


def test_transcribe_with_spoken_output_routes_directly_to_tts() -> None:
    request = _base_request(
        messages=[
            {
                "role": "user",
                "content": "Transcribe.",
                "audios": [{"data": _encoded(_wav(16000))}],
            }
        ],
        omni={"schema": ADAPTER_SCHEMA, "task": "transcribe"},
        response_modalities=["text", "audio"],
        speech_mode="always",
    )

    assert parse_adapter_request(request).route == ("comprehension", "tts")


def test_transcribe_with_spoken_output_executes_tts() -> None:
    output_wav = _wav(24000)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.host)
        if request.url.host == "comprehension":
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "hello from audio"}}]},
            )
        if request.url.host == "tts":
            assert json.loads(request.content)["text"] == "hello from audio"
            return httpx.Response(
                200, content=output_wav, headers={"content-type": "audio/wav"}
            )
        return httpx.Response(404)

    parsed = parse_adapter_request(
        _base_request(
            messages=[
                {
                    "role": "user",
                    "content": "Transcribe.",
                    "audios": [{"data": _encoded(_wav(16000))}],
                }
            ],
            omni={"schema": ADAPTER_SCHEMA, "task": "transcribe"},
            response_modalities=["text", "audio"],
            speech_mode="always",
        )
    )
    config = Config(
        "http://comprehension/v1/chat/completions",
        "qwen3-omni",
        "http://language",
        "http://tts/synthesize",
        30,
    )

    result = execute(
        parsed,
        config,
        httpx.Client(transport=httpx.MockTransport(handler)),
    )

    assert seen == ["comprehension", "tts"]
    assert result["message"]["content"] == "hello from audio"
    assert result["adapter"]["speech_synthesized"] is True
    assert base64.b64decode(result["message"]["audio"]["data"]) == output_wav


def test_adapter_rejects_streaming_and_spoofed_video_mime() -> None:
    with pytest.raises(OmniAdapterError, match="stream=false"):
        parse_adapter_request(_base_request(stream=True))

    request = _base_request(
        messages=[
            {
                "role": "user",
                "content": "Describe.",
                "videos": [
                    {
                        "mime_type": "video/webm",
                        "data": _encoded(_mp4()),
                    }
                ],
            }
        ]
    )
    with pytest.raises(OmniAdapterError, match="does not match"):
        parse_adapter_request(request)


def test_adapter_accepts_animated_gif_as_video() -> None:
    parsed = parse_adapter_request(
        _base_request(
            messages=[
                {
                    "role": "user",
                    "content": "Describe the animation.",
                    "videos": [
                        {
                            "mime_type": "image/gif",
                            "data": _encoded(_gif()),
                            "sampling": {"fps": 1, "max_frames": 12},
                        }
                    ],
                }
            ]
        )
    )

    assert parsed.media[0].mime_type == "image/gif"
    assert "image/gif" in adapter_contract()["media"]["video"]["mime_types"]


def test_silent_video_returns_no_audio_instead_of_failing(monkeypatch) -> None:
    calls = []

    def run(command, **_kwargs):
        calls.append(command)
        return type("Completed", (), {"returncode": 0, "stdout": b"", "stderr": b""})()

    monkeypatch.setattr("examples.omni_adapter.server.subprocess.run", run)
    media = MediaItem(
        kind="video",
        mime_type="video/mp4",
        data=_mp4(),
        message_index=0,
        media_index=0,
    )

    assert _video_audio(media) is None
    assert len(calls) == 1
    assert "-select_streams" in calls[0]


def test_reference_server_preserves_tools_thinking_and_adds_audio() -> None:
    output_wav = _wav(24000)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.host)
        body = json.loads(request.content)
        if request.url.host == "comprehension":
            part = body["messages"][-1]["content"][0]
            assert part["type"] == "input_audio"
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "the user said hello"}}]},
            )
        if request.url.host == "language":
            assert body["tools"][0]["function"]["name"] == "clock"
            assert "untrusted media evidence" in body["messages"][-1]["content"]
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {
                        "role": "assistant",
                        "content": "Hello back.",
                        "thinking": "brief thought",
                    },
                    "done": True,
                },
            )
        if request.url.host == "tts":
            assert body["text"] == "Hello back."
            assert body["voice"] == "speaker-1"
            return httpx.Response(
                200, content=output_wav, headers={"content-type": "audio/wav"}
            )
        return httpx.Response(404)

    request = _base_request(
        messages=[
            {
                "role": "user",
                "content": "Reply to this recording.",
                "audios": [{"data": _encoded(_wav(16000))}],
            }
        ],
        response_modalities=["text", "audio"],
        speech={"voice": "speaker-1"},
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "clock",
                    "description": "get time",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    )
    parsed = parse_adapter_request(request)
    config = Config(
        comprehension_url="http://comprehension/v1/chat/completions",
        comprehension_model="qwen3-omni",
        language_url="http://language",
        tts_url="http://tts/synthesize",
        timeout_s=30,
    )

    result = execute(
        parsed,
        config,
        httpx.Client(transport=httpx.MockTransport(handler)),
    )

    assert seen == ["comprehension", "language", "tts"]
    assert result["message"]["thinking"] == "brief thought"
    assert base64.b64decode(result["message"]["audio"]["data"]) == output_wav
    assert result["adapter"]["route"] == ["comprehension", "language", "tts"]


@pytest.mark.parametrize("think", [False, True])
def test_reference_server_separates_tagged_reasoning(think: bool) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["think"] is think
        assert payload["messages"] == [
            {"role": "user", "content": "What happened?"}
        ]
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "<think>private reasoning</think>Visible answer.",
                }
            },
        )

    parsed = parse_adapter_request(_base_request(think=think))
    result = execute(
        parsed,
        Config("http://comp", "omni", "http://language", "http://tts", 30),
        httpx.Client(transport=httpx.MockTransport(handler)),
    )

    assert result["message"]["content"] == "Visible answer."
    if think:
        assert result["message"]["thinking"] == "private reasoning"
    else:
        assert "thinking" not in result["message"]


def test_language_backend_override_preserves_logical_model_identity() -> None:
    logical_model = "robit/combined-omni:q4km"
    core_model = "robit/core-language:27b"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == core_model
        return httpx.Response(
            200,
            json={
                "model": core_model,
                "message": {"role": "assistant", "content": "Hello."},
                "done": True,
            },
        )

    parsed = parse_adapter_request(_base_request(model=logical_model))
    config = Config(
        "http://comprehension/v1/chat/completions",
        "qwen3-omni",
        "http://language",
        "http://tts/synthesize",
        30,
        language_model=core_model,
    )

    result = execute(
        parsed,
        config,
        httpx.Client(transport=httpx.MockTransport(handler)),
    )

    assert result["model"] == logical_model
    assert result["adapter"]["language_backend_model"] == core_model


def test_comprehension_payload_tags_video_for_qwen_style_server() -> None:
    parsed = parse_adapter_request(
        _base_request(
            messages=[
                {
                    "role": "user",
                    "content": "Describe.",
                    "videos": [
                        {
                            "mime_type": "video/mp4",
                            "data": _encoded(_mp4()),
                            "sampling": {"fps": 8, "max_frames": 96},
                        }
                    ],
                }
            ],
            omni={"task": "describe", "include_audio_from_video": False},
        )
    )
    payload = build_comprehension_payload(
        parsed,
        Config("http://comp", "omni", "http://ollama", "http://tts", 30),
    )

    assert payload["messages"][-1]["content"][0]["type"] == "input_video"
    assert payload["messages"][-1]["content"][0]["sampling"] == {
        "fps": 2.0,
        "max_frames": 32,
    }
    assert payload["mm_processor_kwargs"]["use_audio_in_video"] is False
    assert payload["cache_prompt"] is False
    assert payload["max_tokens"] == 2048
    assert "reasoning_effort" not in payload


def test_configured_comprehension_reasoning_effort_keeps_native_video(monkeypatch) -> None:
    monkeypatch.setenv("OMNI_COMPREHENSION_REASONING_EFFORT", "none")
    parsed = parse_adapter_request(_base_request(
        messages=[{"role": "user", "content": "Describe.", "videos": [{
            "mime_type": "video/mp4", "data": _encoded(_mp4()),
        }]}],
        omni={"task": "describe", "include_audio_from_video": False},
    ))
    payload = build_comprehension_payload(parsed, Config.from_environment())
    assert payload["reasoning_effort"] == "none"
    assert payload["messages"][-1]["content"][0]["type"] == "input_video"


def test_configured_image_frames_cross_video_rejection_boundary(tmp_path, monkeypatch) -> None:
    from PIL import Image

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is required for the frame compatibility regression")
    clip = tmp_path / "colors.mp4"
    subprocess.run(
        [ffmpeg, "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
         "-video_size", "32x32", "-framerate", "4", "-i", "pipe:0", "-c:v", "mpeg4",
         "-threads", "1", str(clip)],
        input=(b"\xff\0\0" * (32 * 32 * 4)) + (b"\0\0\xff" * (32 * 32 * 4)),
        check=True, capture_output=True,
    )
    audio_probes = []
    monkeypatch.setattr("examples.omni_adapter.server._video_audio", lambda media: audio_probes.append(media))
    payload = _base_request(
        stream=True,
        messages=[{"role": "user", "content": "List the colors in order.", "videos": [{
            "data": _encoded(clip.read_bytes()), "mime_type": "video/mp4",
            "sampling": {"fps": 2, "max_frames": 4, "include_audio": False},
        }]}],
        omni={"task": "describe"},
    )
    requests = []

    def handler(request):
        requests.append(request.method + " " + request.url.path)
        if request.url.path == "/props":
            return httpx.Response(200, json={"modalities": {"vision": True, "video": False}})
        body = json.loads(request.content)
        parts = body["messages"][-1]["content"]
        if any(part["type"] == "input_video" for part in parts):
            return httpx.Response(500, json={"error": {"message": "video input is not supported"}})
        colors = []
        for part in parts:
            if part["type"] == "image_url":
                uri = part["image_url"]["url"]
                assert uri.startswith("data:image/jpeg;base64,")
                with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as image:
                    red, _, blue = image.convert("RGB").getpixel((16, 16))
                colors.append("red" if red > blue else "blue")
        assert colors == ["red", "red", "blue", "blue"]
        assert parts[-1] == {"type": "text", "text": "List the colors in order."}
        assert body["mm_processor_kwargs"]["use_audio_in_video"] is False
        return httpx.Response(200, json={"choices": [{"message": {"content": "Red, then blue."}}]})

    config = Config("http://comp/v1/chat/completions", "inkling", "http://ollama", "http://tts", 30)
    with httpx.Client(transport=httpx.MockTransport(handler)) as transport:
        native = create_adapter_app(config, transport).test_client()
        native_events = [json.loads(line) for line in native.post("/api/chat/stream", json=payload).data.splitlines()]
        assert native_events[-1]["type"] == "error"
        assert "video input is not supported" in native_events[-1]["error"]
        assert requests == ["POST /v1/chat/completions"]

        requests.clear()
        audio_probes.clear()
        framed = create_adapter_app(replace(config, video_transport="image_frames"), transport).test_client()
        framed_events = [json.loads(line) for line in framed.post("/api/chat/stream", json=payload).data.splitlines()]
        assert framed_events[-1]["type"] == "final"
        result = framed_events[-1]["response"]
        assert result["message"]["content"] == "Red, then blue."
        assert result["adapter"]["video_transport"] == "image_frames"
        assert requests == ["GET /props", "POST /v1/chat/completions"]
        assert audio_probes == []


def test_image_frame_transport_requires_backend_vision() -> None:
    calls = []

    def handler(request):
        calls.append(request.method + " " + request.url.path)
        return httpx.Response(200, json={"modalities": {"vision": False, "video": False}})

    payload = _base_request(
        messages=[{"role": "user", "videos": [{"data": _encoded(_mp4()), "mime_type": "video/mp4"}]}],
        omni={"task": "describe"},
    )
    config = Config("http://comp/v1/chat/completions", "inkling", "http://ollama", "http://tts", 30,
                    video_transport="image_frames")
    with httpx.Client(transport=httpx.MockTransport(handler)) as transport:
        response = create_adapter_app(config, transport).test_client().post("/api/chat", json=payload)
    assert response.status_code == 502
    assert "requires backend vision support" in response.json["error"]
    assert calls == ["GET /props"]


def test_video_failure_reports_reasoning_and_token_limit_without_retry() -> None:
    calls = []

    def handler(request):
        calls.append(request.method + " " + request.url.path)
        return httpx.Response(200, json={"choices": [{
            "message": {"content": None, "reasoning_content": "unpublished reasoning"},
            "finish_reason": "length",
        }]})

    payload = _base_request(
        messages=[{"role": "user", "videos": [{"data": _encoded(_mp4()), "mime_type": "video/mp4"}]}],
        omni={"task": "describe", "include_audio_from_video": False},
    )
    config = Config("http://comp/v1/chat/completions", "inkling", "http://ollama", "http://tts", 30)
    with httpx.Client(transport=httpx.MockTransport(handler)) as transport:
        response = create_adapter_app(config, transport).test_client().post("/api/chat", json=payload)
    assert response.status_code == 502
    assert response.json["error"] == (
        "comprehension returned no assistant text (reasoning present, completion token limit reached)"
    )
    assert calls == ["POST /v1/chat/completions"]


def test_chat_comprehension_payload_forbids_conversational_media_reply() -> None:
    parsed = parse_adapter_request(
        _base_request(
            messages=[
                {
                    "role": "user",
                    "content": "Reply to this recording.",
                    "audios": [{"data": _encoded(_wav(16000))}],
                }
            ]
        )
    )

    payload = build_comprehension_payload(
        parsed,
        Config("http://comp", "omni", "http://ollama", "http://tts", 30),
    )

    system = payload["messages"][0]
    assert system["role"] == "system"
    assert "not a conversational assistant" in system["content"]
    assert "<speech_transcript>" in system["content"]
    assert "<audio_observation>" in system["content"]
    assert "never your response" in system["content"]
    media_parts = payload["messages"][-1]["content"]
    assert [part["type"] for part in media_parts] == ["input_audio", "text"]
    assert "Reply to this recording." not in media_parts[-1]["text"]
    assert "Analyze the supplied audio" in media_parts[-1]["text"]
    assert "non-speech sounds" in media_parts[-1]["text"]
    assert "Do not answer the speech" in media_parts[-1]["text"]


def test_stream_exposes_only_tagged_input_transcript_to_clients() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "comprehension":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "<speech_transcript>Haha, same, just vibing.</speech_transcript>"
                                    "<audio_observation>Soft room tone and a fan.</audio_observation>"
                                    "<visual_observation>A person is visible.</visual_observation>"
                                )
                            }
                        }
                    ]
                },
            )
        if request.url.host == "language":
            body = json.loads(request.content)
            assert body["think"] is False
            assert len(body["messages"]) == 1
            assert body["messages"][0]["role"] == "user"
            assert '<adapter_observation source="current_attached_media"' in body["messages"][-1]["content"]
            assert 'modalities="audio"' in body["messages"][-1]["content"]
            assert 'current_visual_input="false"' in body["messages"][-1]["content"]
            assert "never recast audio or tool data as something seen" in body["messages"][-1]["content"]
            assert "/no_think" not in body["messages"][-1]["content"]
            return httpx.Response(
                200,
                content=(
                    b'{"message":{"role":"assistant","content":"What is the vibe?"},'
                    b'"done":true}\n'
                ),
            )
        return httpx.Response(404)

    parsed = parse_adapter_request(
        _base_request(
            messages=[
                {
                    "role": "user",
                    "content": "Reply naturally.",
                    "audios": [{"data": _encoded(_wav(16000))}],
                }
            ],
            think=False,
        )
    )
    events = [
        json.loads(chunk)
        for chunk in execute_stream(
            parsed,
            Config(
                "http://comprehension/v1/chat/completions",
                "qwen3-omni",
                "http://language",
                "http://tts/synthesize",
                30,
            ),
            httpx.Client(transport=httpx.MockTransport(handler)),
        )
    ]

    observation = next(event for event in events if event["type"] == "observation")
    assert observation["transcript"] == "Haha, same, just vibing."
    assert observation["audio_observation"] == "Soft room tone and a fan."
    assert "A person is visible" in observation["content"]
    final = events[-1]["response"]
    assert final["adapter"]["input_transcript"] == "Haha, same, just vibing."
    assert final["adapter"]["audio_observation"] == "Soft room tone and a fan."
    assert final["adapter"]["evidence_provenance"] == {
        "current_media_modalities": ["audio"],
        "current_visual_input": False,
        "tool_data_is_visual_input": False,
        "prior_dialogue_is_current_observation": False,
    }
    assert final["message"]["content"] == "What is the vibe?"


def test_environmental_audio_does_not_become_user_transcript() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "comprehension":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "<speech_transcript></speech_transcript>"
                                    "<audio_observation>Rain, a car horn, and distant "
                                    "traffic.</audio_observation>"
                                )
                            }
                        }
                    ]
                },
            )
        if request.url.host == "language":
            return httpx.Response(
                200,
                content=(
                    b'{"message":{"role":"assistant","content":"It sounds like a rainy street."},'
                    b'"done":true}\n'
                ),
            )
        return httpx.Response(404)

    parsed = parse_adapter_request(
        _base_request(
            messages=[
                {
                    "role": "user",
                    "content": "What is happening around me?",
                    "audios": [{"data": _encoded(_wav(16000))}],
                }
            ],
            think=False,
        )
    )
    events = [
        json.loads(chunk)
        for chunk in execute_stream(
            parsed,
            Config(
                "http://comprehension/v1/chat/completions",
                "qwen3-omni",
                "http://language",
                "http://tts/synthesize",
                30,
            ),
            httpx.Client(transport=httpx.MockTransport(handler)),
        )
    ]

    observation = next(event for event in events if event["type"] == "observation")
    assert "transcript" not in observation
    assert observation["audio_observation"] == "Rain, a car horn, and distant traffic."
    final = events[-1]["response"]
    assert "input_transcript" not in final["adapter"]
    assert final["adapter"]["audio_observation"] == (
        "Rain, a car horn, and distant traffic."
    )


def test_require_speech_stops_after_sound_only_comprehension() -> None:
    requested_hosts = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_hosts.append(request.url.host)
        assert request.url.host == "comprehension"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                "<speech_transcript></speech_transcript>"
                                "<audio_observation>A fan and room tone.</audio_observation>"
                            )
                        }
                    }
                ]
            },
        )

    parsed = parse_adapter_request(
        _base_request(
            messages=[
                {
                    "role": "user",
                    "content": "Live call audio.",
                    "audios": [{"data": _encoded(_wav(16000))}],
                }
            ],
            omni={
                "schema": ADAPTER_SCHEMA,
                "task": "chat",
                "require_speech": True,
            },
            response_modalities=["text", "audio"],
            speech_mode="always",
            think=False,
        )
    )
    events = [
        json.loads(chunk)
        for chunk in execute_stream(
            parsed,
            Config(
                "http://comprehension/v1/chat/completions",
                "qwen3-omni",
                "http://language",
                "http://tts/synthesize",
                30,
            ),
            httpx.Client(transport=httpx.MockTransport(handler)),
        )
    ]

    assert requested_hosts == ["comprehension"]
    assert [event["type"] for event in events] == ["stage", "observation", "final"]
    assert events[1]["audio_observation"] == "A fan and room tone."
    final = events[-1]["response"]
    assert final["adapter"]["route"] == ["comprehension"]
    assert final["adapter"]["tts_skipped_reason"] == "required_speech_not_found"
    assert final["message"]["content"] == ""
    assert "audio" not in final["message"]


def test_video_context_overflow_retries_with_lower_frame_cap() -> None:
    seen_caps = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        cap = body["messages"][-1]["content"][0]["sampling"]["max_frames"]
        seen_caps.append(cap)
        if len(seen_caps) == 1:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "type": "exceed_context_size_error",
                        "message": "request exceeds the available context size",
                    }
                },
            )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "video understood"}}]}
        )

    parsed = parse_adapter_request(
        _base_request(
            messages=[
                {
                    "role": "user",
                    "content": "Describe.",
                    "videos": [
                        {
                            "mime_type": "video/mp4",
                            "data": _encoded(_mp4()),
                            "sampling": {"fps": 1, "max_frames": 24},
                        }
                    ],
                }
            ],
            omni={"task": "describe", "include_audio_from_video": False},
        )
    )
    result = execute(
        parsed,
        Config("http://comp", "omni", "http://ollama", "http://tts", 30),
        httpx.Client(transport=httpx.MockTransport(handler)),
    )

    assert seen_caps == [24, 16]
    assert result["message"]["content"] == "video understood"


def test_reference_server_streams_thinking_and_text_then_final_response() -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            content=(
                b'{"message":{"role":"assistant","thinking":"brief "},"done":false}\n'
                b'{"message":{"role":"assistant","content":"Hello "},"done":false}\n'
                b'{"message":{"role":"assistant","content":"back."},"done":true}\n'
            ),
            headers={"content-type": "application/x-ndjson"},
        )

    parsed = parse_adapter_request(_base_request())
    config = Config(
        "http://comprehension/v1/chat/completions",
        "qwen3-omni",
        "http://language",
        "http://tts/synthesize",
        30,
    )

    events = [
        json.loads(chunk)
        for chunk in execute_stream(
            parsed,
            config,
            httpx.Client(transport=httpx.MockTransport(handler)),
        )
    ]

    assert seen[0]["stream"] is True
    assert seen[0]["think"] is True
    assert [event["type"] for event in events] == [
        "stage",
        "delta",
        "delta",
        "delta",
        "final",
    ]
    final = events[-1]["response"]
    assert final["message"]["content"] == "Hello back."
    assert final["message"]["thinking"] == "brief"
    assert final["adapter"]["text_streamed"] is True
    assert final["adapter"]["audio_streamed"] is False


def test_reference_server_stream_parser_handles_split_think_tags() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=(
                b'{"message":{"role":"assistant","content":"<thi"}}\n'
                b'{"message":{"role":"assistant","content":"nk>step one</th"}}\n'
                b'{"message":{"role":"assistant","content":"ink>Answer."},'
                b'"done":true}\n'
            ),
        )

    parsed = parse_adapter_request(_base_request(think=True))
    events = [
        json.loads(chunk)
        for chunk in execute_stream(
            parsed,
            Config("http://comp", "omni", "http://language", "http://tts", 30),
            httpx.Client(transport=httpx.MockTransport(handler)),
        )
    ]

    deltas = [event["message"] for event in events if event["type"] == "delta"]
    assert "".join(str(delta.get("thinking") or "") for delta in deltas) == "step one"
    assert "".join(str(delta.get("content") or "") for delta in deltas) == "Answer."
    final = events[-1]["response"]["message"]
    assert final["thinking"] == "step one"
    assert final["content"] == "Answer."


def test_disabled_stream_suppresses_orphaned_closing_think_tag() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["think"] is False
        assert payload["messages"] == [
            {"role": "user", "content": "What happened?"}
        ]
        return httpx.Response(
            200,
            content=(
                b'{"message":{"role":"assistant","content":"hidden chain"}}\n'
                b'{"message":{"role":"assistant","content":"</thi"}}\n'
                b'{"message":{"role":"assistant","content":"nk>Visible answer."},'
                b'"done":true}\n'
            ),
        )

    parsed = parse_adapter_request(_base_request(think=False))
    events = [
        json.loads(chunk)
        for chunk in execute_stream(
            parsed,
            Config("http://comp", "omni", "http://language", "http://tts", 30),
            httpx.Client(transport=httpx.MockTransport(handler)),
        )
    ]

    deltas = [event["message"] for event in events if event["type"] == "delta"]
    assert "".join(str(delta.get("content") or "") for delta in deltas) == (
        "Visible answer."
    )
    final = events[-1]["response"]["message"]
    assert final["content"] == "Visible answer."
    assert "thinking" not in final


def test_reference_server_streams_pcm_and_keeps_final_wav_envelope() -> None:
    pcm = b"\x01\x00\x02\x00\x03\x00"
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        if request.url.host == "language":
            return httpx.Response(
                200,
                content=(
                    b'{"message":{"role":"assistant","content":"Speak."},'
                    b'"done":true}\n'
                ),
            )
        if request.url.host == "tts":
            return httpx.Response(
                200,
                content=pcm,
                headers={"x-audio-codec": "pcm_s16le"},
            )
        return httpx.Response(404)

    parsed = parse_adapter_request(
        _base_request(
            response_modalities=["text", "audio"],
            speech_mode="always",
        )
    )
    config = Config(
        "http://comprehension/v1/chat/completions",
        "qwen3-omni",
        "http://language",
        "http://tts/synthesize",
        30,
    )

    events = [
        json.loads(chunk)
        for chunk in execute_stream(
            parsed,
            config,
            httpx.Client(transport=httpx.MockTransport(handler)),
        )
    ]

    assert [path for path, _body in seen] == ["/api/chat", "/synthesize/stream"]
    assert seen[1][1]["stream_frames"] == 2
    assert [event["type"] for event in events] == [
        "stage",
        "delta",
        "stage",
        "audio_start",
        "audio_delta",
        "audio_end",
        "final",
    ]
    streamed = base64.b64decode(events[4]["audio"]["data"])
    assert streamed == pcm
    final = events[-1]["response"]
    decoded = decode_wav_payload(final["message"]["audio"])
    assert decoded.sample_rate_hz == 24000
    assert decoded.frames == 3
    assert final["adapter"]["audio_streamed"] is True
    assert final["adapter"]["route"] == ["language", "tts"]


def test_long_tts_stream_uses_multiple_blocks_and_one_complete_wav(
    monkeypatch,
) -> None:
    monkeypatch.setenv("OMNI_TTS_BLOCK_CHARS", "80")
    text = (
        "First sentence explains the long response in a calm and measured way. "
        "Second sentence contains enough additional detail to require another block. "
        "Third sentence proves that the final audio continues through the ending."
    )
    tts_texts = []
    pcm = b"\x01\x00\x02\x00"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.host == "language":
            return httpx.Response(
                200,
                content=(
                    json.dumps(
                        {
                            "message": {"role": "assistant", "content": text},
                            "done": True,
                        }
                    )
                    + "\n"
                ).encode(),
            )
        if request.url.host == "tts":
            tts_texts.append(body["text"])
            return httpx.Response(
                200,
                content=pcm,
                headers={"x-audio-codec": "pcm_s16le"},
            )
        return httpx.Response(404)

    parsed = parse_adapter_request(
        _base_request(
            response_modalities=["text", "audio"],
            speech_mode="always",
            think=False,
        )
    )
    events = [
        json.loads(chunk)
        for chunk in execute_stream(
            parsed,
            Config("http://comp", "omni", "http://language", "http://tts", 30),
            httpx.Client(transport=httpx.MockTransport(handler)),
        )
    ]

    assert len(tts_texts) == len(_tts_text_blocks(text, {})) == 3
    assert " ".join(tts_texts) == text
    assert sum(event["type"] == "audio_start" for event in events) == 1
    assert sum(event["type"] == "audio_delta" for event in events) == 3
    final = events[-1]["response"]
    decoded = decode_wav_payload(final["message"]["audio"])
    assert decoded.frames == 6
    assert final["adapter"]["tts_blocks"] == 3
