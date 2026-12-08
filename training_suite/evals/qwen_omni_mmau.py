"""Private loopback bridge from the MMAU replay to the stock Qwen3-Omni Thinker."""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import importlib.metadata
import json
import logging
import os
import sys
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Callable

MODEL = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
MODEL_REVISION = "26291f793822fb6be9555850f06dfe95f2d7e695"
SYSTEM_PROMPT = "Listen to the supplied audio and select one available answer. Reply with only its letter."
GENERATION = {
    "cache_prompt": False,
    "max_tokens": 512,
    "reasoning_effort": "none",
    "seed": 42,
    "stream": False,
    "temperature": 0,
}
GPU_UUID = "GPU-3538758b-6ba7-fa1b-a80c-e315a606c3f0"
GPU_UUIDS = (GPU_UUID, "GPU-170a99ee-850f-2182-1050-4e8d3c87b6b0", "GPU-fc9d264d-8a20-bf8c-eb72-72a6dcbdaf2a")
MAX_BODY_BYTES = 28 * 1024 * 1024
MAX_HEADER_BYTES = 16 * 1024 * 1024
PACKAGES = {
    "transformers": "4.57.6",
    "torch": "2.15.0",
    "qwen-omni-utils": "0.0.9",
    "librosa": "1.0.1",
    "soundfile": "0.14.0",
    "accelerate": "1.16.0",
    "safetensors": "0.8.0",
    "numpy": "2.5.5",
    "audioread": "3.1.0",
    "av": "19.0.2",
    "torchvision": "0.29.2",
    "soxr": "1.2.0",
    "numba": "0.68.1",
}
PYTHON_VERSION = (3, 12, 13)
SOURCE_FILES = {
    "transformers": (
        "transformers/models/qwen3_omni_moe/configuration_qwen3_omni_moe.py",
        "transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py",
        "transformers/models/qwen3_omni_moe/processing_qwen3_omni_moe.py",
    ),
    "qwen-omni-utils": ("qwen_omni_utils/v2_5/audio_process.py", "qwen_omni_utils/v2_5/__init__.py"),
    "audioread": ("audioread/__init__.py",),
}


def _digest(file: Path) -> str:
    with file.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _json(file: Path) -> dict:
    return json.loads(file.read_text(encoding="utf-8"))


def _snapshot(path: Path) -> Path:
    snapshot = path.resolve(strict=True)
    if snapshot.name != MODEL_REVISION or not snapshot.is_dir():
        raise ValueError(f"expected the cached snapshot at revision {MODEL_REVISION}")
    return snapshot


def check_toolchain() -> dict:
    versions = {name: importlib.metadata.version(name) for name in PACKAGES}
    if versions != PACKAGES or sys.version_info[:3] != PYTHON_VERSION:
        raise RuntimeError("native Qwen replay requires the pinned Transformers environment")
    sources = {}
    for package, files in SOURCE_FILES.items():
        distribution = importlib.metadata.distribution(package)
        for file in files:
            sources[file] = _digest(Path(distribution.locate_file(file)))
    return {
        "python": ".".join(map(str, PYTHON_VERSION)),
        "packages": versions,
        "source_sha256": sources,
        "bridge_sha256": _digest(Path(__file__)),
    }


def check_layout(snapshot: Path, source_manifest: Path, acquisition: Path) -> dict:
    """Check the local blobs' recorded identity and read tensor headers without loading weights."""
    pin = _json(source_manifest)["hub"][MODEL]
    receipt = _json(acquisition)
    if pin["revision"] != MODEL_REVISION or receipt["revision"] != MODEL_REVISION:
        raise ValueError("acquisition and source manifest must reference the pinned revision")
    inventory = pin["sha256_inventory"]
    acquired = set(receipt["files"])
    if not set(inventory) <= acquired or acquired != {file.name for file in snapshot.iterdir()}:
        raise ValueError("cache contents differ from the acquisition inventory")
    additional_digests = {}
    for name in sorted(acquired - inventory.keys()):
        file = snapshot / name
        # The small hub blobs outside the source's SHA-256 inventory use Git blob IDs.
        blob = file.read_bytes()
        git_label = f"blob {len(blob)}\0".encode()
        blob_id = hashlib.sha1(git_label + blob, usedforsecurity=False).hexdigest()
        if not file.is_symlink() or blob_id != file.resolve().name:
            raise ValueError(f"Git blob identity differs for {name}")
        additional_digests[name] = hashlib.sha256(blob).hexdigest()
    index = _json(snapshot / "model.safetensors.index.json")["weight_map"]
    components: Counter[str] = Counter()
    tensors = {}
    for name, record in inventory.items():
        file = snapshot / name
        if file.stat().st_size != record["size"]:
            raise ValueError(f"artifact byte count differs from the pin for {name}")
        if file.suffix != ".safetensors":
            if _digest(file) != record["sha256"]:
                raise ValueError(f"artifact SHA-256 differs from the pin for {name}")
            continue
        if not file.is_symlink() or file.resolve().name != record["sha256"]:
            raise ValueError(f"content-addressed shard differs from its pin for {name}")
        with file.open("rb") as stream:
            header_size = int.from_bytes(stream.read(8), "little")
            if not 0 < header_size <= MAX_HEADER_BYTES:
                raise ValueError(f"invalid safetensors header size for {name}")
            tensor_header = json.loads(stream.read(header_size))
        for key, value in tensor_header.items():
            if key == "__metadata__":
                continue
            start, end = value["data_offsets"]
            if key in tensors or not 0 <= start < end <= record["size"] - 8 - header_size:
                raise ValueError(f"invalid tensor location in {name}")
            tensors[key] = name
            components[key.split(".", 1)[0]] += end - start
    if tensors != index or not components["thinker"]:
        raise ValueError("on-disk tensor headers differ from the pinned index")
    return {
        "snapshot": str(snapshot),
        "revision": MODEL_REVISION,
        "tensor_count": len(tensors),
        "component_bytes": dict(components),
        "acquisition_sha256": _digest(acquisition),
        "additional_sha256": additional_digests,
        "inventory_sha256": hashlib.sha256(json.dumps(pin, sort_keys=True).encode()).hexdigest(),
        "shard_verification": "pinned content-addressed blob identity, byte count and safetensors headers",
    }


def parse_request(request: dict) -> tuple[list[dict], dict]:
    """Translate the evaluator's exact prompt and original audio bytes into Qwen dialogue."""
    if not isinstance(request, dict) or request.get("model") != MODEL:
        raise ValueError("expected the pinned Qwen model")
    for key, value in GENERATION.items():
        if type(request.get(key)) is not type(value) or request[key] != value:
            raise ValueError(f"expected frozen MMAU generation setting {key}")
    try:
        system, user = request["messages"]
        audio, text = user["content"]
        if system != {"role": "system", "content": SYSTEM_PROMPT} or user["role"] != "user":
            raise ValueError("expected canonical system and user messages")
        if audio["type"] != "input_audio" or text["type"] != "text":
            raise ValueError("expected raw audio followed by question and choices")
        prompt = text["text"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("expected the MMAU question and choices")
        payload = audio["input_audio"]
        audio_format = payload["format"]
        mime = {"wav": "wav", "mp3": "mpeg"}[audio_format]
        encoded = payload["data"]
        raw = base64.b64decode(encoded, validate=True)
    except (KeyError, TypeError, binascii.Error) as exc:
        raise ValueError("invalid MMAU messages or embedded WAV/MP3") from exc
    if not raw:
        raise ValueError("expected audio bytes")
    conversation = [
        system,
        {"role": "user", "content": [
            {"type": "audio", "audio": f"data:audio/{mime};base64,{encoded}"},
            {"type": "text", "text": prompt},
        ]},
    ]
    return conversation, {"format": audio_format, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


class NativeProcessor:
    def __init__(self, snapshot: Path):
        from qwen_omni_utils import process_mm_info
        from transformers import Qwen3OmniMoeProcessor

        self.processor = Qwen3OmniMoeProcessor.from_pretrained(snapshot, local_files_only=True)
        self.process_media = process_mm_info

    def prepare(self, conversation: list[dict]):
        message = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audios, images, videos = self.process_media(conversation, use_audio_in_video=False)
        inputs = self.processor(
            text=message,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )
        if len(audios) != 1 or inputs["input_features"].numel() == 0:
            raise ValueError("the native processor produced no input audio features")
        return inputs, len(audios[0])

    def decode(self, token_ids) -> str:
        return self.processor.batch_decode(
            token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )[0]


def generate_answer(model, processor: NativeProcessor, inputs) -> str:
    inputs = inputs.to(model.device).to(model.dtype)
    generated, audio = model.generate(
        **inputs,
        return_audio=False,
        thinker_max_new_tokens=GENERATION["max_tokens"],
        thinker_do_sample=False,
        thinker_return_dict_in_generate=True,
        use_audio_in_video=False,
    )
    if audio is not None:
        raise RuntimeError("unexpected output from the disabled speech generator")
    return processor.decode(generated.sequences[:, inputs["input_ids"].shape[1]:])


class NativeWorker:
    def __init__(self, snapshot: Path, allocator_mib: int, gpu_uuid: str = GPU_UUID):
        import torch
        from transformers import Qwen3OmniMoeForConditionalGeneration

        if gpu_uuid not in GPU_UUIDS or os.environ.get("CUDA_VISIBLE_DEVICES") != gpu_uuid or torch.cuda.device_count() != 1:
            raise RuntimeError(f"expected a scoped CUDA lease for {gpu_uuid}")
        self.torch = torch
        self.gpu_uuid = gpu_uuid
        cap_bytes = allocator_mib * 1024**2
        total = torch.cuda.get_device_properties(0).total_memory
        if not 0 < cap_bytes < total:
            raise ValueError("allocator cap must be positive and smaller than the scoped device")
        torch.cuda.set_per_process_memory_fraction(cap_bytes / total, 0)
        torch.manual_seed(GENERATION["seed"])
        self.processor = NativeProcessor(snapshot)
        self.model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            snapshot,
            local_files_only=True,
            enable_audio_output=False,
            device_map={"": "cuda:0"},
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).eval()
        if self.model.has_talker or hasattr(self.model, "talker") or hasattr(self.model, "code2wav"):
            raise RuntimeError("the pinned worker unexpectedly loaded synthesis components")
        torch.cuda.synchronize()
        self.allocator_mib = allocator_mib

    def __call__(self, conversation: list[dict]) -> str:
        with self.torch.inference_mode():
            inputs, _ = self.processor.prepare(conversation)
            return generate_answer(self.model, self.processor, inputs)

    def health(self) -> dict:
        return {
            "gpu_uuid": self.gpu_uuid,
            "allocator_mib": self.allocator_mib,
            "peak_allocated_bytes": self.torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": self.torch.cuda.max_memory_reserved(),
        }


def make_server(
    port: int,
    decode: Callable[[list[dict]], str],
    health: Callable[[], dict],
    ready_token: str,
) -> HTTPServer:
    """Expose only the fixed synchronous MMAU request and a readiness receipt on loopback."""

    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            self.request.settimeout(30)
            super().setup()

        def log_message(self, fmt: str, *args: object) -> None:
            pass

        def send_json(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path != "/health":
                self.send_json(404, {"error": "unknown route"})
                return
            self.send_json(200, {"ready": ready_token, "revision": MODEL_REVISION, **health()})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_json(404, {"error": "unknown route"})
                return
            if self.headers.get("Origin") or self.headers.get_content_type() != "application/json":
                self.send_json(403, {"error": "expected a local replay client sending JSON"})
                return
            try:
                size = int(self.headers.get("Content-Length", ""))
                if not 0 < size <= MAX_BODY_BYTES:
                    raise ValueError("invalid request length")
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError("incomplete request")
                conversation, _ = parse_request(json.loads(body))
            except (ValueError, TimeoutError) as exc:
                self.send_json(400, {"error": str(exc)})
                return
            try:
                answer = decode(conversation)
            except Exception:
                logging.exception("native Qwen decode failed")
                self.send_json(500, {"error": "native Qwen decode failed"})
                return
            self.send_json(200, {"choices": [{"message": {"content": answer}}]})

    return HTTPServer(("127.0.0.1", port), Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("preflight")
    preflight.add_argument("--source-manifest", required=True, type=Path)
    preflight.add_argument("--acquisition", required=True, type=Path)
    preflight.add_argument("requests", nargs="+", type=Path)
    serve = commands.add_parser("serve")
    serve.add_argument("--port", required=True, type=int)
    serve.add_argument("--ready-token", required=True)
    serve.add_argument("--allocator-mib", required=True, type=int)
    serve.add_argument("--gpu-uuid", choices=GPU_UUIDS, default=GPU_UUID)
    args = parser.parse_args(argv)
    snapshot = _snapshot(args.snapshot)
    toolchain = check_toolchain()
    if args.command == "serve":
        worker = NativeWorker(snapshot, args.allocator_mib, args.gpu_uuid)
        with make_server(args.port, worker, worker.health, args.ready_token) as server:
            server.serve_forever()
        return 0

    layout = check_layout(snapshot, args.source_manifest, args.acquisition)
    processor = NativeProcessor(snapshot)
    recordings = {}
    for file in args.requests:
        conversation, audio = parse_request(_json(file))
        inputs, pcm_samples = processor.prepare(conversation)
        recordings[file.name] = {
            **audio,
            "pcm_samples_at_16khz": pcm_samples,
            "features": list(inputs["input_features"].shape),
            "feature_frames": int(inputs["feature_attention_mask"].sum()),
            "prompt_tokens": int(inputs["input_ids"].shape[1]),
            "device": str(inputs["input_features"].device),
        }
    if {recording["format"] for recording in recordings.values()} != {"mp3", "wav"}:
        raise ValueError("expected at least one pinned WAV sample and one pinned MP3 sample")
    print(json.dumps({"toolchain": toolchain, "model": layout, "processor": recordings}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
