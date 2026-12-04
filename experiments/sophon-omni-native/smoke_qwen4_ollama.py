"""Verify the exact converted Qwen4 model through a private stock Ollama server."""

from __future__ import annotations

import argparse
import base64
import json
import re
import struct
import zlib
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from stage_qwen4_ollama import OLLAMA_VERSION, VARIANT_REVISION, sha256

REQUIRED = {"completion", "tools", "thinking", "vision"}
TEXT_FILES = {"Q4_K_M": "qwen4-obliterated-Q4_K_M.gguf", "BF16": "qwen4-obliterated-BF16.gguf"}
TOOLS = [{
    "type": "function", "function": {
        "name": "get_weather", "description": "Return the current weather for the requested city.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["city"], "properties": {
            "city": {"type": "string", "enum": ["Seattle"]},
        }},
    },
}]
CONTROL = re.compile(r"<\||</?(?:think|tool_call|function|parameter)\b", re.IGNORECASE)


def color_png(color: tuple[int, ...]) -> str:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    size = 160
    headers = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    pixels = (b"\0" + bytes(color) * size) * size
    image = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", headers) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")
    return base64.b64encode(image).decode("ascii")


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class LocalOllama:
    def __init__(self, url: str, model: str, out: Path):
        parts = urlsplit(url)
        if (
            parts.scheme != "http" or parts.hostname != "127.0.0.1" or parts.path not in ("", "/")
            or parts.username is not None or parts.query or parts.fragment or parts.port is None
        ):
            raise ValueError("expected the private Ollama HTTP listener on explicit IPv4 loopback")
        self.url = url.rstrip("/")
        self.model = model
        self.out = out
        self.opener = build_opener(ProxyHandler({}))

    def send(self, route: str, value=None):
        payload = None if value is None else json.dumps(value).encode()
        request = Request(self.url + route, data=payload, headers={"Content-Type": "application/json"})
        with self.opener.open(request, timeout=180) as response:
            if payload is not None and value.get("stream"):
                return [json.loads(line) for line in response if line.strip()]
            return json.load(response)

    def chat(self, receipt: str, messages: list[dict], *, think=False, stream=False, tools=None):
        value = {
            "model": self.model, "messages": messages, "think": think, "stream": stream,
            "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 256},
        }
        if tools is not None:
            value["tools"] = tools
        events = self.send("/api/chat", value)
        save(self.out / f"{receipt}.json", events)
        events = events if stream else [events]
        if not events or not events[-1].get("done") or any(event.get("error") for event in events):
            raise ValueError(f"{receipt}: generation did not complete")
        parts = [event.get("message", {}) for event in events]
        text = "".join(part.get("content", "") for part in parts)
        if CONTROL.search(text):
            raise ValueError(f"{receipt}: raw control syntax in assistant content")
        return {
            "content": text, "thinking": "".join(part.get("thinking", "") for part in parts),
            "tool_calls": [call for part in parts for call in part.get("tool_calls", [])],
        }


def qualify(api: LocalOllama, *, text_format: str = "Q4_K_M") -> dict:
    version = api.send("/api/version")
    save(api.out / "version.json", version)
    if version.get("version") != OLLAMA_VERSION:
        raise ValueError("Ollama server differs from the pinned native release")
    model = api.send("/api/show", {"model": api.model})
    save(api.out / "show.json", model)
    if not REQUIRED.issubset(model["capabilities"]) or model["model_info"]["general.architecture"] != "qwen4exp":
        raise ValueError("converted checkpoint lacks the required native model capabilities")
    if model.get("renderer") != "qwen4" or model.get("parser") != "qwen4":
        raise ValueError("converted checkpoint did not activate the pinned Qwen4 codec")
    if model.get("requires") != OLLAMA_VERSION or model.get("details", {}).get("quantization_level") != text_format:
        raise ValueError("unexpected runtime requirement or quantization in the imported Ollama model")
    if not model.get("projector_info"):
        raise ValueError("no vision projector installed for this exact checkpoint")
    license_text = "\n".join(model.get("licenses", []))
    if "Apache License" not in license_text or VARIANT_REVISION not in license_text:
        raise ValueError("native model is missing its Apache license and exact variant attribution")

    arithmetic = [{"role": "user", "content": "Calculate 37 times 84 plus 126. Give only the resulting integer."}]
    plain = api.chat("completion", arithmetic)
    thought = api.chat("thinking", arithmetic, think="low")
    completion_ok = plain["content"].strip() == "3234" and not plain["thinking"].strip()
    thinking_ok = thought["content"].strip() == "3234" and bool(thought["thinking"].strip())

    weather = [{"role": "user", "content": "Call get_weather for Seattle to retrieve the current weather."}]
    wire_receipts = {}
    for stream in (False, True):
        mode = "streaming" if stream else "nonstreaming"
        assistant = api.chat(f"tools-{mode}", weather, stream=stream, tools=TOOLS)
        calls = assistant["tool_calls"]
        if len(calls) == 1:
            function = calls[0]["function"]
            if function["name"] == "get_weather" and function["arguments"] == {"city": "Seattle"}:
                wire_receipts[mode] = calls[0]

    tool_result_ok = False
    call = wire_receipts.get("nonstreaming") or wire_receipts.get("streaming")
    if call is not None:
        result = {"role": "tool", "tool_name": "get_weather", "content": '{"temperature_celsius":17}'}
        if call.get("id"):
            result["tool_call_id"] = call["id"]
        continued = api.chat("tool-result", [
            *weather, {"role": "assistant", "content": "", "tool_calls": [call]}, result,
        ], tools=TOOLS)
        tool_result_ok = not continued["tool_calls"] and bool(
            re.search(r"\b(?:17|seventeen)\b", continued["content"], re.IGNORECASE)
        )

    vision_passed = []
    for name, color in (("red", (233, 7, 7)), ("blue", (7, 7, 233))):
        image = api.chat(f"vision-{name}", [{
            "role": "user", "content": "What is the dominant color in this image? Answer Red or Blue only.",
            "images": [color_png(color)],
        }])
        if image["content"].strip().strip(".").casefold() == name:
            vision_passed.append(name)
    gates = {
        "completion": completion_ok, "thinking": thinking_ok,
        "tools": set(wire_receipts) == {"streaming", "nonstreaming"} and tool_result_ok,
        "vision": vision_passed == ["red", "blue"],
    }
    return {"model": api.model, "stock_ollama_version": OLLAMA_VERSION,
            "verified_capabilities": sorted(name for name, passed in gates.items() if passed),
            "strict_gates": gates, "qualified": all(gates.values()),
            "structured_tools": sorted(wire_receipts), "vision_fixtures": vision_passed, "tool_result": tool_result_ok}



def verify_installed_layers(build: Path, store: Path, model: str, *, text_format: str = "Q4_K_M") -> dict:
    namespace = {
        "Q4_K_M": ("robit/", "robit", "qwen4-35b-a3b-obliterated"),
        "BF16": ("", "library", "qwen4-obliteratus-bf16-local"),
    }
    prefix, owner, name = namespace[text_format]
    match = re.fullmatch(rf"{re.escape(prefix + name)}(?::([A-Za-z0-9_.-]+))?", model)
    if match is None:
        raise ValueError(f"unexpected model tag for the independent {text_format} Qwen4 port")
    tag = match.group(1) or "latest"
    entry = store / "manifests-v2" / "ollama.com" / owner / name / tag
    manifest = entry.resolve(strict=True)
    manifest_sha = sha256(manifest)
    if manifest.parent != (store / "blobs").resolve() or manifest.name != f"sha256-{manifest_sha}":
        raise ValueError("stock Ollama manifest is not a digest-addressed blob in the private store")
    declared = {}
    for line in (build / "artifacts.sha256").read_text(encoding="utf-8").splitlines():
        hexdigest, filename = line.split("  ", 1)
        if not re.fullmatch(r"[a-f0-9]{64}", hexdigest):
            raise ValueError("invalid digest in local build receipts")
        declared[Path(filename).name] = f"sha256:{hexdigest}"
    projectors = declared.keys() & {"mmproj-f16.gguf", "mmproj-f32.gguf"}
    if len(projectors) != 1:
        raise ValueError("expected one sealed Qwen4 vision projector in the build receipts")
    (projector,) = projectors
    expected = {
        "application/vnd.ollama.image.model": declared[TEXT_FILES[text_format]],
        "application/vnd.ollama.image.projector": declared[projector],
    }
    layers = json.loads(manifest.read_text(encoding="utf-8"))["layers"]
    payloads = [layer for layer in layers if layer["mediaType"] in expected]
    if len(payloads) != len(expected) or {layer["mediaType"]: layer["digest"] for layer in payloads} != expected:
        raise ValueError("installed language/model projector layers differ from the pinned conversion artifacts")
    return {"manifest_sha256": manifest_sha, "layer_digests": expected}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--text-format", choices=TEXT_FILES, default="Q4_K_M")
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--model-store", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    installed = verify_installed_layers(args.build, args.model_store, args.model, text_format=args.text_format)
    result = {**qualify(LocalOllama(args.url, args.model, args.out), text_format=args.text_format), **installed,
              "text_format": args.text_format}
    save(args.out / "summary.json", result)
    print(json.dumps(result, sort_keys=True))
    if not result["qualified"]:
        raise SystemExit("one or more strict native qualification gates failed; see summary.json")


if __name__ == "__main__":
    main()
