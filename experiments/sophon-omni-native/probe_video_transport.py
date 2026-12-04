"""Check ordered video evidence on a resident Inkling comprehension worker."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import subprocess
from pathlib import Path

import httpx

from examples.omni_adapter.server import Config, create_app


class FixedComprehensionClient(httpx.Client):
    def __init__(self):
        super().__init__(trust_env=False, timeout=60)
        self.backends = []

    def post(self, url, *, json=None, **kwargs):
        if str(url).endswith("/v1/chat/completions"):
            params = {**json, "temperature": 0, "seed": 42, "repeat_penalty": 1.0}
            response = super().post(url, json=params, **kwargs)
            body = response.json()
            choice = (body.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            self.backends.append({
                "http": response.status_code, "finish_reason": choice.get("finish_reason"),
                "reasoning_present": bool(message.get("reasoning_content")),
                "content": message.get("content"), "completion_tokens": body.get("usage", {}).get("completion_tokens"),
            })
            return response
        return super().post(url, json=json, **kwargs)


def run_case(args, *, case: str, fixture: Path, expected: list[str], transport: str, reasoning: str | None, speak: bool):
    config = Config(
        args.comprehension_url, args.model, "http://127.0.0.1:1", args.tts_url, 60,
        comprehension_context_tokens=8192, comprehension_max_output_tokens=args.max_output_tokens,
        video_transport=transport, comprehension_reasoning_effort=reasoning,
    )
    clip = fixture.read_bytes()
    payload = {
        "model": args.model,
        "stream": False,
        "omni": {"schema": "robit.ollama.omni-adapter.v1", "task": "describe"},
        "speech_mode": "always" if speak else "never",
        "response_modalities": ["text", "audio"] if speak else ["text"],
        "messages": [{"role": "user", "content": "State the two colors in the order they appear. Use one short sentence.",
                      "videos": [{"data": base64.b64encode(clip).decode(), "mime_type": "video/mp4",
                                  "sampling": {"fps": 2, "max_frames": 4, "include_audio": False}}]}],
    }
    with FixedComprehensionClient() as worker:
        response = create_app(config, worker).test_client().post("/api/chat", json=payload)
    body = response.get_json()
    message = body.get("message") or {}
    transcript = message.get("content") or ""
    colors = re.findall(r"\b(?:red|blue)\b", transcript.casefold())
    wave = message.get("audio")
    if wave:
        (args.out / f"{case}.wav").write_bytes(base64.b64decode(wave["data"], validate=True))
    return {
        "case": case, "input_sha256": hashlib.sha256(clip).hexdigest(), "transport": transport,
        "requested_reasoning": reasoning, "speech_requested": speak, "audio_generated": bool(wave),
        "http": response.status_code, "output": transcript, "error": body.get("error"),
        "expected_color_order": expected, "observed_color_order": colors,
        "passed": response.status_code == 200 and colors == expected and (not speak or bool(wave)),
        "backend_requests": worker.backends,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comprehension-url", required=True)
    parser.add_argument("--tts-url", default="http://127.0.0.1:1")
    parser.add_argument("--text-only", action="store_true", help="Skip both speech synthesis cases")
    parser.add_argument("--max-output-tokens", type=int, default=160)
    parser.add_argument("--model", default="local-audio-bridge")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.text_only and args.tts_url == "http://127.0.0.1:1":
        parser.error("--tts-url is required for the speech cases")
    if not 1 <= args.max_output_tokens <= 2048:
        parser.error("invalid comprehension output token budget")
    for address in (args.comprehension_url, args.tts_url):
        if httpx.URL(address).host not in {"127.0.0.1", "::1", "localhost"}:
            parser.error("video probes require loopback inference workers")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    reversed_clip = args.out / "reversed.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "1", "-i", str(args.video),
        "-vf", "reverse", "-an", "-threads", "1", "-c:v", "libx264", str(reversed_clip),
    ], check=True, timeout=20)
    rows = []
    for name, transport, reasoning, speak, reverse in (
        ("native_default", "native", None, False, False),
        ("native_reasoning_none", "native", "none", False, False),
        ("native_reversed", "native", "none", False, True),
        ("native_sophon", "native", "none", True, False),
        ("frames_reasoning_none", "image_frames", "none", False, False),
        ("frames_reversed", "image_frames", "none", False, True),
        ("frames_sophon", "image_frames", "none", True, False),
    ):
        if speak and args.text_only:
            continue
        rows.append(run_case(
            args, case=name, fixture=reversed_clip if reverse else args.video,
            expected=["blue", "red"] if reverse else ["red", "blue"],
            transport=transport, reasoning=reasoning, speak=speak,
        ))
        (args.out / "report.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    if args.max_output_tokens != 160 or args.text_only:
        (args.out / "config.json").write_text(json.dumps({
            "max_output_tokens": args.max_output_tokens, "text_only": args.text_only,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
