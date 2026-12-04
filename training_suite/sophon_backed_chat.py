"""Run an explicit Ollama-backed turn with native tools and frozen Sophon speech."""

from __future__ import annotations

import argparse
import json
import time
import wave
from contextlib import ExitStack, closing
from dataclasses import asdict
from pathlib import Path
from threading import Event

from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.models.ollama_backplane import OllamaChatBackplane
from training_suite.sophon_runtime import NativeSpeechFailure, NativeSpeechFrame, NativeTurnRuntime


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ollama-origin", required=True, help="Explicit local Ollama worker origin")
    parser.add_argument("--model", required=True, help="Installed Ollama model tag")
    parser.add_argument("--speech-worker-url", help="Original Sophon worker URL. Omit for a text and tool control.")
    parser.add_argument("--wav-output", type=Path)
    parser.add_argument("--system")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", type=Path, action="append", default=[])
    parser.add_argument("--language", default="en")
    parser.add_argument("--voice")
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--num-context", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--mcp-command")
    parser.add_argument("--mcp-arg", action="append", default=[])
    parser.add_argument("--allow-tool", action="append", default=[])


def run_cli(args: argparse.Namespace) -> None:
    from PIL import Image

    from training_suite.sophon_speech import LANGUAGES, SAMPLE_RATE, SophonSpeech

    if bool(args.speech_worker_url) != bool(args.wav_output) or args.language not in LANGUAGES:
        raise SystemExit("Provide a supported language and use --speech-worker-url with --wav-output")
    if bool(args.allow_tool) != bool(args.mcp_command) or (args.mcp_arg and not args.mcp_command):
        raise SystemExit("Configure the local MCP command together with an explicit tool allowlist")
    if not args.prompt.strip() or len(args.image) > 4:
        raise SystemExit("Provide a nonempty prompt and at most four local images")

    content = args.prompt
    if args.image:
        content = []
        for image in args.image:
            with Image.open(image) as opened:
                if opened.width * opened.height > 4_194_304:
                    raise SystemExit("A local image exceeds the native input limit")
                content.append({"type": "image", "image": opened.convert("RGB")})
        content.append({"type": "text", "text": args.prompt})
    messages = [{"role": "system", "content": args.system}] if args.system else []
    messages.append({"role": "user", "content": content})
    backplane = OllamaChatBackplane(args.ollama_origin, args.model, context=args.num_context, think=args.think)
    speech = SophonSpeech(args.speech_worker_url, voice=args.voice) if args.speech_worker_url else None
    runtime = NativeTurnRuntime(backplane, speech)
    cancelled = Event()
    options = {"language": args.language, "max_new_tokens": args.max_new_tokens, "speak": speech is not None, "cancelled": cancelled}

    with ExitStack() as stack:
        if args.mcp_command:
            from mcp import StdioServerParameters

            from training_suite.sophon_mcp import open_local_mcp_tools

            parameters = StdioServerParameters(command=args.mcp_command, args=args.mcp_arg)
            mcp = stack.enter_context(open_local_mcp_tools(parameters, allowlist=args.allow_tool))
            events = mcp.run_committed_turn(runtime, messages, **options)
        else:
            events = runtime.run_committed_turn(messages, **options)
        stack.enter_context(closing(events))
        audio = None
        if args.wav_output:
            output = stack.enter_context(args.wav_output.open("xb"))
            audio = stack.enter_context(wave.open(output, "wb"))
            audio.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        started = time.monotonic()
        first_pcm = False
        try:
            for event in events:
                elapsed = round((time.monotonic() - started) * 1000, 3)
                if isinstance(event, NativeSpeechFrame):
                    audio.writeframesraw(event.pcm)
                    if not first_pcm and any(event.pcm):
                        print(json.dumps({"event": "first_nonsilent_pcm", "elapsed_ms": elapsed}), flush=True)
                        first_pcm = True
                elif isinstance(event, NativeSpeechFailure):
                    raise SystemExit(f"Sophon speech failed: {event.message}")
                else:
                    kind = "assistant" if isinstance(event, NativeAssistantTurn) else "tool_result"
                    print(json.dumps({"event": kind, "elapsed_ms": elapsed, **asdict(event)}, ensure_ascii=False), flush=True)
        finally:
            cancelled.set()
