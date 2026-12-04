"""Run an identical native tool fixture across the two frozen backplanes."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import wave
from dataclasses import asdict
from pathlib import Path

from training_suite.models.backplane import NativeAudioBackplane
from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.sophon_runtime import NativeSpeechFailure, NativeSpeechFrame, NativeToolResult, NativeTurnRuntime
from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeech

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}]
MESSAGES = [
    {"role": "system", "content": "Use the weather tool for live conditions. You may acknowledge the request briefly. After the tool result, state the temperature and conditions in one short sentence."},
    {"role": "user", "content": "What is the weather in Seattle right now?"},
]
FIXTURE = {"temperature_c": 17, "conditions": "light rain"}


def load_backplane(model_path: Path) -> tuple[NativeAudioBackplane, str]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.device_count() != 1:
        raise SystemExit("This probe requires exactly one broker-scoped CUDA device")

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    attention = "eager" if config.model_type == "inkling2_loop_text" else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, device_map={"": "cuda:0"}, config=config,
        dtype=torch.bfloat16, attn_implementation=attention,
    ).eval()
    if any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise RuntimeError("native model did not load entirely on CUDA")
    return NativeAudioBackplane(model, tokenizer), attention


def dispatch_weather(call, cancelled):
    if cancelled.is_set():
        return NativeToolResult(call, "cancelled", None)
    if call.name != "get_weather" or {"city": "seattle"} != {
        key: str(value).strip().casefold() for key, value in call.arguments.items()
    }:
        return NativeToolResult(call, "error", {"message": "Unknown fixture arguments"})
    return NativeToolResult(call, "ok", FIXTURE)


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--speech-worker-url")
    args = parser.parse_args()
    backplane, attention = load_backplane(args.model)
    worker = SophonSpeech(args.speech_worker_url) if args.speech_worker_url else None
    runtime = NativeTurnRuntime(backplane, worker)
    args.ready.write_text("ready\n")

    report = {
        "model": args.model.name, "backplane": asdict(backplane.signature), "attention": attention,
        "messages": MESSAGES, "tools": TOOLS, "fixture_result": FIXTURE,
        "speech_requested": worker is not None, "device": torch.cuda.get_device_name(0), "events": [],
    }
    started = time.monotonic()
    pcm = bytearray()
    try:
        for event in runtime.run_committed_turn(MESSAGES, tools=TOOLS, dispatch=dispatch_weather, speak=worker is not None):
            elapsed = round((time.monotonic() - started) * 1000, 3)
            if isinstance(event, NativeSpeechFrame):
                if not pcm:
                    report["first_delivered_pcm_ms"] = elapsed
                if "first_nonsilent_pcm_ms" not in report and any(event.pcm):
                    report["first_nonsilent_pcm_ms"] = elapsed
                pcm.extend(event.pcm)
            else:
                report["events"].append({"elapsed_ms": elapsed, "type": type(event).__name__, **asdict(event)})
    except Exception as exc:
        report["failure"] = {"type": type(exc).__name__, "message": str(exc)}
    if pcm:
        with wave.open(str(args.out.with_suffix(".wav")), "wb") as output:
            output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            output.writeframes(pcm)
        report["pcm_sha256"] = hashlib.sha256(pcm).hexdigest()
        report["pcm_samples"] = len(pcm) // 2
    results = [event for event in report["events"] if event["type"] == NativeToolResult.__name__]
    replies = [event for event in report["events"] if event["type"] == NativeAssistantTurn.__name__]
    final = replies[-1]["text"].casefold() if replies and not replies[-1]["calls"] else ""
    report["passed"] = (
        "failure" not in report and len(results) == 1 and results[0]["status"] == "ok"
        and ("17" in final or "seventeen" in final) and "light rain" in final
        and (worker is None or ("first_nonsilent_pcm_ms" in report and not any(
            event["type"] == NativeSpeechFailure.__name__ for event in report["events"]
        )))
    )
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
