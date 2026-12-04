"""Replay a fixed voiced request through Sophon's committed native acoustic turn."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
import wave
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event, Lock

from probe_runtime_tool_turn import FIXTURE, TOOLS, dispatch_weather, load_backplane
from training_suite.models.acoustic_input import AUDIO_SAMPLE_RATE, qwen_pcm_embedder
from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.sophon_acoustic_session import (
    INPUT_FRAME_BYTES,
    AcousticTurnCancelled,
    AcousticTurnDone,
    AcousticTurnSession,
)
from training_suite.sophon_runtime import NativeSpeechFailure, NativeSpeechFrame, NativeToolResult, NativeTurnRuntime
from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeech

FIXTURE_SCHEMA = "robit.sophon-seattle-audio-fixture.v1"
REQUEST = "What is the weather in Seattle right now?"
FRAME_S = 0.020
POSTROLL_FRAMES = 10
MESSAGES = [
    {
        "role": "system",
        "content": (
            "Listen to the user's audio. For current weather, call get_weather with the city "
            "spoken by the user. Ask if the city is unclear. After the result, answer in one short sentence."
        ),
    },
    {"role": "user", "content": ""},
]


def _sha(pcm: bytes) -> str:
    return hashlib.sha256(pcm).hexdigest()


def _file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_wav(path: Path, pcm: bytes, rate: int) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(pcm)


def prepare_fixture(out: Path) -> dict:
    """Freeze synthetic 16 kHz speech, a committed prefix and subsequent silence."""
    if out.suffix != ".json":
        raise ValueError("fixture receipt must use a .json filename")
    out.parent.mkdir(parents=True, exist_ok=True)
    speech_flags = ["-v", "en-us", "-s", "155", "-p", "50", "-a", "100", "-z"]
    convert_flags = [
        "-nostdin", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(AUDIO_SAMPLE_RATE),
        "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1",
    ]
    tts = subprocess.run(
        ["espeak-ng", *speech_flags, "--stdout", REQUEST], check=True, capture_output=True, timeout=15,
    )
    raw = subprocess.run(
        ["ffmpeg", *convert_flags], input=tts.stdout, check=True, capture_output=True, timeout=15,
    ).stdout
    if not raw or len(raw) % 2 or not any(raw):
        raise ValueError("fixture synthesis returned invalid or silent PCM")
    voiced_span = raw + bytes((-len(raw)) % INPUT_FRAME_BYTES)
    pcm = voiced_span + bytes(POSTROLL_FRAMES * INPUT_FRAME_BYTES)
    wav = out.with_suffix(".wav")
    _write_wav(wav, pcm, AUDIO_SAMPLE_RATE)
    receipt = {
        "schema": FIXTURE_SCHEMA,
        "reference_utterance": REQUEST,
        "sample_rate_hz": AUDIO_SAMPLE_RATE,
        "channels": 1,
        "format": "pcm_s16le",
        "frame_ms": 20,
        "synthesized_samples": len(raw) // 2,
        "frame_count": len(pcm) // INPUT_FRAME_BYTES,
        "speech_stopped_through_seq": len(voiced_span) // INPUT_FRAME_BYTES - 1,
        "pcm_sha256": _sha(pcm),
        "committed_pcm_sha256": _sha(voiced_span),
        "wav_sha256": _file_sha(wav),
        "synthesis": {
            "espeak_ng": subprocess.check_output(["espeak-ng", "--version"], text=True, timeout=5).splitlines()[0],
            "speech_flags": speech_flags,
            "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True, timeout=5).splitlines()[0],
            "conversion_flags": convert_flags,
        },
    }
    _write_json(out, receipt)
    return receipt


@dataclass(frozen=True)
class PreparedAudio:
    pcm: bytes
    through_seq: int
    receipt: dict


def load_fixture(path: Path) -> PreparedAudio:
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("schema") != FIXTURE_SCHEMA or receipt.get("reference_utterance") != REQUEST:
        raise ValueError("expected the prepared Seattle audio fixture")
    wav = path.with_suffix(".wav")
    if _file_sha(wav) != receipt["wav_sha256"]:
        raise ValueError("fixture WAV hash mismatch")
    with wave.open(str(wav), "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, AUDIO_SAMPLE_RATE):
            raise ValueError("fixture must contain 16 kHz mono PCM16")
        if not 0 < stream.getnframes() <= AUDIO_SAMPLE_RATE * 30:
            raise ValueError("fixture exceeds the input duration budget")
        pcm = stream.readframes(stream.getnframes())
    through_seq = receipt["speech_stopped_through_seq"]
    if type(through_seq) is not int or through_seq < 0 or len(pcm) % INPUT_FRAME_BYTES:
        raise ValueError("fixture has an invalid speech-stop frame boundary")
    boundary = (through_seq + 1) * INPUT_FRAME_BYTES
    if (
        len(pcm) // INPUT_FRAME_BYTES != receipt["frame_count"]
        or len(pcm) - boundary != POSTROLL_FRAMES * INPUT_FRAME_BYTES
        or not any(pcm[:boundary])
        or any(pcm[boundary:])
        or _sha(pcm) != receipt["pcm_sha256"]
        or _sha(pcm[:boundary]) != receipt["committed_pcm_sha256"]
    ):
        raise ValueError("fixture PCM or committed boundary does not match its receipt")
    return PreparedAudio(pcm, through_seq, receipt)


class Timeline:
    def __init__(self):
        self.started = time.monotonic()
        self.events = []
        self.lock = Lock()

    def mark(self, name: str, **details) -> None:
        with self.lock:
            self._append(name, details)

    def finish(self) -> list[dict]:
        with self.lock:
            self._append("probe_finished", {})
            return list(self.events)

    def _append(self, name: str, details: dict) -> None:
        self.events.append({
            "event": name, "elapsed_ms": round((time.monotonic() - self.started) * 1_000, 3), **details,
        })


class RecordedBackplane:
    def __init__(self, backplane, timeline: Timeline):
        self.backplane = backplane
        self.signature = backplane.signature
        self.tokenizer = backplane.tokenizer
        self.timeline = timeline
        self.packs = []

    def pack(self, messages, media=None, *, tools=None, audio_index=None):
        self.packs.append({
            "messages": deepcopy(messages),
            "audio_index": audio_index,
            "audio_shape": list(media.embeddings.shape),
            "attended_audio_positions": int(media.attention_mask.sum().item()),
        })
        self.timeline.mark("model_pack")
        return self.backplane.pack(messages, media, tools=tools, audio_index=audio_index)

    def generate(self, packed, **options):
        self.timeline.mark("model_generate_start")
        try:
            return self.backplane.generate(packed, **options)
        finally:
            self.timeline.mark("model_generate_return")


@dataclass(frozen=True)
class ProbeRun:
    summary: dict
    messages: dict
    audio: dict
    timings: dict
    pcm: bytes


def run_probe(
    fixture: PreparedAudio, backplane, embed_pcm, speech=None, *,
    cancel_at: str | None = None, max_new_tokens: int = 160, timeout_s: float = 120.0, pace_input: bool = True,
) -> ProbeRun:
    timeline = Timeline()
    recorded = RecordedBackplane(backplane, timeline)
    runtime = NativeTurnRuntime(recorded, speech)
    gate_ready, gate_returned = Event(), Event()
    deadline = time.monotonic() + timeout_s
    events, encoded = [], []
    pcm = bytearray()
    first_nonzero = False
    committed = False
    cancelled = False
    failure = None

    def encode(data, token):
        encoded.append({"pcm_sha256": _sha(data), "samples": len(data) // 2})
        timeline.mark("encoder_start")
        media = embed_pcm(data, token)
        timeline.mark("encoder_return")
        return media

    def dispatch(call, token):
        timeline.mark("tool_dispatch", call_id=call.id)
        result = dispatch_weather(call, token)
        timeline.mark("tool_callback_return", call=asdict(call), status=result.status)
        return result

    def run(messages, *, media, cancelled, await_commit):
        def gate():
            timeline.mark("draft_ready")
            gate_ready.set()
            allowed = await_commit()
            timeline.mark("draft_gate_return", committed=allowed)
            gate_returned.set()
            return allowed

        yield from runtime.run_committed_turn(
            messages, media=media, tools=TOOLS, dispatch=dispatch, cancelled=cancelled,
            speak=speech is not None, max_new_tokens=max_new_tokens, await_commit=gate,
        )

    def wait(event: Event, label: str) -> None:
        if not event.wait(max(0.0, deadline - time.monotonic())):
            raise TimeoutError(f"timed out waiting for {label}")

    try:
        with AcousticTurnSession(run, encode) as session:
            input_start = time.monotonic()
            timeline.mark("input_start")
            for seq, start in enumerate(range(0, len(fixture.pcm), INPUT_FRAME_BYTES)):
                if pace_input:
                    time.sleep(max(0.0, input_start + FRAME_S * (seq + 1) - time.monotonic()))
                if time.monotonic() >= deadline:
                    raise TimeoutError("prepared audio replay exceeded the probe deadline")
                session.append_audio(seq, fixture.pcm[start:start + INPUT_FRAME_BYTES])
                if seq == fixture.through_seq:
                    timeline.mark("last_committed_input_frame", seq=seq)
            timeline.mark("speech_stopped", through_seq=fixture.through_seq)
            generation = session.speech_stopped(MESSAGES, through_seq=fixture.through_seq)
            if cancel_at == "draft":
                wait(gate_ready, "the private native draft")
                timeline.mark("cancel_requested", at="draft", generation=generation)
                if session.speech_started() is not None:
                    raise RuntimeError("draft cancellation unexpectedly reported committed output")
                wait(gate_returned, "the discarded draft")
                cancelled = session.receive(0) is None
            else:
                timeline.mark("commit_requested", generation=generation)
                committed = session.commit(generation)
                if not committed:
                    raise RuntimeError("prepared utterance was not committed")
                timeline.mark("commit_returned", generation=generation)
                while True:
                    item = session.receive(max(0.0, deadline - time.monotonic()))
                    if item is None:
                        raise TimeoutError("native acoustic response did not finish before the deadline")
                    if item.generation != generation:
                        raise RuntimeError("native acoustic response crossed its generation fence")
                    event = item.event
                    if isinstance(event, NativeSpeechFrame):
                        if event.sample_rate_hz != SAMPLE_RATE:
                            raise ValueError("unexpected native speech sample rate")
                        if not pcm:
                            timeline.mark("first_pcm", sample_rate_hz=event.sample_rate_hz)
                        if not first_nonzero and any(event.pcm):
                            first_nonzero = True
                            timeline.mark("first_nonzero_pcm")
                        pcm.extend(event.pcm)
                        if cancel_at == "first-pcm":
                            timeline.mark("cancel_requested", at="first-pcm", generation=generation)
                            session.speech_started()
                    else:
                        events.append({"type": type(event).__name__, "generation": generation, **asdict(event)})
                        timeline.mark("response_event", type=type(event).__name__)
                    if isinstance(event, AcousticTurnCancelled):
                        cancelled = True
                        break
                    if isinstance(event, AcousticTurnDone):
                        session.playback_finished(generation)
                        if event.status != "ok":
                            raise RuntimeError(event.error or "native acoustic turn failed")
                        break
    except Exception as exc:
        failure = {"type": type(exc).__name__, "message": str(exc)}
    timing_events = timeline.finish()

    dispatched = [
        {"call": event["call"], "status": event["status"]}
        for event in timing_events if event["event"] == "tool_callback_return"
    ]
    results = [event for event in events if event["type"] == NativeToolResult.__name__]
    replies = [event for event in events if event["type"] == NativeAssistantTurn.__name__]
    reinjected = [
        row["tool_call_id"] for pack in recorded.packs for row in pack["messages"] if row["role"] == "tool"
    ]
    reply_calls = [call for reply in replies for call in reply["calls"]]
    final = replies[-1]["text"].casefold() if replies and not replies[-1]["calls"] else ""
    grounded = (
        len(results) == len(dispatched) == len(reply_calls) == 1
        and results[0]["status"] == "ok"
        and results[0]["data"] == FIXTURE
        and results[0]["call"] == dispatched[0]["call"] == reply_calls[0]
        and reinjected == [reply_calls[0]["id"]]
        and bool(re.search(r"\b(?:17|seventeen)\b", final))
        and "light rain" in final
    )
    no_speech_error = not any(event["type"] == NativeSpeechFailure.__name__ for event in events)
    if cancel_at == "draft":
        verified = cancelled and not committed and not events and not dispatched and not pcm
    elif cancel_at == "first-pcm":
        verified = committed and cancelled and bool(pcm) and no_speech_error
    else:
        verified = committed and grounded and (speech is None or (first_nonzero and no_speech_error))
    encoded_span_matched = encoded == [{
        "pcm_sha256": fixture.receipt["committed_pcm_sha256"],
        "samples": (fixture.through_seq + 1) * INPUT_FRAME_BYTES // 2,
    }]
    summary = {
        "passed": failure is None and verified and encoded_span_matched,
        "committed": committed,
        "cancelled": cancelled,
        "cancel_at": cancel_at,
        "grounded_text": grounded,
        "encoded_span_matched": encoded_span_matched,
        "speech_requested": speech is not None,
        "failure": failure,
    }
    messages = {
        "input": MESSAGES, "tools": TOOLS, "prompt_packs": recorded.packs, "events": events, "dispatches": dispatched,
    }
    audio = {
        "fixture": fixture.receipt, "encoded_spans": encoded,
        "output_sample_rate_hz": SAMPLE_RATE, "output_samples": len(pcm) // 2,
        "output_pcm_sha256": _sha(pcm) if pcm else None,
    }
    timings = {
        "clock": "monotonic", "input_paced": pace_input, "frame_ms": 20, "events": timing_events,
    }
    return ProbeRun(summary, messages, audio, timings, bytes(pcm))


def write_receipts(out: Path, result: ProbeRun, assets: dict) -> dict:
    audio = dict(result.audio)
    if result.pcm:
        wav = out.with_suffix(".wav")
        _write_wav(wav, result.pcm, SAMPLE_RATE)
        audio["output_wav"] = {"file": wav.name, "sha256": _file_sha(wav)}
    files = {}
    for name, receipt in (("messages", result.messages), ("audio", audio), ("timings", result.timings)):
        path = out.with_suffix(f".{name}.json")
        _write_json(path, receipt)
        files[name] = {"file": path.name, "sha256": _file_sha(path)}
    report = {"schema": "robit.sophon-acoustic-tool-probe.v1", **result.summary, "assets": assets, "receipts": files}
    _write_json(out, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prepare = modes.add_parser("prepare-fixture", help="synthesize and hash the fixed Seattle audio")
    prepare.add_argument("--out", type=Path, required=True)
    replay = modes.add_parser("run", help="run on a broker-scoped native model")
    replay.add_argument("--fixture", type=Path, required=True)
    replay.add_argument("--model", type=Path, required=True)
    replay.add_argument("--donor-config", type=Path, required=True)
    replay.add_argument("--donor-projector", type=Path, required=True)
    replay.add_argument("--connector", type=Path, required=True)
    replay.add_argument("--out", type=Path, required=True)
    replay.add_argument("--ready", type=Path, required=True)
    replay.add_argument("--speech-worker-url")
    replay.add_argument("--cancel-at", choices=("draft", "first-pcm"))
    replay.add_argument("--max-new-tokens", type=int, default=160)
    replay.add_argument("--timeout-s", type=float, default=120.0)
    args = parser.parse_args()
    if args.mode == "prepare-fixture":
        print(json.dumps(prepare_fixture(args.out), indent=2))
        return
    if args.out.suffix != ".json" or not 0 < args.timeout_s <= 600 or args.max_new_tokens <= 0:
        parser.error("run requires a .json receipt, a positive token budget, and a timeout at most 600 seconds")
    if args.cancel_at == "first-pcm" and args.speech_worker_url is None:
        parser.error("--cancel-at first-pcm requires --speech-worker-url")

    import torch
    from transformers import AutoFeatureExtractor

    from training_suite.training.acoustic_projection import load_acoustic_connector
    from training_suite.training.omni_encoder_bridge import load_omni_audio_encoder_from_gguf

    fixture = load_fixture(args.fixture)
    model_path, donor_config, donor_projector, connector_path = (
        path.resolve(strict=True) for path in (args.model, args.donor_config, args.donor_projector, args.connector)
    )
    speech = SophonSpeech(args.speech_worker_url) if args.speech_worker_url else None
    backplane, attention = load_backplane(model_path)
    extractor = AutoFeatureExtractor.from_pretrained(donor_config, local_files_only=True)
    donor, donor_report = load_omni_audio_encoder_from_gguf(
        donor_projector, omni_source=str(donor_config), dtype=torch.bfloat16, device="cuda:0",
    )
    connector = load_acoustic_connector(connector_path, device="cuda:0", dtype=torch.float32)
    if connector.config.target_width != backplane.signature.hidden_width:
        raise ValueError("acoustic connector target width does not match the selected native model")
    assets = {
        "model": str(model_path),
        "model_config_sha256": _file_sha(model_path / "config.json"),
        "backplane": asdict(backplane.signature),
        "attention": attention,
        "donor": donor_report,
        "donor_config_sha256": _file_sha(donor_config / "config.json"),
        "donor_preprocessor_sha256": _file_sha(donor_config / "preprocessor_config.json"),
        "donor_projector_sha256": _file_sha(donor_projector),
        "connector": str(connector_path),
        "connector_config_sha256": _file_sha(connector_path / "bridge_config.json"),
        "connector_weights_sha256": _file_sha(connector_path / "bridge.safetensors"),
        "device": torch.cuda.get_device_name(0),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.ready.write_text("ready\n", encoding="utf-8")
    result = run_probe(
        fixture, backplane, qwen_pcm_embedder(extractor, donor, connector), speech,
        cancel_at=args.cancel_at, max_new_tokens=args.max_new_tokens, timeout_s=args.timeout_s,
    )
    report = write_receipts(args.out, result, assets)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
