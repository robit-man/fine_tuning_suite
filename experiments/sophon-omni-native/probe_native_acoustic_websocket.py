"""Replay the frozen Seattle waveform into the native acoustic WebSocket."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import time
import wave
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

from websockets.asyncio.client import connect

from probe_acoustic_tool_turn import PreparedAudio, load_fixture
from training_suite.sophon_acoustic_session import INPUT_FRAME_BYTES
from training_suite.sophon_acoustic_websocket import INPUT_HEADER, OUTPUT_HEADER, PATH, PROTOCOL
from training_suite.sophon_speech import SAMPLE_RATE
from training_suite.sophon_vad import SileroSpeechProbability, SophonVoiceBoundaries


def speech_boundary(through_seq: int, image: dict | None, video: dict | None = None) -> str:
    control = {"type": "input.speech_stopped", "through_seq": through_seq}
    if image is not None:
        control["image"] = image
    if video is not None:
        control["video"] = video
    return json.dumps(control)


async def stage_and_commit(socket, fixture, first_seq: int, image=None, video=None) -> tuple[int, float, int, list[dict]]:
    await socket.send('{"type":"input.speech_started"}')
    started = time.monotonic()
    for index, offset in enumerate(range(0, len(fixture.pcm), INPUT_FRAME_BYTES)):
        await socket.send(INPUT_HEADER.pack(first_seq + index) + fixture.pcm[offset:offset + INPUT_FRAME_BYTES])
        await asyncio.sleep(max(0, started + (index + 1) * 0.02 - time.monotonic()))
    await socket.send(speech_boundary(first_seq + fixture.through_seq, image, video))
    staged = json.loads(await socket.recv())
    if staged["type"] != "input.staged":
        raise RuntimeError("the frozen audio boundary was rejected")
    generation = staged["generation"]
    try:
        await asyncio.wait_for(socket.recv(), timeout=0.2)
    except TimeoutError:
        pass
    else:
        raise RuntimeError("the session returned output before the committed turn")
    committed = time.monotonic()
    await socket.send(json.dumps({"type": "input.commit", "generation": generation}))
    return generation, committed, first_seq + len(fixture.pcm) // INPUT_FRAME_BYTES, []


async def stage_with_vad(
    socket, fixture, first_seq: int, detector: SophonVoiceBoundaries, image=None, video=None,
) -> tuple[int, float, int, list[dict]]:
    pcm = fixture.pcm + bytes(40 * INPUT_FRAME_BYTES)
    controls = []
    generation = None
    started = time.monotonic()
    for seq, offset in enumerate(range(0, len(pcm), INPUT_FRAME_BYTES)):
        frame = pcm[offset:offset + INPUT_FRAME_BYTES]
        await socket.send(INPUT_HEADER.pack(first_seq + seq) + frame)
        for boundary in detector.feed(seq, frame):
            controls.append(asdict(boundary))
            if boundary.kind in {"speech_started", "speech_resumed"}:
                await socket.send('{"type":"input.speech_started"}')
                generation = None
            elif boundary.kind == "draft":
                await socket.send(speech_boundary(first_seq + boundary.through_seq, image, video))
                response = json.loads(await socket.recv())
                if response["type"] != "input.staged":
                    raise RuntimeError("the detected draft audio boundary was rejected")
                generation = response["generation"]
            elif boundary.kind == "commit":
                if generation is None:
                    raise RuntimeError("VAD committed without a staged acoustic generation")
                try:
                    await asyncio.wait_for(socket.recv(), timeout=0.001)
                except TimeoutError:
                    pass
                else:
                    raise RuntimeError("native output arrived during the VAD draft")
                committed = time.monotonic()
                await socket.send(json.dumps({"type": "input.commit", "generation": generation}))
                return generation, committed, first_seq + seq + 1, controls
        remaining = max(0.0, started + (seq + 1) * 0.02 - time.monotonic())
        try:
            await asyncio.wait_for(socket.recv(), timeout=remaining)
        except TimeoutError:
            continue
        raise RuntimeError("the session returned output before the VAD commitment")
    raise RuntimeError("Silero did not commit a speech turn on the frozen waveform")


async def interrupt_playback(socket, generation: int) -> dict:
    while True:
        packet = await socket.recv()
        if isinstance(packet, bytes) and OUTPUT_HEADER.unpack_from(packet)[0] == generation and any(packet[OUTPUT_HEADER.size:]):
            break
        if isinstance(packet, str) and json.loads(packet).get("type") == "response.done":
            raise RuntimeError("the interruption turn finished without a non-silent frame")
    requested = time.monotonic()
    await socket.send('{"type":"input.speech_started"}')
    pre_fence_frames = 0
    fenced = None
    done = None
    while fenced is None or done is None:
        packet = await socket.recv()
        if isinstance(packet, bytes):
            if fenced is not None or OUTPUT_HEADER.unpack_from(packet)[0] != generation:
                raise RuntimeError("old PCM arrived after its cancellation fence")
            pre_fence_frames += 1
            continue
        event = json.loads(packet)
        if event.get("generation") != generation:
            raise RuntimeError("unexpected generation during barge-in")
        if event["type"] == "response.cancel":
            fenced = (time.monotonic() - requested) * 1_000
        elif event["type"] == "response.done":
            done = event["status"]
    return {"generation": generation, "fence_rtt_ms": fenced, "terminal_status": done,
            "frames_received_before_fence": pre_fence_frames}


async def replay(
    url: str, fixture, *, barge_in: bool = False, vad_model: Path | None = None, expected_phrase: str | None = None,
    image: dict | None = None, video: dict | None = None,
) -> tuple[dict, bytes]:
    if image is not None and video is not None:
        raise ValueError("use one current video or image for a replay")
    result = {"fixture_pcm_sha256": fixture.receipt["committed_pcm_sha256"], "events": []}
    if vad_model is not None:
        result["boundary_source"] = "pinned_original_sophon_silero_vad"
    output = bytearray()

    async def start(socket, first_seq):
        if vad_model is None:
            return await stage_and_commit(socket, fixture, first_seq, image, video)
        detector = SophonVoiceBoundaries(SileroSpeechProbability(vad_model))
        return await stage_with_vad(socket, fixture, first_seq, detector, image, video)

    async with connect(url, proxy=None, max_size=65_536, close_timeout=2) as socket:
        async with asyncio.timeout(150):
            ready = json.loads(await socket.recv())
            if ready["type"] != "session.ready" or ready["protocol"] != PROTOCOL:
                raise RuntimeError("the native acoustic worker returned an unexpected protocol")
            if image is not None:
                input_image = ready["input"].get("current_image", {})
                if image["mime_type"] not in input_image.get("mime_types", []):
                    raise ValueError("the selected native worker does not accept the fixture image format")
            if video is not None:
                input_video = ready["input"].get("current_video", {})
                if any(frame["mime_type"] not in input_video.get("mime_types", []) for frame in video["frames"]):
                    raise ValueError("the selected native worker does not accept the fixture video formats")
            result["contract"] = ready
            generation, committed, next_seq, first_boundaries = await start(socket, 0)
            if first_boundaries:
                result["vad_boundaries"] = [first_boundaries]
            if barge_in:
                result["interruption"] = await interrupt_playback(socket, generation)
                generation, committed, _, second_boundaries = await start(socket, next_seq)
                if second_boundaries:
                    result["vad_boundaries"].append(second_boundaries)
                if generation <= result["interruption"]["generation"]:
                    raise RuntimeError("the resumed turn did not receive a new generation")
            result["precommit_output_empty"] = True
            sequence = 0
            while True:
                message = await socket.recv()
                elapsed = (time.monotonic() - committed) * 1_000
                if isinstance(message, bytes):
                    if OUTPUT_HEADER.unpack_from(message) != (generation, sequence):
                        raise RuntimeError("unexpected generation or sequence in native PCM output")
                    frame = message[OUTPUT_HEADER.size:]
                    if not frame or len(frame) % 2:
                        raise RuntimeError("invalid native PCM frame")
                    if any(frame):
                        result.setdefault("first_nonsilent_client_pcm_ms", elapsed)
                    output.extend(frame)
                    sequence += 1
                else:
                    event = json.loads(message)
                    if event.get("generation") != generation:
                        raise RuntimeError("unexpected generation in native acoustic event")
                    result["events"].append({"elapsed_since_commit_ms": elapsed, **event})
                    if event["type"] == "response.done":
                        result["turn_status"] = event["status"]
                        break
            await socket.send(json.dumps({"type": "playback.finished", "generation": generation}))
            receipt = json.loads(await socket.recv())
            if receipt != {"type": "playback.acknowledged", "generation": generation}:
                raise RuntimeError("native acoustic worker did not acknowledge completion")
    calls = [event for event in result["events"] if event["type"] == "response.tool.call"]
    results = [event for event in result["events"] if event["type"] == "tool.result"]
    text = [event["text"] for event in result["events"] if event["type"] == "response.text.final"]
    final = text[-1].casefold() if text else ""
    speech_ok = (result["turn_status"] == "ok" and "first_nonsilent_client_pcm_ms" in result
                 and all(event["type"] != "response.speech_error" for event in result["events"]))
    if expected_phrase is not None:
        result["expected_no_tool_phrase"] = expected_phrase
        result["passed"] = speech_ok and not calls and not results and expected_phrase.casefold() in final
    else:
        result["passed"] = (
            speech_ok and len(calls) == len(results) == 1
            and calls[0]["name"] == "get_weather" and calls[0]["id"] == results[0]["id"]
            and set(calls[0]["arguments"]) == {"city"} and str(calls[0]["arguments"]["city"]).casefold() == "seattle"
            and results[0]["status"] == "ok" and "light rain" in final and ("17" in final or "seventeen" in final)
        )
    return result, bytes(output)


def read_pcm_fixture(path: Path) -> PreparedAudio:
    with wave.open(str(path), "rb") as source:
        if source.getparams()[:3] != (1, 2, 16_000) or not 0 < source.getnframes() <= 30 * 16_000:
            raise ValueError("the WAV probe requires up to 30 seconds of 16 kHz mono PCM16LE input")
        pcm = source.readframes(source.getnframes())
    pcm += bytes(-len(pcm) % INPUT_FRAME_BYTES)
    through_seq = len(pcm) // INPUT_FRAME_BYTES - 1
    return PreparedAudio(pcm, through_seq, {"committed_pcm_sha256": hashlib.sha256(pcm).hexdigest()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--fixture", type=Path, help="Pinned Seattle tool fixture receipt")
    inputs.add_argument("--wav", type=Path, help="Independent no-tool audio circuit")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--barge-in", action="store_true", help="Interrupt first audible PCM and replay in a new generation")
    parser.add_argument("--vad-model", type=Path, help="Use the pinned Sophon Silero model to stage and commit speech")
    parser.add_argument("--expect-phrase", help="Required visible phrase for the no-tool WAV circuit")
    parser.add_argument("--image", type=Path, help="Attach a new JPEG or PNG to each tested audio draft")
    args = parser.parse_args()
    url = urlsplit(args.url)
    if (url.scheme != "ws" or url.hostname not in {"127.0.0.1", "::1", "localhost"} or url.path != PATH
            or url.username is not None or url.password is not None or url.query or url.fragment):
        parser.error("the native acoustic WebSocket must be the loopback acoustic route")
    if bool(args.wav) != bool(args.expect_phrase and args.expect_phrase.strip()):
        parser.error("--wav and --expect-phrase must be used together")
    image = None
    if args.image is not None:
        mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(args.image.suffix.lower())
        if mime is None:
            parser.error("--image requires a JPEG or PNG")
        raw = args.image.read_bytes()
        image = {"mime_type": mime, "base64": base64.b64encode(raw).decode()}
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    fixture = read_pcm_fixture(args.wav) if args.wav else load_fixture(args.fixture)
    result, pcm = asyncio.run(replay(
        args.url, fixture, barge_in=args.barge_in, vad_model=args.vad_model, expected_phrase=args.expect_phrase, image=image,
    ))
    if image is not None:
        result["input_image_sha256"] = hashlib.sha256(raw).hexdigest()
    if pcm:
        output = args.out / "output.wav"
        with wave.open(str(output), "wb") as stream:
            stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            stream.writeframes(pcm)
        result["output_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    (args.out / "capture.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": result["passed"], "events": len(result["events"])}))


if __name__ == "__main__":
    main()
