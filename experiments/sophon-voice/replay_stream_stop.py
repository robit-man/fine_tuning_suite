"""Exercise the original streaming speech boundary and the deployed speech client."""

import argparse
import asyncio
from concurrent.futures import Future
import json
from pathlib import Path
from threading import Event, Timer
from time import monotonic
import wave

from websockets.asyncio.client import connect

from training_suite.sophon_speech import SophonSpeech


RAW_CASES = (
    ("dribbled-punctuation", "en", ((0.0, "I left the porch light on so you can find your way to the corner"),
                                      (0.32, ".")), None, False),
    ("late-clause", "en", ((0.0, "We made it to the bus stop just after the rain and thought we had missed it"),
                              (0.10, " but take another look before we go home.")), 1, False),
    ("terminal-laugh", "en", ((0.0, "Turns out the parcel was mine"), (0.15, ". [laughter]")), None, False),
    ("terminal-sigh", "zh", ((0.0, "那我们明天再来吧"), (0.15, "。[sigh]")), None, False),
    ("intentional-pause", "en", ((0.0, "I thought the door was locked"), (0.25, "…")), None, False),
    ("cancel-after-pcm", "en", ((0.0, "The ferry leaves every morning at half past seven and the next stop is the island"),),
     None, True),
    ("short-reply-after-cancel", "en", ((0.0, "Yes, that's right."),), None, False),
)
CONTINUATION = (
    "<laughter>We actually made it.</laughter>",
    "I thought that bus was gone for good.",
)
CLIENT_CASES = ("client-continuation", "client-cancel", "client-short-after-cancel")


async def raw_replay(url, language, schedule, wait_for_pcm_index, cancel, *,
                     segment_pacing=None, cancel_at_gap_samples=None):
    start = monotonic()
    hits = {"finished_input": None, "cancel_sent": None, "first_pcm": None}
    tx, rx, frames = [], [], []
    heard = asyncio.Event()
    pacing_ready = asyncio.Event()
    async with connect(url, proxy=None, open_timeout=4, close_timeout=2) as ws:
        async def transmit(event):
            await ws.send(json.dumps(event, ensure_ascii=False))
            tx.append({"event": event["type"], "seconds": monotonic() - start})

        async def send():
            start_event = {"type": "start", "lang": language, "voice": f"brand_{language}"}
            if segment_pacing is not None:
                start_event["segment_pacing"] = segment_pacing
            await transmit(start_event)
            if segment_pacing is not None:
                await asyncio.wait_for(pacing_ready.wait(), 5)
            for index, (delay, text) in enumerate(schedule):
                if wait_for_pcm_index == index:
                    await asyncio.wait_for(heard.wait(), 8)
                await asyncio.sleep(delay)
                await transmit({"type": "text", "t": text})
            if not cancel:
                hits["finished_input"] = monotonic() - start
                await transmit({"type": "end"})

        sender = asyncio.create_task(send())
        try:
            async with asyncio.timeout(25):
                while True:
                    frame = await ws.recv()
                    received = monotonic() - start
                    if isinstance(frame, str):
                        completion = json.loads(frame)
                        if completion.get("type") == "segment_pacing.ready":
                            if completion != {"type": "segment_pacing.ready", **(segment_pacing or {})}:
                                raise RuntimeError(f"unexpected segment pacing acknowledgement {completion}")
                            pacing_ready.set()
                            continue
                        if completion.get("type") != "done":
                            raise RuntimeError(f"unexpected worker message {completion}")
                        break
                    if len(frame) % 2:
                        raise RuntimeError("worker returned misaligned PCM")
                    frames.append(frame)
                    rx.append({"seconds": received, "samples": len(frame) // 2})
                    if not heard.is_set() and any(frame):
                        hits["first_pcm"] = received
                        heard.set()
                        if cancel:
                            hits["cancel_sent"] = monotonic() - start
                            await transmit({"type": "cancel"})
                    if (cancel_at_gap_samples is not None and hits["cancel_sent"] is None and heard.is_set()
                            and len(frame) == 2 * cancel_at_gap_samples and not any(frame)):
                        hits["cancel_sent"] = monotonic() - start
                        await transmit({"type": "cancel"})
            await sender
        finally:
            if not sender.done():
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)
    return frames, dict(hits, tx=tx, rx=rx, worker_done=completion, end_seconds=received, started_at=start,
                        submitted_input="".join(text for _, text in schedule))


def client_replay(url, case):
    client = SophonSpeech(url, timeout_s=20, refresh_on_pcm=True)
    cancelled = Event()
    start = monotonic()
    timer = None
    suffix_sent = None
    if case == "client-continuation":
        prefix, suffix = CONTINUATION
        text = f"{prefix} {suffix}"
        response = Future()

        def deliver_suffix():
            nonlocal suffix_sent
            suffix_sent = monotonic() - start
            response.set_result(text)

        timer = Timer(0.35, deliver_suffix)
        timer.start()
        stream = client.continuing_frames(prefix, response, "en", cancelled=cancelled)
    else:
        text = ("The ferry leaves every morning at half past seven and the next stop is the island."
                if case == "client-cancel" else "Yes, that's right.")
        stream = client.frames(text, "en", cancelled=cancelled)
    frames, rx = [], []
    cancel_sent = None
    try:
        for frame in stream:
            if frame is None:
                continue
            frames.append(frame)
            rx.append({"seconds": monotonic() - start, "samples": len(frame) // 2})
            if case == "client-cancel" and cancel_sent is None and any(frame):
                cancel_sent = monotonic() - start
                cancelled.set()
    finally:
        if timer is not None:
            timer.join()
    return frames, {"first_pcm": rx[0]["seconds"] if rx else None, "cancel_sent": cancel_sent,
                    "client_suffix_ready": suffix_sent, "end_seconds": monotonic() - start, "started_at": start,
                    "submitted_input": text, "rx": rx}


def save_case(out, log, name, language, arm, path, frames, receipt, *, expect_cancel=False):
    pcm = b"".join(frames)
    with wave.open(str(out / f"{name}-{arm}.wav"), "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        audio.writeframes(pcm)
    rx = receipt["rx"]
    cancel = receipt.get("cancel_sent")
    receipt.update(case=name, language=language, arm=arm, measured_path=path,
                   samples=len(pcm) // 2, audio_seconds=len(pcm) / 48000,
                   samples_after_cancel=sum(row["samples"] for row in rx if cancel is not None and row["seconds"] > cancel))
    print(json.dumps(receipt, ensure_ascii=False), file=log, flush=True)
    if not pcm:
        raise RuntimeError(f"{name} returned zero PCM")
    if expect_cancel and cancel is None:
        raise RuntimeError(f"{name} did not reach cancellation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--case", choices=(*(case[0] for case in RAW_CASES), *CLIENT_CASES), action="append")
    args = parser.parse_args()
    cases = set(args.case or ())
    with (args.out / f"{args.arm}.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        for name, language, schedule, wait_for_pcm, cancel in RAW_CASES:
            if cases and name not in cases:
                continue
            frames, receipt = asyncio.run(raw_replay(args.url, language, schedule, wait_for_pcm, cancel))
            save_case(args.out, log, name, language, args.arm, "worker-websocket", frames, receipt,
                      expect_cancel=cancel)
        for case in CLIENT_CASES:
            if cases and case not in cases:
                continue
            frames, receipt = client_replay(args.url, case)
            save_case(args.out, log, case, "en", args.arm, "deployed-sophon-speech-client", frames, receipt,
                      expect_cancel=case == "client-cancel")


if __name__ == "__main__":
    main()
