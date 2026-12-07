"""Exercise a local original Talker with fixed wording, cancellation and recovery."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit
import wave

from websockets.sync.client import connect


_RATE = 24_000
_SHORT = "The parcel arrived this morning."
_LONG = ("The parcel arrived this morning. I put it on the hall table so we can open it together after lunch. "
         "The label has a blue stamp and a handwritten note at the bottom.")


def render(url, directory, name, text, *, cancel_on_first=False):
    with connect(url, open_timeout=10) as socket:
        start = monotonic()
        for event in ({"type": "start", "lang": "en"}, {"type": "text", "t": text}, {"type": "end"}):
            socket.send(json.dumps(event))
        chunks = []
        first_pcm_at = None
        cancel_sent = None
        while True:
            frame = socket.recv(timeout=max(0, start + 45 - monotonic()))
            if isinstance(frame, bytes):
                if first_pcm_at is None:
                    first_pcm_at = monotonic()
                    if cancel_on_first:
                        socket.send('{"type":"cancel"}')
                        cancel_sent = monotonic()
                chunks.append(frame)
            else:
                event = json.loads(frame)
                if event.get("type") == "done":
                    completed = monotonic()
                    break
                if event.get("type") == "error":
                    raise RuntimeError(f"original Talker returned an error for {name}")
    pcm = b"".join(chunks)
    if first_pcm_at is None or not any(pcm) or len(pcm) % 2:
        raise ValueError(f"missing or invalid original Talker PCM for {name}")
    wav_path = directory / (name + ".wav")
    with wave.open(str(wav_path), "wb") as recording:
        recording.setparams((1, 2, _RATE, 0, "NONE", "not compressed"))
        recording.writeframes(pcm)
    return {
        "text": text, "requested_voice": None, "first_digital_pcm_ms": (first_pcm_at - start) * 1000,
        "pcm_sha256": sha256(pcm).hexdigest(), "pcm_bytes": len(pcm), "chunks": len(chunks),
        "pcm_bytes_received_after_first_cancel": len(pcm) - len(chunks[0]) if cancel_sent is not None else None,
        "cancel_to_terminal_ms": (completed - cancel_sent) * 1000 if cancel_sent is not None else None,
        "terminal": event,
    }


def probe(origin, output):
    url = urlsplit(origin)
    if url.scheme != "ws" or url.hostname not in ("127.0.0.1", "::1", "localhost") or url.path != "/tts":
        raise ValueError("use a loopback Talker WebSocket")
    output.mkdir(mode=0o700)
    cases = {}
    for name, text, interrupt in (
        ("plain", _SHORT, False), ("emphasis", "The <strong>parcel</strong> arrived this morning.", False),
        ("long", _LONG, False), ("cancelled", _LONG, True), ("recovery", "The next reply is ready.", False),
    ):
        cases[name] = render(origin, output, name, text, cancel_on_first=interrupt)
    result = {
        "scope": "Packaged native speech worker via local WebSocket. Times end at digital PCM or the worker terminal event.",
        "cases": cases, "cancelled_output_shorter_than_control": cases["cancelled"]["pcm_bytes"] < cases["long"]["pcm_bytes"],
    }
    with (output / "result.json").open("x") as report:
        json.dump(result, report, indent=2)
        report.write("\n")
    if not result["cancelled_output_shorter_than_control"]:
        raise ValueError("cancellation did not shorten the long reply")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origin")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(probe(args.origin, args.output), indent=2))


if __name__ == "__main__":
    main()
