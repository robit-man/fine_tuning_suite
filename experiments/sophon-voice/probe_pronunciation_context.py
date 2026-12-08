"""Compare native pronunciation with equal words and different Talker boundaries."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit
import wave

from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeech


ARMS = ("stock", "emphasis", "split")
GAP_MS = 120


def conditions(case):
    parts = case["parts"]
    word = case["focus"]
    if len(parts) != 2 or sum(part.split().count(word) for part in parts) != 1:
        raise ValueError(f"expected two clauses and one exact focus word: {case['id']}")
    text = " ".join(parts)
    marked = text.replace(f" {word} ", f" <strong>{word}</strong> ", 1)
    if marked == text:
        raise ValueError(f"place the focus word inside a sentence: {case['id']}")
    return {"stock": [text], "emphasis": [marked], "split": parts}


def render(worker, parts):
    signals, first_audible = [], None
    start = monotonic()
    for part in parts:
        received = []
        for frame in worker.frames(part, "en"):
            if first_audible is None and any(frame):
                first_audible = (monotonic() - start) * 1000
            received.append(frame)
        pcm = b"".join(received)
        if not pcm or len(pcm) % 2 or not any(pcm):
            raise ValueError(f"missing original Talker audio for {part!r}")
        signals.append(pcm)
    return bytes(SAMPLE_RATE * GAP_MS // 1000 * 2).join(signals), first_audible, [len(signal) // 2 for signal in signals]


def probe(panel, worker_url, out):
    url = urlsplit(worker_url)
    if (url.scheme != "ws" or url.hostname not in {"127.0.0.1", "::1", "localhost"} or url.path != "/tts"
            or url.query or url.fragment or url.username is not None):
        raise ValueError("use a loopback original Talker WebSocket")
    registered = json.loads(panel.read_text(encoding="utf-8"))["cases"]
    ids = [case["id"] for case in registered]
    if not ids or len(ids) != len(set(ids)) or any(not name.replace("-", "").isalnum() for name in ids):
        raise ValueError("expected distinct portable case identities")
    prepared = [(case, conditions(case)) for case in registered]
    out.mkdir(mode=0o700)
    worker = SophonSpeech(worker_url, timeout_s=25, refresh_on_pcm=True)
    render(worker, ("The kettle is by the window.",))
    rows = []
    with (out / "captures.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        for index, (case, parts) in enumerate(prepared):
            # Rotate the first arm across cases while the same Talker is resident.
            rotation = index % len(ARMS)
            reference = parts["stock"][0]
            for arm in (*ARMS[rotation:], *ARMS[:rotation]):
                pcm, first_pcm, part_samples = render(worker, parts[arm])
                identifier = f"{case['id']}-{arm}"
                path = out / f"{identifier}.wav"
                with wave.open(str(path), "wb") as audio:
                    audio.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                    audio.writeframes(pcm)
                row = {"id": identifier, "group": case["id"], "arm": arm, "focus": case["focus"],
                       "text": reference, "inputs": parts[arm], "input_audio_gap_ms": GAP_MS if len(part_samples) > 1 else 0,
                       "file": path.name, "waveform_sha256": sha256(path.read_bytes()).hexdigest(),
                       "samples": len(pcm) // 2, "part_samples": part_samples, "first_digital_pcm_ms": first_pcm,
                       "max_arrival_gap_ms": None, "language": "en"}
                rows.append(row)
                print(json.dumps(row), file=log, flush=True)
    (out / "whisper-catalog.json").write_text(json.dumps({"cases": rows}, indent=2) + "\n", encoding="utf-8")
    ctc = [{"parent": row["id"], "annotation": row["text"], "review_stratum": row["focus"],
            "speaker": "baked-three-recording-voice", "playback": {"file": row["file"], "sha256": row["waveform_sha256"]}}
           for row in rows]
    (out / "ctc-catalog.json").write_text(json.dumps({"review": ctc}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("worker_url")
    parser.add_argument("out", type=Path)
    probe(**vars(parser.parse_args()))
