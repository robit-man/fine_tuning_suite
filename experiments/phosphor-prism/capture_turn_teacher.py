"""Capture the stock Sophon acoustic turn-question distributions on rendered speech."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import time
import wave
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from scipy.signal import resample_poly

CLASSES = ("finished", "unfinished", "backchannel", "thinking")
STOCK_OPTIONS = (("A", "backchannel", "just a backchannel, not taking the turn"),
                 ("B", "unfinished", "not finished, still talking"),
                 ("C", "finished", "finished, the assistant can reply"),
                 ("D", "thinking", "hesitating or asking to wait"))
SAMPLES_PER_SECOND = 16000


def audio_prefix(path, sha256):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"waveform identity mismatch for {path}")
    with wave.open(io.BytesIO(data), "rb") as source:
        rate = source.getframerate()
        if source.getnchannels() != 1 or source.getsampwidth() != 2 or rate not in (16000, 24000):
            raise ValueError("expected a 16 or 24 kHz mono PCM16 waveform")
        pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if not pcm.size:
        raise ValueError("turn waveform has no samples")
    return resample_poly(pcm, 2, 3) if rate == 24000 else pcm


def question(assistant_tail):
    prefix = f'The assistant had just said: "{assistant_tail}"\n\n' if assistant_tail else ""
    options = "\n".join(f"{letter}. {description}" for letter, _, description in STOCK_OPTIONS)
    return (prefix + "The user said: <|audio|>\n\nQuestion: Has the user finished speaking?\n\n"
            f"Options:\n{options}\n\nAnswer with only the letter of the correct option.")


def classify(client, model, audio, assistant_tail, backend):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as target:
        target.setparams((1, 2, SAMPLES_PER_SECOND, 0, "NONE", ""))
        target.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    prompt = question(assistant_tail)
    if backend == "llama":
        # Let the llama.cpp media parser add its own acoustic placeholder.
        prompt = prompt.replace(" <|audio|>", "")
    body = {
        "model": model, "max_tokens": 1, "temperature": 0,
        "logprobs": True, "top_logprobs": 20,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "input_audio", "input_audio": {"data": base64.b64encode(buffer.getvalue()).decode(),
                                                   "format": "wav"}},
        ]}],
    }
    if backend == "stock":
        body.update(modalities=["text"], sampling_params_list=[{"temperature": 0, "max_tokens": 1, "logprobs": 20}])
    response = client.post("/v1/chat/completions", json=body)
    response.raise_for_status()
    choice = response.json()["choices"][0]
    first = choice["logprobs"]["content"][0]
    observed = {}
    for option in first["top_logprobs"]:
        key = option["token"].strip()
        logprob = option["logprob"]
        if math.isfinite(logprob):
            observed[key] = max(logprob, observed.get(key, -math.inf))
    values = {label: observed.get(letter, -math.inf) for letter, label, _ in STOCK_OPTIONS}
    largest = max(values.values())
    if largest == -math.inf:
        raise ValueError("none of the stock choices appeared in the reported log probabilities")
    weights = {label: math.exp(value - largest) for label, value in values.items()}
    mass = sum(weights.values())
    return ({label: value / mass for label, value in weights.items()},
            {label: value for label, value in values.items() if math.isfinite(value)}, first["token"])


def main():
    import httpx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--backend", choices=("stock", "llama"), default="stock")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--eval", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    origin = urlsplit(args.url)
    if origin.scheme != "http" or origin.hostname not in {"127.0.0.1", "::1"}:
        parser.error("the stock teacher endpoint must be loopback HTTP")
    args.out.mkdir(mode=0o700)
    report = {}
    with httpx.Client(base_url=args.url, timeout=20, trust_env=False) as client:
        response = client.get("/v1/models")
        response.raise_for_status()
        model = response.json()["data"][0]["id"]
        manifests = (args.train, args.eval) if args.train else (args.eval,)
        for manifest in manifests:
            rows = [json.loads(line) for line in manifest.read_text().splitlines()]
            split, = {row["split"] for row in rows}
            scores = Counter()
            with (args.out / f"{split}.jsonl").open("x") as output:
                for row in rows:
                    pcm = audio_prefix(manifest.parent / row["file"], row["waveform_sha256"])
                    for wait_ms in (200, 500):
                        padded = np.pad(pcm, (0, wait_ms * SAMPLES_PER_SECOND // 1000))
                        started = time.monotonic()
                        entry = {"group": row["group"], "file": row["file"], "label": row["label"],
                                 "waveform_sha256": row["waveform_sha256"], "added_silence_ms": wait_ms}
                        scores["total"] += 1
                        try:
                            distribution, logprobs, token = classify(client, model, padded, row["assistant_tail"],
                                                                    args.backend)
                            entry.update(probabilities=distribution, choice_logprobs=logprobs, output_token=token)
                            scores["captured"] += 1
                            scores["correct"] += max(distribution, key=distribution.get) == row["label"]
                        except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
                            entry["failure"] = f"{type(exc).__name__}: {exc}"
                            scores["failed"] += 1
                        entry["wall_ms"] = round((time.monotonic() - started) * 1000, 3)
                        output.write(json.dumps(entry) + "\n")
                        output.flush()
            report[split] = dict(scores)
    (args.out / "summary.json").write_text(json.dumps({"backend": args.backend, "model": model, "splits": report},
                                                     indent=2) + "\n")


if __name__ == "__main__":
    main()
