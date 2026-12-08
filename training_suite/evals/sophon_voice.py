"""Matched native speech captures and blinded listening for decoder comparisons."""

from __future__ import annotations

import csv
from html import escape
import json
from pathlib import Path
from random import Random
from statistics import median, quantiles
from time import perf_counter
import wave

from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeech, SophonSpeechError
from training_suite.training.sophon_voice.audit import sha256


def _write_wav(path, pcm):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        stream.writeframes(pcm)


def capture_worker(worker_url: str, panel: list, output: Path, arm: str) -> None:
    """Capture one scoped worker. Its serving receipt specifies the decoder settings."""
    output.mkdir(mode=0o700)
    worker = SophonSpeech(worker_url)
    with (output / "renders.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        for identifier, language, text in panel:
            start = perf_counter()
            first_pcm, previous = None, None
            intervals = []
            data = bytearray()
            row = {"id": identifier, "lang": language, "arm": arm}
            try:
                for pcm in worker.frames(text, language):
                    now = perf_counter()
                    if first_pcm is None and any(pcm):
                        first_pcm = now
                    if previous is not None:
                        intervals.append((now - previous) * 1000)
                    previous = now
                    data.extend(pcm)
                if first_pcm is None or len(data) % 2:
                    raise ValueError("worker produced missing or invalid original PCM")
                path = output / f"{identifier}.wav"
                _write_wav(path, data)
                audio_seconds = len(data) / (2 * SAMPLE_RATE)
                wall_s = perf_counter() - start
                row.update(ttfa_ms=(first_pcm - start) * 1000, wall_s=wall_s, audio_s=audio_seconds,
                           xrt=wall_s / audio_seconds, chunks=len(intervals) + 1,
                           max_inter_chunk_ms=max(intervals, default=0), wav_sha256=sha256(path))
            except (OSError, ValueError, SophonSpeechError) as error:
                row.update(error=type(error).__name__)
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def read_captures(path: Path) -> dict:
    rows = {}
    with (path / "renders.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            identifier = row["id"]
            if not identifier or not all(char.isalnum() or char == "-" for char in identifier) or identifier in rows:
                raise ValueError("invalid or repeated speech capture identifier")
            if "error" not in row and sha256(path / f"{identifier}.wav") != row["wav_sha256"]:
                raise ValueError(f"speech capture digest changed for {identifier}")
            rows[identifier] = row
    return rows


def _timing(rows) -> dict:
    completed = [row for row in rows if "error" not in row]
    stats = {"attempted": len(rows), "completed": len(completed)}
    if completed:
        for name in ("ttfa_ms", "xrt", "max_inter_chunk_ms"):
            values = [row[name] for row in completed]
            stats[name] = {"p50": median(values), "p95": quantiles(values, n=100, method="inclusive")[94]
                           if len(values) > 1 else values[0]}
    return stats


def _level_match(left, right, out_a, out_b):
    import numpy as np

    def samples(path):
        with wave.open(str(path), "rb") as stream:
            if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, SAMPLE_RATE):
                raise ValueError("listening packet expects the native original 24 kHz WAV")
            pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32)
        peak = float(np.abs(pcm).max(initial=0))
        active = pcm[np.abs(pcm) > max(peak * 0.01, 1)]
        if not len(active):
            raise ValueError("silent audio cannot be level-matched for a blind rating")
        rms = float(np.square(active).mean() ** 0.5)
        return pcm, peak, rms

    inputs = [samples(path) for path in (left, right)]
    target = min(2500, *(rms * 30_000 / peak for _, peak, rms in inputs))
    for destination, (pcm, _, rms) in zip((out_a, out_b), inputs, strict=True):
        _write_wav(destination, np.rint(pcm * target / rms).astype("<i2").tobytes())


def build_listening_packet(reference: Path, candidate: Path, panel: list, output: Path, seed: int) -> dict:
    before, after = read_captures(reference), read_captures(candidate)
    identifiers = {row[0] for row in panel}
    if set(before) != identifiers or set(after) != identifiers:
        raise ValueError("both listening arms must account for every frozen case")
    output.mkdir(mode=0o700)
    rng = Random(seed)
    order = list(panel)
    rng.shuffle(order)
    key, sections, missing = [], [], []
    with (output / "ratings.csv").open("x", encoding="utf-8", newline="") as stream:
        ratings = csv.writer(stream)
        ratings.writerow(["pair", "preferred_a_b_tie", "a_naturalness_1_5", "b_naturalness_1_5",
                          "a_delivery_1_5", "b_delivery_1_5", "audible_errors"])
        for identifier, language, text in order:
            if "error" in before[identifier] or "error" in after[identifier]:
                missing.append(identifier)
                continue
            pair = len(key) + 1
            arms = [reference, candidate]
            rng.shuffle(arms)
            a, b = [output / f"pair-{pair:03d}-{letter}.wav" for letter in ("A", "B")]
            _level_match(*(arm / f"{identifier}.wav" for arm in arms), a, b)
            key.append({"pair": pair, "case": identifier, "A": "reference" if arms[0] == reference else "candidate",
                        "B": "reference" if arms[1] == reference else "candidate"})
            ratings.writerow([pair, "", "", "", "", "", ""])
            sections.append(f'<section><h2>Pair {pair}</h2><p lang="{language}">{escape(text)}</p>'
                            f'<label>A <audio controls preload="none" src="{a.name}"></audio></label>'
                            f'<label>B <audio controls preload="none" src="{b.name}"></audio></label></section>')
    (output / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Sophon listening comparison</title>'
        '<style>body{font:1rem system-ui;max-width:48rem;margin:2rem auto;padding:0 1rem}'
        'section{border-top:1px solid #8884;padding:1rem 0}label{display:flex;align-items:center;gap:.5rem;margin:.4rem 0}'
        '</style><h1>Sophon listening comparison</h1><p>Compare each pair. Record naturalness, delivery, and any '
        'words, pauses or sounds that seem wrong. Ties are allowed.</p><p><a href="ratings.csv" download>Ratings worksheet</a></p>'
        + "".join(sections) + "</html>\n", encoding="utf-8",
    )
    (output / "review-key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    report = {"scope": "Direct Talker worker request to first nonzero client PCM, virtual component capture",
              "reference": _timing(list(before.values())), "candidate": _timing(list(after.values())),
              "listen_pairs": len(key), "missing_pairs": missing, "human_ratings": 0}
    (output / "timing.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
