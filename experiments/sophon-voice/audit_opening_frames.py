"""Measure repeated starts across different first words in verified original Talker captures."""

import json
from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import soundfile
from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_talker_codec_alignment import emitted_codes
from safetensors.torch import load_file

from training_suite.sophon_speech import MARKUP


def waveform(path, expected):
    if digest(path) != expected:
        raise ValueError("Changed original PCM")
    signal, rate = soundfile.read(path, frames=24000)
    if rate != 24000 or signal.ndim != 1 or len(signal) < 5 * 3840:
        raise ValueError("Expected at least 800 ms of original mono 24 kHz PCM")
    return signal


def similarities(rows, matrix, *, pcm):
    # A different first word also excludes repeats of the same script.
    if pcm:
        matrix = matrix - matrix.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(matrix, axis=1)
    ok = norm > (1e-5 * np.sqrt(matrix.shape[1]) if pcm else 1e-12)
    eligible = [i for i, flag in enumerate(ok) if flag]
    normalized = matrix / np.maximum(1e-12, norm[:, None])
    gram = normalized @ normalized.T
    scores = [gram[i, j] for i, j in combinations(eligible, 2) if rows[i]["first"] != rows[j]["first"]]
    return {
        "signals": len(eligible),
        "pairs": len(scores),
        "median": float(np.median(scores)) if scores else None,
    }


def describe(rows):
    native = "latent" in rows[0]
    # Reference clips often have quiet lead-in. Compare a second window
    # aligned to energy alone. It is not an estimate of linguistic onset.
    aligned = []
    offsets = []
    for row in rows:
        pcm = row["pcm"]
        power = (pcm[:19200].reshape(-1, 120) ** 2).mean(axis=1)
        crossings = np.flatnonzero(power >= max(1e-5, power.max() * 10 ** (-25 / 10)))
        if len(crossings):
            start = int(crossings[0]) * 120
            if start + 960 <= len(pcm):
                offsets.append(start // 24)
                aligned.append((row, pcm[start : start + 960]))
    windows = []
    for pos in range(5):
        start = emitted_codes(pos) * 960
        samples = np.stack([row["pcm"][start : start + 960] for row in rows])
        stats = {
            "start_ms": start // 24,
            "pcm_40ms": similarities(rows, samples, pcm=True),
            "median_rms_dbfs": float(np.median(10 * np.log10(np.maximum(1e-18, (samples**2).mean(axis=1))))),
        }
        if native:
            frames = np.stack([row["latent"][pos] for row in rows])
            stats["talker_cosine"] = similarities(rows, frames, pcm=False)
            stats["on_initial_token"] = sum(row["cursor"][pos] == 0 for row in rows)
        windows.append(stats)
    return {
        "clips": len(rows),
        "unique_first_words": len({r["first"] for r in rows}),
        "ids": [r["id"] for r in rows],
        "active_40ms": {
            "median_offset_ms": float(np.median(offsets)) if offsets else None,
            "correlation": similarities(
                [pair[0] for pair in aligned], np.stack([pair[1] for pair in aligned]), pcm=True
            )
            if aligned
            else None,
        },
        "windows": windows,
    }


def run(args):
    groups = defaultdict(list)
    identity = None
    hashes = {}
    repeats = []
    for path, source_pin, summary_pin in args.capture:
        directory = Path(path)
        source = read_pinned(directory / "source.json", source_pin)
        cohort = (source["voice_sha256"], source["model"], source["upstream_commit"])
        if identity is not None and cohort != identity:
            raise ValueError("Incompatible voice or engine")
        identity = cohort
        summary = read_pinned(directory / "summary.json", summary_pin)
        if summary["planned"] != len(summary["rows"]) or summary["replay_exact"] != summary["planned"]:
            raise ValueError("Missing native speech")
        for take in summary["rows"]:
            key = take["id"]
            text = take["tagged_text"].strip()
            group = "initial_event" if text.startswith("[") else "marked" if MARKUP.search(text) else "plain"
            target = f"native-{source.get('flow_temperature', 0.0)}-{group}"
            latent = directory / (key + ".safetensors")
            if digest(latent) != take["latent_sha256"]:
                raise ValueError("Changed Talker frames")
            frames = load_file(latent)["frames"].float().numpy()
            cursor = take["text_alignment"]["pre_step_cursors"]
            if (
                frames.shape != (len(cursor), 5120)
                or len(frames) < 5
                or emitted_codes(len(cursor)) * 960 != take["replay_samples"]
                or not np.isfinite(frames).all()
                or not take["native_replay_exact"]
            ):
                raise ValueError("Invalid native frame clock")
            pcm = waveform(directory / (key + ".wav"), take["waveform_sha256"])
            metadata = (target, text, take["latent_sha256"], cursor)
            if take["waveform_sha256"] in hashes:
                original, origin = hashes[take["waveform_sha256"]]
                if origin != metadata:
                    raise ValueError("Repeated waveform with conflicting native evidence")
                repeats.append({"id": key, "same_as": original})
                continue
            hashes[take["waveform_sha256"]] = (key, metadata)
            groups[target].append(
                {
                    "id": key,
                    "first": words(MARKUP.sub("", text))[0],
                    "cursor": cursor,
                    "latent": frames[:5],
                    "pcm": pcm,
                }
            )
        print(f"Checked {len(summary['rows'])} native frame sequences", flush=True)
    labels = args.delivery
    if digest(labels) != args.delivery_sha256:
        raise ValueError("Changed provider annotations")
    for line in labels.read_text().splitlines():
        row = json.loads(line)
        if row["sha256"] in hashes or row["split"] != "train":
            raise ValueError("Duplicate or held-out reference audio")
        hashes[row["sha256"]] = (row["id"], None)
        groups["provider-" + row["speaker"]].append(
            {
                "id": row["id"],
                "first": words(row["text"])[0],
                "pcm": waveform(labels.parent / row["file"], row["sha256"]),
            }
        )
    write_json(
        args.out,
        {
            "measurement": "Median across pairs with different first words. PCM correlation at nominal frame starts. "
            "Native frame cosine uses the complete 5120-vector. No decoder delay correction or causal inference.",
            "captures": args.capture,
            "duplicates": repeats,
            "identity": identity,
            "delivery_sha256": args.delivery_sha256,
            "groups": {name: describe(rows) for name, rows in groups.items()},
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--capture", nargs=3, action="append", required=True)
    cli.add_argument("--delivery", type=Path, required=True)
    cli.add_argument("--delivery-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
