"""Request timestamped event proposals for original ElevenLabs synthetic training audio."""

import argparse
import io
import json
import math
from pathlib import Path
from urllib.request import build_opener
import wave

import requests
from audit_opening_breath import digest, read_pinned, write_json
from capture_eleven_reference import NoRedirect
from capture_eleven_texture_corpus import subscription


RATE = 24000
GAP = int(1.25 * RATE)
MODEL = "scribe_v2"
URL = "https://api.elevenlabs.io/v1/speech-to-text"


def join(root, rows):
    output = io.BytesIO()
    intervals = []
    offset = 0
    with wave.open(output, "wb") as destination:
        destination.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        for row in rows:
            path = (root / row["file"]).resolve(strict=True)
            if (
                not path.is_relative_to(root.resolve())
                or digest(path) != row["sha256"]
                or row["split"] != "train"
                or not row["synthetic"]
            ):
                raise ValueError(
                    "Expected only registered original synthetic training data"
                )
            with wave.open(str(path), "rb") as source:
                count = source.getnframes()
                if source.getparams()[:4] != (1, 2, RATE, row["samples"]):
                    raise ValueError("Unexpected WAV format")
                destination.writeframes(source.readframes(count))
            intervals.append(
                dict(
                    id=row["id"], sha256=row["sha256"], start=offset, end=offset + count
                )
            )
            destination.writeframes(bytes(GAP * 2))
            offset += count + GAP
    return output.getvalue(), intervals, offset


def label_intervals(words, intervals):
    labels = {span["id"]: [] for span in intervals}
    boundary = []
    for word in words:
        if word["type"] not in {"word", "audio_event"}:
            continue
        start, end = word.get("start"), word.get("end")
        if start is None or end is None or not 0 <= start < end:
            boundary.append(word)
            continue
        a, b = round(start * RATE), round(end * RATE)
        for span in intervals:
            if span["start"] <= a < b <= span["end"]:
                labels[span["id"]].append(
                    dict(
                        type=word["type"],
                        text=word["text"],
                        start_sample=a - span["start"],
                        end_sample=b - span["start"],
                        logprob=word.get("logprob"),
                    )
                )
                break
        else:
            boundary.append(word)
    return labels, boundary


def run(args):
    corpus = read_pinned(args.root / "corpus.json", args.corpus_sha256)
    plan = read_pinned(args.root / "request-plan.json", corpus["request_plan_sha256"])
    rows = corpus["captures"]
    if (
        plan["provider"] != "ElevenLabs"
        or len(rows) != len({r["id"] for r in rows})
        or not rows
    ):
        raise ValueError("Expected a nonempty ElevenLabs corpus")
    args.out.mkdir(mode=0o700, exist_ok=True)
    key = args.api_key_file.read_text().strip()
    batches = [rows[i : i + 12] for i in range(0, len(rows), 12)]
    max_samples = int(RATE * args.max_seconds)
    if sum(row["samples"] + GAP for row in rows) > max_samples:
        raise ValueError("Transcription exceeds the registered audio budget")
    labels = []
    stopped = None
    for index, batch in enumerate(batches, 1):
        pcm, intervals, samples = join(args.root, batch)
        dest = args.out / f"batch-{index:02d}.json"
        if dest.exists():
            receipt = json.loads(dest.read_bytes())
            if receipt["model"] != MODEL or receipt["intervals"] != intervals:
                raise ValueError(
                    "Cannot reuse event proposals on different source audio"
                )
        else:
            started = dest.with_suffix(".submitted")
            allowance = subscription(build_opener(NoRedirect()), key)
            # Reserve at least one credit per second plus a margin. Never
            # submit another batch against an unknown or insufficient allowance.
            if allowance["remaining"] < math.ceil(samples / RATE) + 5:
                print(
                    f"Stopped before batch {index}: allowance {allowance['remaining']}",
                    flush=True,
                )
                stopped = "allowance"
                break
            write_json(
                started, dict(model=MODEL, intervals=intervals, allowance=allowance)
            )
            response = requests.post(
                URL,
                headers={"xi-api-key": key},
                data=dict(
                    model_id=MODEL,
                    language_code="en",
                    tag_audio_events="true",
                    timestamps_granularity="word",
                ),
                files={"file": ("synthetic.wav", pcm, "audio/wav")},
                timeout=90,
                allow_redirects=False,
            )
            if response.status_code != 200:
                write_json(
                    dest.with_suffix(".failed"), {"status": response.status_code}
                )
                stopped = f"http_{response.status_code}"
                break
            receipt = dict(model=MODEL, intervals=intervals, response=response.json())
            write_json(dest, receipt)
        matched, boundary = label_intervals(receipt["response"]["words"], intervals)
        event_file = dest.with_suffix(".labels.json")
        if not event_file.exists():
            write_json(
                event_file, dict(model=MODEL, labels=matched, unassigned=boundary)
            )
        labels.extend(
            dict(id=row["id"], sha256=row["sha256"], proposals=matched[row["id"]])
            for row in batch
        )
        print(f"{len(labels)}/{len(rows)} event proposals", flush=True)
    write_json(
        args.out / "labels.json",
        dict(
            model=MODEL,
            corpus_sha256=args.corpus_sha256,
            rows=labels,
            registered=len(rows),
            stopped=stopped,
        ),
    )
    return int(stopped is not None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--corpus-sha256", required=True)
    parser.add_argument("--api-key-file", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-seconds", required=True, type=float)
    raise SystemExit(run(parser.parse_args()))
