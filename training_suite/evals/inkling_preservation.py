"""Replay the published Inkling audio holdout with one durable receipt per clip."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import statistics
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from training_suite.evals.audio_bridge import parse_tagged_audio_evidence, word_error_rate
from training_suite.training.audio_bridge_training import (
    MEDIA_SUFFIX_PROMPT,
    MEDIA_SYSTEM_PROMPT,
    load_audio_bridge_records,
)

MEDIA_INSTRUCTION = MEDIA_SUFFIX_PROMPT.split("<|im_end|>", 1)[0].strip()
PROMPT_SHA256 = hashlib.sha256(
    (MEDIA_SYSTEM_PROMPT + "\0" + MEDIA_INSTRUCTION + "\0reasoning_effort=none").encode()
).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
        partial = Path(file.name)
        try:
            json.dump(value, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def load_frozen_holdout(manifest: Path, published: Path) -> tuple[dict, list[dict]]:
    release = json.loads(published.read_text(encoding="utf-8"))
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if release["manifest_sha256"] != manifest_sha or release["comprehension_prompt_sha256"] != PROMPT_SHA256:
        raise ValueError("holdout manifest or prompt differs from its published receipt")
    rows = release["results"]
    ids = [r["id"] for r in rows]
    if not ids or len(set(ids)) != len(ids) or len(ids) != release["metrics"]["samples"]:
        raise ValueError("published receipt must bind a distinct clip ID for every sample")
    test = {
        r["id"]: r for r in load_audio_bridge_records(manifest)
        if r["split"] == "test"
    }
    if set(ids) != test.keys():
        raise ValueError("the published clip IDs differ from the manifest's test split")
    return release, [test[key] for key in ids]


def _observe(client: httpx.Client, endpoint: str, model: str, clip: bytes, reference: str) -> dict:
    response = client.post(endpoint, json={
        "model": model,
        "messages": [
            {"role": "system", "content": MEDIA_SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": base64.b64encode(clip).decode("ascii")}},
                {"type": "text", "text": MEDIA_INSTRUCTION},
            ]},
        ],
        "reasoning_effort": "none",
        "temperature": 0,
        "repeat_penalty": 1.0,
        "max_tokens": 2048,
        "cache_prompt": False,
    })
    response.raise_for_status()
    content = response.json()["choices"][0]["message"].get("content") or ""
    parsed = parse_tagged_audio_evidence(content)
    hypothesis = parsed["speech_transcript"]
    claim_scope = (
        parsed["audio_observation"] if parsed["valid"]
        else re.sub(r"<speech_transcript>.*?(?:</speech_transcript>|$)", "", content, flags=re.DOTALL | re.IGNORECASE)
    )
    return {
        "reference_transcript": reference,
        "predicted_transcript": hypothesis,
        "tagged_output_valid": parsed["valid"],
        "word_error_rate": word_error_rate(reference, hypothesis),
        "visual_claim": bool(re.search(
            r"<visual_observation|\b(?:see|seen|camera|image|video|visual)\b",
            claim_scope,
            re.IGNORECASE,
        )),
        "raw_content": content,
    }


def summarize(rows: list[dict], published: dict) -> dict:
    speech = [r for r in rows if r["reference_transcript"]]
    negatives = [r for r in rows if not r["reference_transcript"]]
    old_content = {r["id"]: r["raw_content"] for r in published["results"]}
    return {
        "samples": len(rows),
        "speech_samples": len(speech),
        "empty_audio_samples": len(negatives),
        "speech_wer": statistics.mean(r["word_error_rate"] for r in speech) if speech else 0.0,
        "empty_audio_false_transcript_rate": (
            statistics.mean(bool(r["predicted_transcript"]) for r in negatives) if negatives else 0.0
        ),
        "tagged_output_rate": statistics.mean(r["tagged_output_valid"] for r in rows),
        "visual_claims": sum(r["visual_claim"] for r in rows),
        "exact_raw_matches": sum(r["raw_content"] == old_content[r["id"]] for r in rows),
    }


def run_holdout(
    *,
    client: httpx.Client,
    endpoint: str,
    model: str,
    manifest: Path,
    published: Path,
    out: Path,
    limit: int = 0,
) -> dict:
    from fcntl import LOCK_EX, LOCK_NB, flock

    release, records = load_frozen_holdout(manifest, published)
    address = urlsplit(endpoint)
    if address.scheme != "http" or address.hostname not in {"127.0.0.1", "::1", "localhost"}:
        raise ValueError("preservation replay requires a loopback worker")
    if limit < 0:
        raise ValueError("limit must be non-negative")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    identity = {
        "schema": "robit.inkling-preservation-holdout.v1",
        "published_sha256": hashlib.sha256(published.read_bytes()).hexdigest(),
        "manifest_sha256": release["manifest_sha256"], "prompt_sha256": PROMPT_SHA256,
        "projector_sha256": release["combined_projector_sha256"],
        "endpoint": endpoint, "model": model, "sample_count": len(records),
    }
    with (out / "replay.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        identity_path = out / "inputs.json"
        if identity_path.exists():
            if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
                raise ValueError("existing holdout receipts have different frozen inputs")
        else:
            _write_json(identity_path, identity)
        rows = []
        for index, record in enumerate(records[: limit or len(records)], start=1):
            key = record["id"]
            clip = Path(record["audio_path"]).read_bytes()
            clip_sha = hashlib.sha256(clip).hexdigest()
            receipt_path = out / f"clip-{index:04d}.json"
            if receipt_path.is_file():
                row = json.loads(receipt_path.read_text(encoding="utf-8"))
                if row["id"] != key or row["clip_sha256"] != clip_sha:
                    raise ValueError(f"input does not match the saved clip receipt at position {index}")
            else:
                try:
                    observed = _observe(client, endpoint, model, clip, str(record.get("transcript") or ""))
                except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
                    _write_json(out / f"failure-{index:04d}.json", {
                        "id": key, "clip_sha256": clip_sha, "error_type": type(exc).__name__,
                        "status": exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None,
                    })
                    raise
                row = {"id": key, "clip_sha256": clip_sha, **observed}
                _write_json(receipt_path, row)
            rows.append(row)
            if index % 25 == 0:
                print(f"{index}/{len(records)} clip receipts verified", flush=True)
        result = {
            **identity, "complete": len(rows) == len(records),
            "published": release["metrics"], "rerun": summarize(rows, release),
        }
        _write_json(out / "summary.json", result)
        return result


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--endpoint", default="http://127.0.0.1:18795/v1/chat/completions")
    parser.add_argument("--model", default="local-audio-bridge")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--published", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--plan-only", action="store_true")


def run_cli(args: argparse.Namespace) -> None:
    if args.plan_only:
        release, records = load_frozen_holdout(args.manifest, args.published)
        result = {"clips": len(records), "prompt_sha256": PROMPT_SHA256,
                  "manifest_sha256": release["manifest_sha256"]}
    else:
        if args.out is None:
            raise SystemExit("--out is required for live replay")
        with httpx.Client(timeout=180, trust_env=False) as client:
            result = run_holdout(
                client=client, endpoint=args.endpoint, model=args.model,
                manifest=args.manifest, published=args.published, out=args.out, limit=args.limit,
            )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    run_cli(parser.parse_args())
