"""Inspect pinned MMAU test-mini and replay audio QA against a loopback worker.

Local exact-choice scoring accepts one available letter after trimming and
case normalization. It differs from the upstream word-token evaluator and
does not submit to the leaderboard. Audio is read from the original Parquet
shard and sent byte-for-byte to the explicitly configured local worker.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

import httpx

SPLIT = "test-mini"
DOMAINS = ("music", "sound", "speech")
LETTERS = "ABCDEFGH"
SCORING = "local_exact_choice"
OFFICIAL_EVALUATOR = (
    "https://github.com/Sakshi113/MMAU/blob/110127f54c0dfba3faa5ec9feee4a7e4148679c5/evaluation.py"
)
SYSTEM_PROMPT = "Listen to the supplied audio and select one available answer. Reply with only its letter."
DEFAULT_MAX_TOKENS = 32
GENERATION = {
    "cache_prompt": False,
    "max_tokens": DEFAULT_MAX_TOKENS,
    "reasoning_effort": "none",
    "seed": 42,
    "stream": False,
    "temperature": 0,
}


@dataclass(frozen=True)
class DatasetPin:
    repo: str
    revision: str
    file: str
    sha256: str
    rows: int
    license: str


MMAU_TEST_MINI = DatasetPin(
    repo="gamma-lab-umd/MMAU-test-mini",
    revision="ccd9696c0111ea7060827598f310558df0b71b0a",
    file="test_mini.parquet",
    sha256="54b76f440db843546f9ad49a1518cc22371f63a266f034ba6bd4343b7b6fde86",
    rows=1000,
    license="CC-BY-NC-4.0",
)


@dataclass(frozen=True)
class Sample:
    ordinal: int
    id: str
    domain: str
    question: str
    choices: tuple[str, ...]
    answer: str
    audio_format: str
    audio: bytes = field(repr=False)

    @property
    def letters(self) -> str:
        return LETTERS[:len(self.choices)]


def _audio_format(audio: bytes) -> str:
    if not isinstance(audio, bytes):
        raise ValueError("missing embedded audio")
    if len(audio) >= 44 and audio[:4] == b"RIFF" and audio[8:12] == b"WAVE":
        if int.from_bytes(audio[4:8], "little") + 8 > len(audio):
            raise ValueError("truncated WAV container")
        return "wav"
    if len(audio) >= 10 and (
        audio[:3] == b"ID3" or (audio[0] == 255 and audio[1] & 0xE0 == 0xE0)
    ):
        return "mp3"
    raise ValueError("unsupported embedded audio container")


def _sample(row: dict, ordinal: int) -> Sample:
    attributes = json.loads(row["other_attributes"])
    if not isinstance(attributes, dict) or attributes.get("split") != SPLIT:
        raise ValueError("row does not belong to the test-mini split")
    sample_id = attributes.get("id")
    if not isinstance(sample_id, str) or str(UUID(sample_id)) != sample_id:
        raise ValueError("invalid sample ID")
    domain = attributes.get("task")
    if domain not in DOMAINS:
        raise ValueError("unrecognized MMAU domain")
    question = row["instruction"]
    if not isinstance(question, str) or not question.strip():
        raise ValueError("missing question")
    choices = row["choices"]
    if not isinstance(choices, list) or not 2 <= len(choices) <= len(LETTERS) or any(
        not isinstance(text, str) or not text.startswith(f"({letter}) ") or not text[4:].strip()
        for letter, text in zip(LETTERS, choices)
    ):
        raise ValueError("expected ordered, individually labeled choices")
    if row["answer"] not in choices:
        raise ValueError("answer must match one choice")
    audio = row["context"]["bytes"]
    return Sample(
        ordinal, sample_id, domain, question, tuple(choices),
        LETTERS[choices.index(row["answer"])], _audio_format(audio), audio,
    )


def iter_samples(path: Path, *, pin: DatasetPin = MMAU_TEST_MINI) -> Iterator[Sample]:
    """Verify shard identity and stream rows without loading the full audio corpus."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([
        ("context", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        ("instruction", pa.string()),
        ("choices", pa.list_(pa.string())),
        ("answer", pa.string()),
        ("other_attributes", pa.string()),
    ])
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != pin.sha256:
            raise ValueError("Parquet SHA-256 differs from the pinned shard")
        file.seek(0)
        parquet = pq.ParquetFile(file)
        if parquet.metadata.num_rows != pin.rows or not parquet.schema_arrow.equals(schema):
            raise ValueError("Parquet schema or row count differs from the pinned shard")
        seen: set[str] = set()
        ordinal = 0
        for batch in parquet.iter_batches(batch_size=8):
            for row in batch.to_pylist():
                ordinal += 1
                try:
                    sample = _sample(row, ordinal)
                except (KeyError, TypeError, ValueError) as exc:
                    # Exceptions from JSON/UUID parsing contain details that do
                    # not belong in benchmark logs.
                    detail = str(exc) if type(exc) is ValueError else "invalid field"
                    raise ValueError(f"malformed MMAU row {ordinal}: {detail}") from None
                if sample.id in seen:
                    raise ValueError(f"duplicate sample ID at MMAU row {ordinal}")
                seen.add(sample.id)
                yield sample


def _benchmark(pin: DatasetPin) -> dict:
    return {
        "dataset": asdict(pin),
        "split": SPLIT,
        "scoring": SCORING,
        "official_evaluator": OFFICIAL_EVALUATOR,
    }


def intake(path: Path, *, pin: DatasetPin = MMAU_TEST_MINI) -> dict:
    domains: Counter = Counter()
    formats: Counter = Counter()
    choices: Counter = Counter()
    audio_hashes: set[bytes] = set()
    total_bytes = 0
    max_bytes = 0
    for sample in iter_samples(path, pin=pin):
        domains[sample.domain] += 1
        choices[len(sample.choices)] += 1
        formats[sample.audio_format] += 1
        audio_hashes.add(hashlib.sha256(sample.audio).digest())
        total_bytes += len(sample.audio)
        max_bytes = max(max_bytes, len(sample.audio))
    return {
        "schema": "robit.mmau-mini-intake.v1",
        **_benchmark(pin),
        "rows": sum(domains.values()),
        "domains": dict(domains),
        "choice_counts": dict(choices),
        "audio_formats": dict(formats),
        "audio_unique": len(audio_hashes),
        "audio_total_bytes": total_bytes,
        "audio_max_bytes": max_bytes,
    }


def _prompt(sample: Sample) -> str:
    return "\n".join((sample.question, *sample.choices))


def build_request(sample: Sample, model: str, *, max_tokens: int = DEFAULT_MAX_TOKENS) -> dict:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "input_audio", "input_audio": {
                    "data": base64.b64encode(sample.audio).decode("ascii"), "format": sample.audio_format,
                }},
                {"type": "text", "text": _prompt(sample)},
            ]},
        ],
        **GENERATION,
        "max_tokens": max_tokens,
    }


def score_choice(value: str | None, letters: str) -> str | None:
    if isinstance(value, str) and re.fullmatch(r"[A-Ha-h]", value.strip()):
        choice = value.strip().upper()
        if choice in letters:
            return choice
    return None


def _write_json(path: Path, value: dict) -> None:
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(value, file, sort_keys=True)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _row_identity(sample: Sample, run_sha256: str) -> dict:
    return {
        "run_sha256": run_sha256,
        "ordinal": sample.ordinal,
        "id": sample.id,
        "domain": sample.domain,
        "audio_sha256": hashlib.sha256(sample.audio).hexdigest(),
        "prompt_sha256": hashlib.sha256(_prompt(sample).encode()).hexdigest(),
    }


def _score(sample: Sample, prediction: str | None) -> dict:
    return {"prediction": prediction, "target": sample.answer, "correct": prediction == sample.answer}


def _observe(client: httpx.Client, endpoint: str, model: str, sample: Sample, *, max_tokens: int) -> dict:
    try:
        response = client.post(endpoint, json=build_request(sample, model, max_tokens=max_tokens), follow_redirects=False)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        return {"status": "error", "kind": "http_status", "http_status": exc.response.status_code}
    except httpx.HTTPError:
        return {"status": "error", "kind": "http_transport"}
    try:
        choice = response.json()["choices"][0]["message"]
        if not isinstance(choice, dict):
            raise TypeError("invalid assistant message")
        prediction = score_choice(choice.get("content"), sample.letters)
    except (ValueError, TypeError, KeyError, IndexError):
        return {"status": "error", "kind": "invalid_worker_response"}
    return {"status": "scored", **_score(sample, prediction)}


def _read_saved(path: Path, sample: Sample, fields: dict) -> dict | None:
    if not path.is_file():
        return None
    previous = json.loads(path.read_text(encoding="utf-8"))
    valid = isinstance(previous, dict) and all(previous.get(key) == value for key, value in fields.items())
    if valid and previous.get("status") == "scored":
        candidate = previous.get("prediction")
        expected = _score(sample, score_choice(candidate, sample.letters))
        valid = (
            expected.keys() <= previous.keys()
            and previous["correct"] is expected["correct"]
            and all(previous[key] == value for key, value in expected.items())
        )
    elif valid:
        valid = previous.get("status") == "error" and previous.get("kind") in {
            "http_status", "http_transport", "invalid_worker_response",
        }
    if not valid:
        raise ValueError(f"saved receipt differs from replay inputs at row {sample.ordinal}")
    return previous


def _summarize(counts: Counter) -> dict:
    scored = counts["scored"]
    return {
        "rows": counts["rows"], "scored": scored, "correct": counts["correct"], "invalid": counts["invalid"],
        "accuracy": counts["correct"] / scored if scored else None,
    }


def run_replay(
    *, path: Path, client: httpx.Client, endpoint: str, model: str, model_revision: str, out: Path,
    max_new: int | None = None, max_tokens: int = DEFAULT_MAX_TOKENS, pin: DatasetPin = MMAU_TEST_MINI,
) -> dict:
    """Replay a bounded number of new requests and resume against the same frozen inputs."""
    address = urlsplit(endpoint)
    if (
        address.scheme != "http" or address.hostname not in {"127.0.0.1", "::1", "localhost"}
        or address.username is not None or address.password is not None or address.query or address.fragment
    ):
        raise ValueError("MMAU replay requires an explicit HTTP loopback worker")
    if not model.strip() or not model_revision.strip() or (max_new is not None and max_new < 0):
        raise ValueError("model and model revision must be supplied and max_new must be non-negative")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    identity = {
        "schema": "robit.mmau-mini-replay.v1", **_benchmark(pin), "endpoint": endpoint,
        "model": model, "model_revision": model_revision, "system_prompt": SYSTEM_PROMPT,
        "generation": {**GENERATION, "max_tokens": max_tokens},
    }
    run_sha256 = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = os.open(out / "replay.lock", os.O_CREAT | os.O_WRONLY, mode=0o600)
    with os.fdopen(lock, "w") as file:
        flock(file, LOCK_EX | LOCK_NB)
        identity_path = out / "inputs.json"
        if identity_path.is_file() and json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("existing MMAU receipts have different replay inputs")
        counts = {domain: Counter() for domain in DOMAINS}
        failure = None
        new_requests = 0
        for sample in iter_samples(path, pin=pin):
            if not identity_path.is_file():
                _write_json(identity_path, identity)
            counters = counts[sample.domain]
            counters["rows"] += 1
            fields = _row_identity(sample, run_sha256)
            receipt = out / f"row-{sample.ordinal:04d}.json"
            row = _read_saved(receipt, sample, fields)
            pending = row is None or row["status"] == "error"
            if pending and failure is None and (max_new is None or new_requests < max_new):
                new_requests += 1
                row = {**fields, **_observe(client, endpoint, model, sample, max_tokens=max_tokens)}
                _write_json(receipt, row)
            if row is None:
                continue
            if row["status"] == "error":
                if failure is None:
                    failure = {key: row[key] for key in ("ordinal", "kind", "http_status") if key in row}
            else:
                counters["scored"] += 1
                counters["correct"] += row["correct"]
                counters["invalid"] += row["prediction"] is None
        overall = _summarize(sum(counts.values(), Counter()))
        result = {
            **identity, "run_sha256": run_sha256, "complete": overall["scored"] == pin.rows,
            "overall": overall, "domains": {domain: _summarize(group) for domain, group in counts.items()},
            "failure": failure,
        }
        _write_json(out / "summary.json", result)
        return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Private directory for aggregate and row receipts")
    parser.add_argument("--intake-only", action="store_true")
    parser.add_argument("--endpoint", help="Loopback chat completions URL")
    parser.add_argument("--model", help="Local worker model name")
    parser.add_argument("--model-revision", help="Local model artifact revision recorded in replay inputs")
    parser.add_argument("--max-new", type=int, help="Limit new requests this invocation")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Scored output token cap")
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args(argv)
    try:
        if args.intake_only:
            result = intake(args.parquet)
            args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
            _write_json(args.out / "intake.json", result)
        else:
            if not args.endpoint or not args.model or not args.model_revision:
                parser.error("replay requires --endpoint, --model, and --model-revision")
            with httpx.Client(timeout=args.timeout, trust_env=False) as client:
                result = run_replay(
                    path=args.parquet, client=client, endpoint=args.endpoint, model=args.model,
                    model_revision=args.model_revision, out=args.out, max_new=args.max_new, max_tokens=args.max_tokens,
                )
    except (ImportError, OSError, ValueError) as exc:
        print(json.dumps({"status": "error", "reason": str(exc)}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 1 if result.get("failure") else 0


if __name__ == "__main__":
    raise SystemExit(main())
