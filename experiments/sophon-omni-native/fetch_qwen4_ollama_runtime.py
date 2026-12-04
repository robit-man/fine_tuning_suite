"""Fetch the pinned stock Ollama runtime in independently verified HTTP ranges."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from stage_qwen4_ollama import ARCHIVE_SHA, OLLAMA_VERSION

ARCHIVE_SIZE = 1_678_084_821
BLOCK_SIZE = 48 * 1024**2
READ_SIZE = 1024**2
URL = f"https://github.com/ollama/ollama/releases/download/v{OLLAMA_VERSION}/ollama-linux-amd64.tar.zst"


def fetch_range(item: tuple[int, int, Path]) -> None:
    start, stop, file = item
    for attempt in range(7):
        offset = file.stat().st_size if file.exists() else 0
        first = start + offset
        if first == stop + 1:
            return
        if first > stop:
            raise ValueError(f"oversized byte-range part at {start}")
        request = Request(URL, headers={"Range": f"bytes={first}-{stop}", "Accept-Encoding": "identity"})
        try:
            with urlopen(request, timeout=25) as response:
                header = f"bytes {first}-{stop}/{ARCHIVE_SIZE}"
                if response.status != 206 or response.headers.get("Content-Range") != header:
                    raise ValueError(f"unexpected upstream Content-Range for bytes {first} to {stop}")
                if response.headers.get("Content-Encoding") not in (None, "identity"):
                    raise ValueError(f"unexpected transfer encoding for bytes {first} to {stop}")
                with file.open("ab") as output:
                    remaining = stop - first + 1
                    while remaining:
                        block = response.read(min(READ_SIZE, remaining))
                        if not block:
                            raise OSError("incomplete body for verified HTTP range")
                        output.write(block)
                        remaining -= len(block)
            print(f"Verified range {start}-{stop}", flush=True)
            return
        except (HTTPError, URLError, OSError) as exc:
            if attempt == 6:
                raise RuntimeError(f"range {start}-{stop}: repeated {type(exc).__name__}") from None
            sleep(min(2**attempt, 10))


def acquire(root: Path, workers: int):
    partial = root / f"ollama-{OLLAMA_VERSION}.tar.zst.partial"
    output = root / f"ollama-{OLLAMA_VERSION}.tar.zst"
    ranges = root / f"ollama-{OLLAMA_VERSION}-ranges"
    ranges.mkdir(mode=0o700, exist_ok=True)
    file_lock = os.open(ranges / "lock", os.O_CREAT | os.O_WRONLY, mode=0o600)
    with os.fdopen(file_lock, "w") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if output.is_file():
            with output.open("rb") as existing:
                if output.stat().st_size != ARCHIVE_SIZE or hashlib.file_digest(existing, "sha256").hexdigest() != ARCHIVE_SHA:
                    raise ValueError("existing stock Ollama runtime archive differs from its pin")
            return output
        original = partial.stat().st_size if partial.is_file() else 0
        if not 0 <= original <= ARCHIVE_SIZE:
            raise ValueError("existing partial length exceeds the exact release asset")
        plan = {"url": URL, "archive_size": ARCHIVE_SIZE, "sha256": ARCHIVE_SHA,
                "existing_prefix_bytes": original, "range_bytes": BLOCK_SIZE}
        plan_file = ranges / "plan.json"
        if plan_file.is_file():
            if json.loads(plan_file.read_text(encoding="utf-8")) != plan:
                raise ValueError("the preserved prefix or range plan changed during a resumable download")
        else:
            plan_file.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

        jobs = [(start, min(start + BLOCK_SIZE, ARCHIVE_SIZE) - 1, ranges / f"{start:010d}.part")
                for start in range(original, ARCHIVE_SIZE, BLOCK_SIZE)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tuple(pool.map(fetch_range, jobs))

        if partial.is_file() and partial.stat().st_size != original:
            raise ValueError("the original partial changed while the range jobs ran")
        for start, stop, file in jobs:
            if file.stat().st_size != stop - start + 1:
                raise ValueError(f"the length of completed byte range {start}-{stop} differs")
        files = ([partial] if original else []) + [file for _, _, file in jobs]
        temporary = output.with_suffix(".assembled")
        digest = hashlib.sha256()
        with temporary.open("wb") as handle:
            for path in files:
                with path.open("rb") as body:
                    while block := body.read(READ_SIZE):
                        digest.update(block)
                        handle.write(block)
        if temporary.stat().st_size != ARCHIVE_SIZE or digest.hexdigest() != ARCHIVE_SHA:
            raise ValueError("assembled Ollama archive did not match the official published checksum")
        temporary.replace(output)
        (ranges / "verified.json").write_text(json.dumps({**plan, "ranges": len(jobs), "archive": str(output)},
                                                        indent=2) + "\n", encoding="utf-8")
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolchain", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("choose between 1 and 8 bounded range workers")
    root = args.toolchain.resolve(strict=True)
    if not root.is_relative_to("/eval"):
        parser.error("the runtime download must stay on /eval")
    print(acquire(root, args.workers), flush=True)


if __name__ == "__main__":
    main()
