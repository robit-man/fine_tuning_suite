"""Run the pinned temperature-zero CPU word audit on independent catalog shards."""

from argparse import ArgumentParser
import os
from pathlib import Path
import re
import subprocess
import sys
from time import sleep

from audit_opening_breath import digest, read_pinned, write_json


PROGRESS = re.compile(r"^Whisper recordings (\d+)/(\d+)$", re.MULTILINE)


def combine(cases, receipts, catalog_pin, model_pin):
    rows, expected = {}, {row["id"]: row["waveform_sha256"] for row in cases}
    fields = ("scope", "device", "gpu", "compute_type", "temperature_fallback", "asr_model_sha256")
    contract = {key: receipts[0][1][key] for key in fields}
    if (contract["device"] != "cpu" or contract["gpu"] is not None or contract["compute_type"] != "int8"
            or contract["temperature_fallback"] is not False or contract["asr_model_sha256"] != model_pin):
        raise ValueError("Every shard must use the same pinned temperature-zero CPU decoder")
    for pin, receipt, identities in receipts:
        if (receipt["catalog_sha256"] != pin or any(receipt[key] != value for key, value in contract.items())
                or [row["id"] for row in receipt["rows"]] != identities):
            raise ValueError("A word receipt changed its shard membership or decoder configuration")
        for row in receipt["rows"]:
            key = row["id"]
            if key in rows or row["input_sha256"] != expected.get(key):
                raise ValueError(f"Duplicate or changed waveform in the word clock: {key}")
            rows[key] = row
    if set(rows) != set(expected):
        raise ValueError("The word receipt must cover every original waveform exactly once")
    return {"scope": contract["scope"], "catalog_sha256": catalog_pin,
            **{key: value for key, value in contract.items() if key != "scope"},
            "rows": [rows[case["id"]] for case in cases]}


def run(catalog_path, catalog_pin, asr, asr_pin, out, workers):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Sharded recognition needs an explicit CPU scope")
    catalog = read_pinned(catalog_path, catalog_pin)
    cases = catalog["cases"]
    if not cases or len({row["id"] for row in cases}) != len(cases) or not 1 <= workers <= 4:
        raise ValueError("Use a complete distinct catalog and one to four CPU workers")
    workers = min(workers, len(cases))
    work = out.with_name(f"{out.stem}-shards")
    work.mkdir(mode=0o700)
    tasks = []
    try:
        for index in range(workers):
            entries = cases[index::workers]
            # The original auditor resolves audio relative to the catalog directory.
            shard = catalog_path.with_name(f".{out.stem}-catalog-{index}.json")
            shard_out, log = (work / f"shard-{index}.{suffix}" for suffix in ("json", "log"))
            if shard.exists():
                raise FileExistsError(shard)
            write_json(shard, {"cases": entries})
            pin = digest(shard)
            with log.open("wb") as stream:
                worker = subprocess.Popen(
                    [sys.executable, "-u", str(Path(__file__).with_name("audit_playback_words.py")),
                     "--catalog", str(shard), "--catalog-sha256", pin, "--asr", str(asr), "--asr-sha256", asr_pin,
                     "--out", str(shard_out), "--temperature-zero", "--progress"], stdout=stream, stderr=stream,
                )
            tasks.append((worker, pin, entries, shard_out, log))
        observed = -1
        while True:
            counts = [PROGRESS.findall(log.read_text(errors="replace")) for _, _, _, _, log in tasks]
            current = sum(int(rows[-1][0]) if rows else 0 for rows in counts)
            if current != observed:
                print(f"Whisper recordings {current}/{len(cases)}", flush=True)
                observed = current
            statuses = [worker.poll() for worker, *_ in tasks]
            if any(code for code in statuses if code is not None):
                raise RuntimeError(f"A CPU word-clock worker failed. See {work}.")
            if all(code is not None for code in statuses):
                break
            sleep(2)
        records = [(pin, read_pinned(receipt, digest(receipt)), [row["id"] for row in entries])
                   for _, pin, entries, receipt, _ in tasks]
        result = combine(cases, records, catalog_pin, asr_pin)
        write_json(out, result)
        if observed != len(cases):
            print(f"Whisper recordings {len(cases)}/{len(cases)}", flush=True)
        write_json(work / "evidence.json", {"catalog_sha256": catalog_pin, "merged_sha256": digest(out),
                                            "shards": {receipt.name: digest(receipt) for _, _, _, receipt, _ in tasks}})
    finally:
        for worker, *_ in tasks:
            if worker.poll() is None:
                worker.terminate()
            worker.wait()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("catalog", "asr", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("catalog-sha256", "asr-sha256"):
        parser.add_argument(f"--{key}", required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.catalog, args.catalog_sha256, args.asr, args.asr_sha256, args.out, args.workers)
