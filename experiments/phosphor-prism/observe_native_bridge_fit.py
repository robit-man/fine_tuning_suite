"""Forecast native bridge optimizer and periodic validation from their actual clocks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import time


def read_rows(path):
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # The trainer may be appending its last row while we read.
            continue
    return rows


def forecast(root, total, interval):
    progress = read_rows(root / "progress.jsonl")
    if not progress:
        return None
    validations = {int(path.stem.split("-")[-1]): read_rows(path) for path in root.glob("validation-*.jsonl")}
    phases = {step: rows[-1] for step, rows in validations.items() if rows}
    completed_validations = {step: row["elapsed_s"] for step, row in phases.items() if row["done"] == row["total"]}
    # The trainer's elapsed clock begins after initial validation and each
    # optimizer row records its elapsed time before that update's validation.
    adjusted = [(row["step"], row["elapsed_seconds"] - sum(seconds for step, seconds in completed_validations.items()
                                                            if 0 < step < row["step"])) for row in progress[-16:]]
    durations = [(end_t - start_t) / (end - start) for (start, start_t), (end, end_t) in zip(adjusted, adjusted[1:])
                 if end > start and end_t > start_t]
    if not durations:
        return None
    rate = sum(durations) / len(durations)
    validation_rate = median(completed_validations.values()) if completed_validations else 0.0
    done = max(progress[-1]["step"], max(completed_validations, default=0))
    active = max((step for step, row in phases.items() if step and step >= done and row["done"] < row["total"]), default=None)
    remaining_validation = 0.0
    if active is not None:
        done = max(done, active)
        row = phases[active]
        remaining_validation = ((row["total"] - row["done"]) * row["elapsed_s"] / row["done"]
                                if row["done"] else validation_rate)
    checks = set(range(interval, total + 1, interval)) | {total}
    remaining_validation += sum(validation_rate for step in checks if step not in completed_validations and step != active)
    remaining_optimizer = max(0, total - done) * rate
    return {"done": done, "seconds_per_update": rate, "validation_seconds": remaining_validation,
            "optimizer_seconds": remaining_optimizer, "remaining_seconds": remaining_optimizer + remaining_validation,
            "active_validation": active}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--exit-code", type=Path, required=True)
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--curriculum", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--total", type=int, required=True)
    parser.add_argument("--check-interval", type=int, required=True)
    parser.add_argument("--journal", type=Path, required=True)
    args = parser.parse_args()
    if min(args.total, args.check_interval) <= 0:
        raise ValueError("positive optimizer and validation counts are required")
    while not args.exit_code.is_file() and not (args.fit / "training_report.json").is_file():
        value = forecast(args.fit, args.total, args.check_interval)
        if value and value["remaining_seconds"] > 0:
            seconds = max(1, round(value["remaining_seconds"]))
            note = (f"Optimizer {value['done']}/{args.total}, recent {value['seconds_per_update']:.2f}s/update; "
                    f"remaining validation {round(value['validation_seconds'])}s from observed validation clocks.")
            if value["active_validation"] is not None:
                note += f" Validating update {value['active_validation']}."
                subprocess.run([sys.executable, "-m", "training_suite.observatory", "push", args.workflow,
                                "status=running", "unit=updates", f"done={value['done']}", f"total={args.total}"], check=False)
            entry = {"at": time.time(), **value}
            with args.journal.open("a", buffering=1) as stream:
                stream.write(json.dumps(entry) + "\n")
            subprocess.run([sys.executable, "-m", "training_suite.observatory", "stage", args.curriculum, args.stage,
                            f"remaining_minutes={seconds / 60:.8f}", f"measured_remaining_seconds={seconds}",
                            f"remaining_workflow={args.workflow}", f"note={note}"], check=False)
        time.sleep(30)


if __name__ == "__main__":
    main()
