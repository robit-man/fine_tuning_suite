"""Keep a Prism fit's optimizer and final validation in its Observatory ETA."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median
import subprocess
from time import sleep

from training_suite.observatory.client import call, report


def forecast(fit, validation, prior_validation_seconds):
    if fit.get("status") != "running":
        return None
    validation_status = validation.get("status")
    validation_total = validation.get("total") or 0
    validation_done = validation.get("done")
    validating = (validation_status in ("running", "done") and validation_total > 0
                  and validation_done is not None and 0 <= validation_done <= validation_total)
    if not validating and (fit.get("eta_samples", 0) < 5 or fit.get("eta_seconds") is None):
        return None
    optimizer_seconds = 0 if validating else fit["eta_seconds"]
    measured_validation = validating and validation.get("eta_samples", 0) >= 5 and validation.get("eta_seconds") is not None
    if validating and validation_status == "done" and validation_done == validation_total:
        validation_seconds, basis = 0, "completed"
    elif measured_validation:
        validation_seconds, basis = validation["eta_seconds"], "live"
    else:
        validation_fraction = (validation_total - validation_done) / validation_total if validating else 1
        validation_seconds = prior_validation_seconds * validation_fraction
        basis = "previous matched validation"
    return {"optimizer_updates": fit["total"] if validating else fit["done"],
            "optimizer_seconds": round(optimizer_seconds), "validation_seconds": round(validation_seconds),
            "validation_basis": basis}


def validation_reference_seconds(path):
    source = path.read_text()
    try:
        records = [json.loads(source)]
    except json.JSONDecodeError:
        records = [json.loads(line) for line in source.splitlines() if line.strip()]
    values = [record.get("earlier_validation_seconds") for record in records]
    seconds = [value for value in values if type(value) in (int, float) and isfinite(value) and value > 0]
    if not seconds:
        raise ValueError("The prior forecast receipt needs a positive measured validation duration")
    return median(seconds)


def observe(args):
    prior_seconds = validation_reference_seconds(args.validation_reference)
    while not args.fit_exit.is_file():
        try:
            service = subprocess.run(["systemctl", "--user", "show", args.unit, "-p", "ActiveState", "--value"],
                                     capture_output=True, text=True, check=False, timeout=5)
        except subprocess.TimeoutExpired:
            pass
        else:
            if service.stdout.strip() in ("failed", "inactive"):
                return
        state = call("/api/state")
        workflows = state.get("workflows", {})
        fit, validation = workflows.get(args.fit, {}), workflows.get(args.validation, {})
        estimate = forecast(fit, validation, prior_seconds)
        if estimate is not None:
            if estimate["optimizer_updates"] > fit["done"]:
                report(args.fit, status="running", done=estimate["optimizer_updates"],
                       log="The worker entered final validation after the last optimizer update.")
            optimizer_minutes = ceil(estimate["optimizer_seconds"] / 60)
            validation_minutes = ceil(estimate["validation_seconds"] / 60)
            note = (f"About {optimizer_minutes} min of optimizer work at the live rate and {validation_minutes} min of "
                    f"final validation ({estimate['validation_basis']}). Checkpoint sealing and lease release follow.")
            call("/api/stage", {"curriculum": args.curriculum, "stage": args.stage,
                                "remaining_workflow": args.fit, "note": note,
                                "remaining_minutes": max(1, optimizer_minutes + validation_minutes)})
            with args.journal.open("a") as stream:
                stream.write(json.dumps({"observed_utc": datetime.now(timezone.utc).isoformat(),
                                         "fit": args.fit, **estimate}) + "\n")
        sleep(30)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("curriculum", "stage", "fit", "validation", "unit"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("validation-reference", "fit-exit", "journal"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    observe(parser.parse_args())
