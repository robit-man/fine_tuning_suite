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


def phase_eta(workflow):
    """Estimate only from progress recorded within the active optimizer or validation phase."""
    if "history" not in workflow:
        return workflow.get("eta_seconds") if workflow.get("eta_samples", 0) >= 5 else None
    samples = [(when, done) for when, done in workflow["history"]
               if done > 0 and when >= workflow.get("rate_since", 0)]
    if len(samples) < 6:
        return None
    first_time, first_done = samples[0]
    last_time, last_done = samples[-1]
    if last_done <= first_done or last_time <= first_time:
        return None
    return max(0, workflow["total"] - last_done) * (last_time - first_time) / (last_done - first_done)


def forecast(fit, validation, prior_validation_seconds, optimizer_reference=None):
    if fit.get("status") != "running":
        return None
    validation_status = validation.get("status")
    validation_total = validation.get("total") or 0
    validation_done = validation.get("done")
    validating = (validation_status in ("running", "done") and validation_total > 0
                  and validation_done is not None and 0 <= validation_done <= validation_total)
    optimizer_seconds = 0 if validating else phase_eta(fit)
    if optimizer_seconds is None:
        return None
    active_validation_eta = phase_eta(validation) if validating else None
    if validating and validation_status == "done" and validation_done == validation_total:
        validation_seconds, basis = 0, "completed"
    elif active_validation_eta is not None:
        validation_seconds, basis = active_validation_eta, "live"
    else:
        validation_fraction = (validation_total - validation_done) / validation_total if validating else 1
        validation_seconds = prior_validation_seconds * validation_fraction
        basis = "previous matched validation"
    estimate = {"optimizer_updates": fit["total"] if validating else fit["done"],
                "optimizer_seconds": round(optimizer_seconds), "validation_seconds": round(validation_seconds),
                "validation_basis": basis}
    if optimizer_reference is not None and not validating:
        seconds_per_update, cycle_updates = optimizer_reference
        prior = round((fit["total"] - fit["done"]) * seconds_per_update)
        if fit["done"] < cycle_updates and prior > optimizer_seconds:
            estimate["optimizer_seconds"] = prior
            estimate["optimizer_basis"] = f"previous matched pace until one {cycle_updates}-update replay cycle completes"
    return estimate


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


def remaining_times(estimate):
    optimizer = estimate["optimizer_seconds"]
    validation = estimate["validation_seconds"]
    measured = 0 if "optimizer_basis" in estimate else optimizer
    if estimate["validation_basis"] == "live":
        measured += validation
    return max(60, optimizer + validation) / 60, measured


def observe(args):
    prior_seconds = validation_reference_seconds(args.validation_reference)
    optimizer_reference = ((args.optimizer_seconds_per_update, args.optimizer_cycle_updates)
                           if args.optimizer_cycle_updates else None)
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
        estimate = forecast(fit, validation, prior_seconds, optimizer_reference)
        if estimate is not None:
            if estimate["optimizer_updates"] > fit["done"]:
                report(args.fit, status="running", done=estimate["optimizer_updates"],
                       log="The worker entered final validation after the last optimizer update.")
            optimizer_minutes = ceil(estimate["optimizer_seconds"] / 60)
            validation_minutes = ceil(estimate["validation_seconds"] / 60)
            optimizer_basis = estimate.get("optimizer_basis", "live pace")
            note = (f"About {optimizer_minutes} min of optimizer work ({optimizer_basis}) and {validation_minutes} min of "
                    f"final validation ({estimate['validation_basis']}). Checkpoint sealing and lease release follow.")
            remaining_minutes, measured_remaining_seconds = remaining_times(estimate)
            call("/api/stage", {"curriculum": args.curriculum, "stage": args.stage,
                                "remaining_workflow": args.fit, "note": note,
                                "remaining_minutes": remaining_minutes,
                                "measured_remaining_seconds": measured_remaining_seconds})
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
    parser.add_argument("--optimizer-seconds-per-update", type=float)
    parser.add_argument("--optimizer-cycle-updates", type=int)
    args = parser.parse_args()
    if args.optimizer_seconds_per_update is not None or args.optimizer_cycle_updates is not None:
        if (args.optimizer_seconds_per_update is None or not isfinite(args.optimizer_seconds_per_update)
                or args.optimizer_seconds_per_update <= 0 or not args.optimizer_cycle_updates
                or args.optimizer_cycle_updates <= 0):
            parser.error("an optimizer reference requires a positive seconds per update and cycle length")
    observe(args)
