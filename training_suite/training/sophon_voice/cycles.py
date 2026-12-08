"""Run reviewed native voice-training segments without a chat session."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
from time import sleep

from training_suite.core.jobs import JobRunner
from training_suite.core.state import StateStore
from training_suite.training.sophon_voice import supervisor


def _command(value):
    entry = supervisor._verify(value["entry"])
    argv = value["argv"]
    if not isinstance(argv, list) or not argv or any(not isinstance(item, str) or not item for item in argv) or str(entry) not in argv:
        raise ValueError("command must include its pinned local entry point")
    return argv


def _run_cycle(settings_path: Path, runner: JobRunner) -> dict:
    settings = supervisor._read(settings_path)
    plan_ref = settings["plan"]
    plan = supervisor._read(supervisor._verify(plan_ref))
    run = supervisor.SegmentSupervisor(Path(settings["run_directory"]))
    _command(settings["trainer"])
    _command(settings["evaluator"])
    cwd = Path(settings["working_directory"]).resolve(strict=True)
    allocation = {
        "gpu_uuids": tuple(settings["gpu_uuids"]), "vram_mib": settings["vram_mib"],
        "elapsed_seconds": settings["segment_seconds"],
    }
    if not run.plan.exists():
        run.initialize(plan)
    if supervisor._read(run.plan) != plan:
        raise ValueError("registered voice-training plan changed")
    launch_pin = run.root / "cycle-input.json"
    identity = {"settings": supervisor.artifact_ref(settings_path)}
    if not launch_pin.exists():
        supervisor._write_once(launch_pin, identity)
    elif supervisor._read(launch_pin) != identity:
        raise ValueError("unattended launch settings changed for this run")
    if type(settings.get("max_segments")) is not int or settings["max_segments"] < 1:
        raise ValueError("set a positive segment budget for this unattended run")
    max_segments = settings["max_segments"]
    delay = max(1, min(int(settings.get("poll_seconds", 30)), 60))

    for index in range(1, max_segments + 1):
        ticket = run._path(index, "admission")
        completion = run._path(index, "completion")
        review = run._path(index, "review")
        if ticket.exists() and not completion.exists():
            job_file = run._path(index, "job")
            if job_file.exists():
                job_id = supervisor._read(job_file)["job_id"]
            else:
                matches = [job for job in runner.store.list_jobs(limit=100)
                           if job["metadata"].get(supervisor.ADMISSION_KEY) == supervisor.artifact_ref(ticket)["sha256"]]
                if len(matches) != 1:
                    raise ValueError(f"segment {index} needs job reconciliation before resume")
                job_id = matches[0]["id"]
                supervisor._write_once(job_file, {"job_id": job_id, "admission": supervisor.artifact_ref(ticket)})
            job = runner.store.get_job(job_id)
            if not job or job["status"] not in ("succeeded", "failed"):
                return {"status": "requires_reconciliation", "segment": index, "job_id": job_id}
        elif not ticket.exists():
            while True:
                snapshot = supervisor.discover()
                if (snapshot.get("inference_hold") or {}).get("active"):
                    sleep(delay)
                    continue
                try:
                    supervisor._capacity(snapshot, allocation["gpu_uuids"], allocation["vram_mib"])
                except supervisor.SegmentRejected:
                    sleep(delay)
                    continue
                ticket, job_id = run.submit(runner, command=_command(settings["trainer"]), cwd=cwd, **allocation)
                print(json.dumps({"status": "submitted", "segment": index, "job_id": job_id}), flush=True)
                break
            while runner.store.get_job(job_id)["status"] not in ("succeeded", "failed"):
                sleep(delay)

        if not completion.exists():
            worker = Path(supervisor._read(ticket)["output"]) / "training.json"
            run.finish(runner, index, job_id, worker_receipt=worker if worker.is_file() else None)
        completed = supervisor._read(completion)
        if not review.exists():
            if completed["status"] == "succeeded":
                evaluation = Path(supervisor._read(ticket)["output"]) / "evaluation.json"
                if not evaluation.exists():
                    subprocess.run([*_command(settings["evaluator"]), "--completion", str(completion), "--output", str(evaluation)],
                                   cwd=cwd, check=True)
                run.review(index, evaluation=evaluation)
            else:
                run.review(index)
        decision = supervisor._read(review)
        print(json.dumps({"status": "reviewed", "segment": index, "passed": decision["passed"],
                          "review": str(review)}), flush=True)
        if not decision["passed"]:
            return {"status": "quality_gate_failed", "segment": index, "review": str(review)}
        measured = supervisor._read(supervisor._verify(decision["evaluation"]))
        if measured.get("converged") is True:
            return {"status": "converged", "segment": index, "review": str(review)}
    return {"status": "segment_budget_reached", "segment": max_segments}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path)
    args = parser.parse_args()
    directory = args.settings.resolve(strict=True).parent
    with (directory / "cycle.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = _run_cycle(args.settings, JobRunner(StateStore(directory / "jobs.sqlite3")))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
