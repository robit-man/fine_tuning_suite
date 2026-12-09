"""Durable admission, checkpoint, and review receipts for native voice training."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from training_suite.core.jobs import GpuLeaseSpec, JobRunner

HOUR = 3600
PILOT_GPU_SECONDS = 72 * HOUR
SEGMENT_SECONDS = 100 * HOUR
CHECKPOINT_SECONDS = 30 * 60
SCHEMA = "robit.sophon-voice-supervision.v1"
BROKER_SCHEMA = "io.ollama-unify.gpu-negotiator.discovery.v1"
INPUTS = frozenset({"model", "dataset", "targets", "evaluation", "recipe", "preflight"})
PREFLIGHT_GATES = frozenset({"native_forward", "target_reconstruction", "stock_baseline", "dataset_admission"})
CHECKPOINT_FILES = frozenset({"weights", "trainer_state"})
CHECKPOINT_STATE = frozenset({"optimizer", "scheduler", "rng", "sampler"})
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
RUN_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
SHA256 = re.compile(r"[0-9a-f]{64}")
ADMISSION_KEY = "sophon_voice_admission_sha256"
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")


class SegmentRejected(ValueError):
    """The next segment has a missing, failed, or inconsistent prerequisite."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SegmentRejected(message)


def _count(value: Any, name: str, *, minimum: int = 0) -> int:
    _require(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")
    return value


def _read(path: Path) -> dict:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SegmentRejected(f"cannot read receipt {path}") from exc
    _require(isinstance(result, dict), f"receipt must be an object: {path}")
    return result


def _write_once(path: Path, value: dict) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=".receipt-", delete=False, mode="w", encoding="utf-8") as temp:
        temporary = Path(temp.name)
        try:
            json.dump(value, temp, sort_keys=True, indent=2, allow_nan=False)
            temp.write("\n")
            temp.flush()
            os.fsync(temp.fileno())
            os.link(temporary, path)
            fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            temporary.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise SegmentRejected(f"cannot verify artifact {path}") from exc


def artifact_ref(path: Path) -> dict[str, str]:
    """Build a content pin for an existing file, with a canonical local path."""
    path = path.resolve()
    _require(path.is_file(), f"artifact is not a file: {path}")
    return {"path": str(path), "sha256": _sha256(path)}


def _verify(reference: Any, *, within: Path | None = None) -> Path:
    _require(isinstance(reference, dict) and set(reference) == {"path", "sha256"}, "artifact needs a path and SHA-256")
    name, expected = reference["path"], reference["sha256"]
    _require(isinstance(name, str) and isinstance(expected, str) and bool(SHA256.fullmatch(expected)),
             "invalid artifact pin")
    path = Path(name)
    _require(path.is_absolute(), "artifact paths must be absolute")
    path = path.resolve()
    _require(within is None or path.is_relative_to(within), f"artifact outside segment directory: {path}")
    _require(_sha256(path) == expected, f"artifact SHA-256 mismatch: {path}")
    return path


def _evidence(report: dict, required_gates: set[str] | frozenset[str]) -> bool:
    gates = report.get("gates")
    _require(isinstance(gates, dict) and required_gates.issubset(gates)
             and all(type(value) is bool for value in gates.values()), "missing or invalid evidence gate results")
    refs = report.get("evidence")
    _require(isinstance(refs, list) and bool(refs), "gate results need measured evidence")
    for ref in refs:
        _verify(ref)
    return all(gates.values())


def _evaluate_checkpoint(reference: dict, plan: dict, checkpoint: dict) -> bool:
    report = _read(_verify(reference))
    _require(report.get("kind") == "evaluation" and report.get("checkpoint") == checkpoint
             and report.get("evaluation_manifest_sha256") == plan["inputs"]["evaluation"]["sha256"],
             "evaluation used a different checkpoint or held-out manifest")
    return _evidence(report, set(plan["quality_gates"]))


def _validate_plan(plan: dict) -> dict | None:
    _require(plan.get("schema") == SCHEMA, "unknown voice supervision schema")
    run_id = plan.get("run_id")
    _require(isinstance(run_id, str) and bool(RUN_ID.fullmatch(run_id)), "invalid run_id")
    phase = plan.get("phase")
    _require(phase in ("pilot", "long"), "phase must be pilot or long")
    _count(plan.get("seed"), "seed")
    _require(100 <= _count(plan.get("checkpoint_every_updates"), "checkpoint_every_updates") <= 500,
             "checkpoint schedule must use 100–500 updates or 30 minutes, whichever comes first")
    inputs = plan.get("inputs")
    _require(isinstance(inputs, dict) and INPUTS <= inputs.keys(), "missing pinned training inputs")
    verified = {key: _verify(reference) for key, reference in inputs.items()}
    preflight = _read(verified["preflight"])
    _require(preflight.get("kind") == "preflight" and preflight.get("target_branch") in ("A", "B")
             and preflight.get("inputs") == {key: ref["sha256"] for key, ref in inputs.items() if key != "preflight"}
             and _evidence(preflight, PREFLIGHT_GATES), "native preflight has not passed for these inputs")
    gates = plan.get("quality_gates")
    _require(isinstance(gates, list) and bool(gates) and all(isinstance(gate, str) and gate.strip() for gate in gates)
             and len(set(gates)) == len(gates), "register unique quality gates before starting training")
    if "max_gpu_seconds" in plan:
        _count(plan["max_gpu_seconds"], "max_gpu_seconds", minimum=1)
    if phase == "long":
        return _validate_pilots(plan)
    return None


def _validate_pilots(plan: dict) -> dict:
    pilots = plan.get("pilot_reviews")
    _require(isinstance(pilots, list) and len(pilots) == 3, "long training requires three reviewed pilot seeds")
    seeds = set()
    gpu_seconds = 0
    resume = None
    for ref in pilots:
        report = _read(_verify(ref))
        _require(report.get("schema") == SCHEMA and report.get("kind") == "review"
                 and report.get("phase") == "pilot" and report.get("passed") is True, "pilot review did not pass")
        pilot_plan = _read(_verify(report.get("plan")))
        bindings = ("model", "dataset", "targets", "evaluation")
        _require(all(pilot_plan.get("inputs", {}).get(role, {}).get("sha256") == plan["inputs"][role]["sha256"]
                     for role in bindings), "pilot review was for different training inputs")
        seed = _count(pilot_plan.get("seed"), "pilot seed")
        _require(seed not in seeds, "pilot seed reviews must be distinct")
        seeds.add(seed)
        complete = _read(_verify(report.get("completion")))
        _require(complete.get("kind") == "completion" and complete.get("status") == "succeeded"
                 and complete.get("checkpoint") == report.get("resume"),
                 "pilot never completed supervised training")
        admission = _read(_verify(complete.get("admission")))
        _require(admission.get("plan") == report["plan"]
                 and _evaluate_checkpoint(report.get("evaluation"), pilot_plan, complete["checkpoint"]),
                 "pilot evidence does not pass the registered gates")
        SegmentSupervisor._checkpoint(complete["checkpoint"], file_contents=True)
        if seed == plan["seed"]:
            resume = complete["checkpoint"]
        gpu_seconds += _count(report.get("run_gpu_seconds"), "pilot run_gpu_seconds", minimum=1)
    _require(gpu_seconds <= PILOT_GPU_SECONDS, "three-seed pilot exceeded the 72 GPU-hour envelope")
    _require(resume is not None, "long training must continue one of the reviewed pilot seeds")
    return resume


def discover() -> dict:
    """Read the GPU broker authority immediately before attempting admission."""
    try:
        result = subprocess.run(["docker", "gpu", "discover"], check=True, capture_output=True, text=True, timeout=30)
        snapshot = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise SegmentRejected("GPU broker discovery did not succeed") from exc
    _require(isinstance(snapshot, dict), "invalid GPU broker discovery")
    return snapshot


def _capacity(snapshot: dict, gpu_uuids: tuple[str, ...], vram_mib: int) -> dict:
    _require(bool(gpu_uuids) and len(set(gpu_uuids)) == len(gpu_uuids)
             and all(isinstance(uuid, str) and GPU_UUID.fullmatch(uuid) for uuid in gpu_uuids),
             "scope must give distinct physical GPU UUIDs")
    _count(vram_mib, "VRAM MiB", minimum=1)
    health = snapshot.get("gpu_health") or {}
    _require(snapshot.get("schema") == BROKER_SCHEMA and snapshot.get("available") is True
             and health.get("admission_blocked") is False,
             "GPU broker has no healthy authoritative admission snapshot")
    selected = {gpu["uuid"]: gpu["total_mib"] for gpu in snapshot["gpus"] if gpu.get("selected_for_ollama") is True}
    _require(set(gpu_uuids) <= selected.keys(), "training scope includes a GPU outside the broker selection")
    quarantine = snapshot.get("unregistered_gpu_quarantine")
    _require(isinstance(quarantine, list) and all(isinstance(item, str) and GPU_UUID.fullmatch(item)
             for item in quarantine) and set(quarantine) <= selected.keys(), "GPU quarantine scope is unknown")
    _require(not set(quarantine).intersection(gpu_uuids), "a training GPU is quarantined")
    active = snapshot["active_leases"]
    _require(isinstance(active, list), "GPU broker did not supply active leases")
    summaries = []
    for lease in active:
        scope = set(lease["gpu_uuids"] or selected)
        if not scope.intersection(gpu_uuids):
            continue
        _require(len(gpu_uuids) == 1 and len(scope) == 1 and lease.get("exclusive") is False
                 and lease.get("sharing") == "shared" and lease.get("state") in ("active", "pending"),
                 f"training scope conflicts with lease {lease['owner']}")
        promise = max(_count(lease.get("committed_mib"), "lease commitment"),
                      _count(lease.get("requested_mib"), "lease request"))
        summaries.append({"owner": lease["owner"], "state": lease["state"], "promised_mib": promise})
    _require(all(vram_mib + sum(item["promised_mib"] for item in summaries) <= selected[uuid] for uuid in gpu_uuids),
             "training VRAM budget and broker commitments exceed physical capacity")
    return {"warnings": snapshot.get("warnings", []), "overlapping_leases": summaries}


def _registry_seconds(job: dict) -> int:
    try:
        start = datetime.fromisoformat(job["started_at"])
        end = datetime.fromisoformat(job["finished_at"])
        interval = (end - start).total_seconds()
    except (TypeError, KeyError, ValueError) as exc:
        raise SegmentRejected("the terminal job lacks a measured time interval") from exc
    _require(0 <= interval, "job timing is out of order")
    return int(interval) + (int(interval) != interval)


class SegmentSupervisor:
    """Control one immutable-seed voice training run in a dedicated directory."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.plan = self.root / "plan.json"

    def initialize(self, plan: dict) -> None:
        _validate_plan(plan)
        self.root.mkdir(parents=True, mode=0o700, exist_ok=False)
        _write_once(self.plan, plan)

    @contextmanager
    def _lock(self):
        _require(self.plan.is_file(), "initialize the training run first")
        with (self.root / ".lock").open("a", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            yield

    def _path(self, index: int, label: str) -> Path:
        return self.root / f"{_count(index, 'segment', minimum=1):06d}.{label}.json"

    def _last(self) -> int:
        return max((int(path.name.split(".", 1)[0]) for path in self.root.glob("[0-9]*.admission.json")), default=0)

    def admit(self, *, gpu_uuids: tuple[str, ...], vram_mib: int, elapsed_seconds: int, snapshot: dict) -> Path:
        """Pin one segment after review and inspect the broker's current resource promises."""
        with self._lock():
            plan = _read(self.plan)
            pilot_checkpoint = _validate_plan(plan)
            index = self._last() + 1
            previous = None
            used = 0
            unreviewed_seconds = 0
            if index > 1:
                review_path = self._path(index - 1, "review")
                _require(review_path.is_file(), "previous segment is awaiting terminal evidence or review")
                previous = _read(review_path)
                _require(previous.get("passed") is True or previous.get("retry") is True,
                         "previous segment failed its checkpoint or quality review")
                _verify(previous["plan"])
                _verify(previous["completion"])
                used = _count(previous["run_gpu_seconds"], "run_gpu_seconds")
                unreviewed_seconds = _count(previous["unreviewed_seconds"], "unreviewed_seconds")
            resume = previous["resume"] if previous else pilot_checkpoint
            if resume is not None:
                self._checkpoint(resume, file_contents=True)
            elapsed_seconds = _count(elapsed_seconds, "elapsed_seconds", minimum=1)
            _require(unreviewed_seconds + elapsed_seconds <= SEGMENT_SECONDS,
                     "segment exceeds 100 hours elapsed without review")
            request_gpu_seconds = elapsed_seconds * len(gpu_uuids)
            budget = plan.get("max_gpu_seconds")
            if plan["phase"] == "pilot":
                budget = min(PILOT_GPU_SECONDS, budget) if budget is not None else PILOT_GPU_SECONDS
            _require(budget is None or used + request_gpu_seconds <= budget, "segment exceeds remaining GPU-hour budget")
            capacity = _capacity(snapshot, gpu_uuids, vram_mib)
            path = self._path(index, "admission")
            output = self.root / f"{index:06d}"
            _require(not output.exists(), "segment output directory already exists")
            _write_once(path, {
                "schema": SCHEMA, "kind": "admission", "index": index, "phase": plan["phase"], "seed": plan["seed"],
                "created_at": datetime.now(timezone.utc).isoformat(), "plan": artifact_ref(self.plan),
                "gpu_uuids": gpu_uuids, "vram_mib": vram_mib, "broker": capacity,
                "elapsed_seconds": elapsed_seconds, "gpu_seconds": request_gpu_seconds, "previous_gpu_seconds": used,
                "unreviewed_seconds": unreviewed_seconds,
                "checkpoint_every_updates": plan["checkpoint_every_updates"], "checkpoint_every_seconds": CHECKPOINT_SECONDS,
                "resume": resume, "output": str(output),
            })
            return path

    def submit(self, runner: JobRunner, *, command: list[str], cwd: Path, gpu_uuids: tuple[str, ...], vram_mib: int,
               elapsed_seconds: int) -> tuple[Path, int]:
        """Submit to the suite's persistent job registry and scoped GPU broker wrapper."""
        _require(bool(command) and all(isinstance(part, str) and part for part in command), "trainer command is empty")
        ticket = self.admit(gpu_uuids=gpu_uuids, vram_mib=vram_mib, elapsed_seconds=elapsed_seconds, snapshot=discover())
        admission = _read(ticket)
        owner = f"sophon-voice-{_read(self.plan)['run_id']}-{admission['index']}"
        # TERM gives the trainer a bounded opportunity to checkpoint without exceeding the interval.
        grace = min(60, elapsed_seconds // 20)
        timeout = ["timeout", "--signal=TERM"]
        if grace:
            timeout += ["--kill-after", f"{grace}s"]
        else:
            timeout = ["timeout", "--signal=KILL"]
        timeout.append(f"{elapsed_seconds - grace}s")
        job_id = runner.start(
            kind=owner,
            command=[*timeout, *command],
            cwd=cwd,
            environment={"SOPHON_VOICE_ADMISSION": str(ticket), "SOPHON_VOICE_SEGMENT_OUT": admission["output"]},
            metadata={ADMISSION_KEY: _sha256(ticket), "sophon_voice_admission": str(ticket),
                      "host_boot_id": BOOT_ID.read_text(encoding="ascii").strip()},
            gpu_lease=GpuLeaseSpec(
                owner=owner,
                justification=f"FT-VOICE-001 {admission['phase']} voice training segment",
                expected_duration=elapsed_seconds, gpu_uuids=gpu_uuids, vram_mib=vram_mib, ready_command="auto",
            ),
        )
        _write_once(self._path(admission["index"], "job"), {"job_id": job_id, "admission": artifact_ref(ticket)})
        return ticket, job_id

    @staticmethod
    def _checkpoint(reference: dict, *, within: Path | None = None, file_contents: bool = False) -> dict:
        path = _verify(reference, within=within)
        checkpoint = _read(path)
        _count(checkpoint.get("step"), "checkpoint step", minimum=1)
        _count(checkpoint.get("elapsed_seconds"), "checkpoint elapsed_seconds")
        files = checkpoint.get("files")
        state_has = checkpoint.get("state_has")
        _require(checkpoint.get("schema") == SCHEMA and checkpoint.get("kind") == "checkpoint"
                 and isinstance(files, dict) and CHECKPOINT_FILES <= files.keys()
                 and isinstance(state_has, list) and all(isinstance(item, str) for item in state_has)
                 and CHECKPOINT_STATE <= set(state_has),
                 "checkpoint is missing resumable training state")
        if file_contents:
            for artifact in files.values():
                _verify(artifact, within=path.parent if within is None else within)
        return checkpoint

    def finish(self, runner: JobRunner, index: int, job_id: int, *, worker_receipt: Path | None = None) -> Path:
        """Record a terminal suite job and validate its full checkpoint lineage."""
        with self._lock():
            ticket = self._path(index, "admission")
            admission = _read(ticket)
            job = runner.store.get_job(job_id)
            _require(job is not None and job["status"] in ("succeeded", "failed") and job["finished_at"],
                     "training job is not terminal in the suite registry")
            metadata = job["metadata"]
            lease = metadata.get("gpu_lease") or {}
            _require(metadata.get(ADMISSION_KEY) == _sha256(ticket)
                     and lease.get("gpu_uuids") == admission["gpu_uuids"]
                     and lease.get("vram_mib") == admission["vram_mib"],
                     "training job was not submitted for this exact admission")
            registry_s = _registry_seconds(job)
            receipt = None
            checkpoint = None
            step = None
            _require(job["status"] != "succeeded" or worker_receipt is not None,
                     "the succeeded job has no trainer receipt")
            if worker_receipt is not None:
                receipt = artifact_ref(worker_receipt)
                report = _read(_verify(receipt, within=Path(admission["output"])))
                checkpoint, step, elapsed = self._check_worker(report, admission, _sha256(ticket))
                # The suite stores UTC job timestamps at whole-second precision.
                _require(elapsed <= registry_s + 1, "trainer elapsed time exceeds the job interval")
            else:
                # The actual training interval may be unknown after a crash. The whole registered interval
                # conservatively charges time up to the segment cap, including any broker wait.
                elapsed = min(registry_s, admission["elapsed_seconds"])
            path = self._path(index, "completion")
            _write_once(path, {
                "schema": SCHEMA, "kind": "completion", "status": job["status"], "job_id": job_id,
                "admission": artifact_ref(ticket), "elapsed_seconds": elapsed, "registry_seconds": registry_s,
                "elapsed_source": "trainer" if receipt else "bounded_registry_interval",
                "gpu_seconds": elapsed * len(admission["gpu_uuids"]), "step": step,
                "checkpoint": checkpoint, "trainer_receipt": receipt,
            })
            return path

    def _check_worker(self, report: dict, admission: dict, admission_sha256: str) -> tuple[dict, int, int]:
        _require(report.get("schema") == SCHEMA and report.get("kind") == "training"
                 and report.get("admission_sha256") == admission_sha256, "trainer receipt does not match the admission")
        _require(report.get("resumed_from") == admission["resume"], "trainer resumed from a different checkpoint")
        elapsed = _count(report.get("elapsed_seconds"), "elapsed_seconds", minimum=1)
        _require(elapsed <= admission["elapsed_seconds"], "trainer exceeded the elapsed review interval")
        refs = report.get("checkpoints")
        _require(isinstance(refs, list) and bool(refs), "no saved optimizer checkpoints in the segment")
        previous_step = self._checkpoint(admission["resume"])["step"] if admission["resume"] else 0
        previous_s = 0
        for ref in refs:
            latest = self._checkpoint(ref, within=Path(admission["output"]))
            _require(latest.get("admission_sha256") == admission_sha256, "checkpoint belongs to a different segment")
            gap = latest["step"] - previous_step
            clock_gap = latest["elapsed_seconds"] - previous_s
            _require(0 < gap <= admission["checkpoint_every_updates"] and 0 <= clock_gap <= CHECKPOINT_SECONDS,
                     "optimizer checkpoint cadence exceeded the update or 30-minute bound")
            previous_step, previous_s = latest["step"], latest["elapsed_seconds"]
        _require(previous_s == elapsed and previous_step == report.get("step"),
                 "terminal checkpoint does not contain the trainer's final state")
        self._checkpoint(refs[-1], within=Path(admission["output"]), file_contents=True)
        return refs[-1], previous_step, elapsed

    def review(self, index: int, *, evaluation: Path | None = None, retry_failed_job: bool = False) -> Path:
        """Close the segment for resume, or preserve the failed decision and stop."""
        with self._lock():
            plan = _read(self.plan)
            complete_path = self._path(index, "completion")
            completed = _read(complete_path)
            admission = _read(_verify(completed["admission"]))
            _verify(admission["plan"])
            evidence = None
            passed = False
            if completed["status"] == "succeeded":
                _require(evaluation is not None and not retry_failed_job, "a completed segment needs evaluation")
                evidence = artifact_ref(evaluation)
                passed = _evaluate_checkpoint(evidence, plan, completed["checkpoint"])
                self._checkpoint(completed["checkpoint"], file_contents=True)
            else:
                _require(evaluation is None, "a failed job does not have a completed candidate for review")
            path = self._path(index, "review")
            _write_once(path, {
                "schema": SCHEMA, "kind": "review", "phase": plan["phase"], "passed": passed, "retry": retry_failed_job,
                "plan": artifact_ref(self.plan), "completion": artifact_ref(complete_path), "evaluation": evidence,
                "run_gpu_seconds": admission["previous_gpu_seconds"] + completed["gpu_seconds"],
                "unreviewed_seconds": 0 if passed else admission["unreviewed_seconds"] + completed["elapsed_seconds"],
                "resume": (completed["checkpoint"] or admission["resume"]) if passed or retry_failed_job else None,
            })
            return path
