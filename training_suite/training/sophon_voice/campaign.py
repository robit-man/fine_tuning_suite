"""Queue a reviewed native voice recipe comparison and its long continuation."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

from training_suite.core.jobs import JobRunner
from training_suite.core.state import StateStore
from training_suite.training.sophon_voice import cycles, supervisor


SCHEMA = "robit.sophon-voice-campaign.v1"
SANITY_GATES = {"small_fit", "trainable_gradient", "frozen_weights", "checkpoint_resume"}
ELIGIBLE = {"converged", "segment_budget_reached"}


def _register(path: Path, payload: dict) -> dict:
    if not path.exists():
        supervisor._write_once(path, payload)
    recorded = supervisor._read(path)
    supervisor._require(recorded == payload, f"campaign inputs changed after registration: {path}")
    return supervisor.artifact_ref(path)


def _status(root: Path, **report) -> dict:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, prefix=".status-", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            tmp.replace(root / "campaign-status.json")
        finally:
            tmp.unlink(missing_ok=True)
    return report


def _config(settings: dict) -> tuple[list, list]:
    supervisor._require(settings.get("schema") == SCHEMA, "unknown voice campaign schema")
    slots = settings["variants"]
    names = [item["id"] for item in slots]
    supervisor._require(names and len(set(names)) == len(names)
                        and all(isinstance(name, str) and supervisor.RUN_ID.fullmatch(name) and len(name) <= 25
                                for name in names), "register distinct short variant names")
    seeds = settings["seeds"]
    supervisor._require(len(seeds) == 3 and len(set(seeds)) == 3, "register three distinct pilot seeds")
    for seed in seeds:
        supervisor._require(0 <= supervisor._count(seed, "seed") <= 4294967295, "seed exceeds the trainer seed range")
    supervisor._require(settings["promote"] in names, "register a primary variant before reviewing results")
    return slots, seeds


def _plan(root: Path, variant_id: str, binding: dict, seed: int, phase: str, *,
          budget: int | None = None, pilot_reviews: list | None = None) -> dict:
    plan = {
        "schema": supervisor.SCHEMA,
        "run_id": f"{variant_id}-{phase}-{seed}" if phase == "pilot" else f"{variant_id}-long",
        "phase": phase, "seed": seed, "inputs": binding["inputs"],
        "quality_gates": binding["quality_gates"],
        "checkpoint_every_updates": binding["checkpoint_every_updates"],
    }
    if budget is not None:
        plan["max_gpu_seconds"] = budget
    if pilot_reviews is not None:
        plan["pilot_reviews"] = pilot_reviews
    supervisor._validate_plan(plan)
    mode = binding[phase]
    launch = {
        "plan": _register(root / f"{plan['run_id']}.plan.json", plan),
        "run_directory": str(root / plan["run_id"]),
        "working_directory": binding["working_directory"],
        "gpu_uuids": mode["gpu_uuids"], "vram_mib": mode["vram_mib"],
        "segment_seconds": mode["segment_seconds"],
        "max_segments": mode["max_segments"],
        "trainer": binding["trainer"], "evaluator": binding["evaluator"],
    }
    supervisor._count(launch["segment_seconds"], "segment_seconds", minimum=1)
    supervisor._count(launch["max_segments"], "max_segments", minimum=1)
    supervisor._require(launch["segment_seconds"] <= supervisor.SEGMENT_SECONDS, "segment exceeds review interval")
    return launch


def _sanity(root: Path, binding: dict) -> bool:
    output = root / "sanity.json"
    if not output.exists():
        subprocess.run([*cycles._command(binding["sanity"]), "--output", str(output)],
                       cwd=binding["working_directory"], check=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    report = supervisor._read(output)
    supervisor._require(report.get("kind") == "sanity"
                        and report.get("inputs") == {key: pin["sha256"] for key, pin in binding["inputs"].items()},
                        "sanity result used different training inputs")
    passed = supervisor._evidence(report, SANITY_GATES)
    _register(root / "sanity.receipt.json", {"passed": passed, "report": supervisor.artifact_ref(output)})
    return passed


def _train(root: Path, launch: dict, runner: JobRunner) -> dict:
    config = root / f"{Path(launch['run_directory']).name}.launch.json"
    _register(config, launch)
    return cycles._run_cycle(config, runner)


def _ranked_review(result: dict, metric: str) -> tuple[dict, float]:
    ref = supervisor.artifact_ref(Path(result["review"]))
    review = supervisor._read(supervisor._verify(ref))
    evaluation = supervisor._read(supervisor._verify(review["evaluation"]))
    value = evaluation.get("metrics", {}).get(metric)
    supervisor._require(type(value) in (float, int) and math.isfinite(value),
                        f"pilot evaluator must record the finite selection metric {metric}")
    return ref, value


def run_campaign(config: Path, runner: JobRunner) -> dict:
    config = config.resolve(strict=True)
    settings = supervisor._read(config)
    slots, seeds = _config(settings)
    root = config.parent
    _register(root / "campaign.receipt.json", {"config": supervisor.artifact_ref(config)})
    state = {slot["id"]: {"status": "waiting_for_admitted_inputs", "seeds": seeds} for slot in slots}
    metric = settings["selection_metric"]
    primary = settings["promote"]
    budget = supervisor.PILOT_GPU_SECONDS // (len(slots) * len(seeds))
    winner = root / "selected.json"
    if winner.exists():
        selection = supervisor._read(winner)
        variant = selection["variant"]
        binding = supervisor._read(supervisor._verify(selection["binding"]))
        candidate = root / variant
        state = selection["variant_results"]
    else:
        results = {}
        for slot in slots:
            variant = slot["id"]
            candidate = root / variant
            source = candidate / "admitted.json"
            if not source.is_file():
                continue
            binding = supervisor._read(source)
            supervisor._require(binding.get("variant") == variant, "admission names a different recipe variation")
            pilot = _plan(candidate, variant, binding, seeds[0], "pilot", budget=budget)
            for key in ("trainer", "evaluator", "sanity"):
                cycles._command(binding[key])
            supervisor._require(pilot["max_segments"] == 1
                                and pilot["segment_seconds"] * len(pilot["gpu_uuids"]) <= budget,
                                "pilot's reservation exceeds its share of the campaign budget")
            _register(candidate / "binding.receipt.json", {"binding": supervisor.artifact_ref(source)})
            if not _sanity(candidate, binding):
                state[variant]["status"] = "sanity_failed"
                continue
            reviews = {}
            for seed in seeds:
                state[variant]["status"] = "pilot"
                state[variant]["active_seed"] = seed
                _status(root, status="evaluating_pilots", variant_results=state)
                launch = _plan(candidate, variant, binding, seed, "pilot", budget=budget)
                result = _train(candidate, launch, runner)
                if result["status"] == "requires_reconciliation":
                    return _status(root, **result, variant_results=state)
                if result["status"] in ELIGIBLE:
                    reviews[seed] = _ranked_review(result, metric)
                state[variant].setdefault("pilots", {})[str(seed)] = result
            state[variant].pop("active_seed")
            if len(reviews) != len(seeds):
                state[variant]["status"] = "pilot_gate_failed"
                continue
            state[variant]["status"] = "pilots_passed"
            results[variant] = reviews
        if any(row["status"] == "waiting_for_admitted_inputs" for row in state.values()):
            return _status(root, status="waiting_for_admitted_inputs", variant_results=state)
        if primary not in results:
            return _status(root, status="primary_pilots_failed", variant_results=state)
        # Rank seeds within the pre-registered promotion recipe. Controls are retained
        # for comparison but never become the long recipe by winning on noise.
        reviews = results[primary]
        seed = max(seeds, key=lambda value: reviews[value][1])
        variant = primary
        candidate = root / variant
        selection = {
            "variant": variant, "seed": seed, "metric": metric,
            "pilot_reviews": [reviews[value][0] for value in seeds],
            "binding": supervisor.artifact_ref(candidate / "admitted.json"),
            "variant_results": state,
        }
        binding = supervisor._read(supervisor._verify(selection["binding"]))
        _register(winner, selection)
    launch = _plan(candidate, variant, binding, selection["seed"], "long",
                   pilot_reviews=selection["pilot_reviews"])
    _status(root, status="long_training", selected=variant, variant_results=state)
    result = _train(candidate, launch, runner)
    return _status(root, **result, selected=variant, variant_results=state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    root = args.campaign.resolve(strict=True).parent
    with (root / ".campaign.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner = JobRunner(StateStore(root / "jobs.sqlite3"))
        try:
            result = run_campaign(args.campaign, runner)
        except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
            _status(root, status="execution_blocked", reason=str(exc))
            raise
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
