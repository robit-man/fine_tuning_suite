from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import pytest

from training_suite.core.state import StateStore
from training_suite.training.sophon_voice import campaign
from training_suite.training.sophon_voice import cycles
from training_suite.training.sophon_voice import supervisor

GPU_A = "GPU-00000000-0000-0000-0000-000000000001"
GPU_B = "GPU-00000000-0000-0000-0000-000000000002"
NOW = datetime(2026, 12, 6, tzinfo=timezone.utc)
GATES = ("voice_fidelity", "streaming_nonregression")


def put(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ref(path):
    return supervisor.artifact_ref(path)


def snapshot(leases=()):
    return {
        "schema": supervisor.BROKER_SCHEMA,
        "available": True,
        "gpu_health": {"admission_blocked": False},
        "gpus": [{"uuid": uuid, "selected_for_ollama": True, "total_mib": 80000} for uuid in (GPU_A, GPU_B)],
        "unregistered_gpu_quarantine": [],
        "active_leases": list(leases),
        "warnings": ["broker-coordinated capacity"],
    }


@pytest.fixture
def plan(tmp_path):
    inputs = {
        role: ref(put(tmp_path / f"{role}.json", {"kind": role}))
        for role in supervisor.INPUTS - {"preflight"}
    }
    inputs["preflight"] = ref(put(tmp_path / "preflight.json", {
        "kind": "preflight",
        "target_branch": "B",
        "inputs": {role: pin["sha256"] for role, pin in inputs.items()},
        "gates": dict.fromkeys(supervisor.PREFLIGHT_GATES, True),
        "evidence": [inputs["targets"]],
    }))
    return {
        "schema": supervisor.SCHEMA,
        "run_id": "voice-pilot",
        "phase": "pilot",
        "seed": 4,
        "checkpoint_every_updates": 200,
        "quality_gates": list(GATES),
        "inputs": inputs,
    }


class RegistryRunner:
    """Test adapter uses the real suite database without starting a worker."""

    def __init__(self, tmp_path):
        self.store = StateStore(tmp_path / "registry.sqlite3")
        self.arguments = {}

    def start(self, **kwargs):
        self.arguments = kwargs
        lease = kwargs["gpu_lease"]
        metadata = {**kwargs["metadata"], "gpu_lease": {"gpu_uuids": list(lease.gpu_uuids), "vram_mib": lease.vram_mib}}
        return self.store.create_job(
            kind=kwargs["kind"], command=kwargs["command"], cwd=kwargs["cwd"],
            log_path=kwargs["cwd"] / "test-job.log", metadata=metadata,
        )

    def finish(self, job_id, status="succeeded", seconds=100):
        self.store.update_job(
            job_id, status=status, started_at=NOW.isoformat(), finished_at=(NOW + timedelta(seconds=seconds)).isoformat(),
        )


def prepare_run(tmp_path, plan, monkeypatch):
    monkeypatch.setattr(supervisor, "discover", snapshot)
    run = supervisor.SegmentSupervisor(tmp_path / plan["run_id"])
    run.initialize(plan)
    return run, RegistryRunner(tmp_path)


def submit(run, registry, tmp_path, *, seconds=100, gpus=(GPU_A, GPU_B)):
    return run.submit(registry, command=["trainer", "--fit"], cwd=tmp_path,
                      gpu_uuids=gpus, vram_mib=30000, elapsed_seconds=seconds)


def worker_receipt(ticket, *, step=16, elapsed=70):
    admission = load(ticket)
    output = Path(admission["output"])
    output.mkdir()
    weights = output / "weights.safetensors"
    weights.write_bytes(b"example optimizer weight payload")
    state = output / "training-state.pt"
    state.write_bytes(b"test checkpoint optimizer and RNG data")
    checkpoint = ref(put(output / "checkpoint.json", {
        "schema": supervisor.SCHEMA,
        "kind": "checkpoint",
        "admission_sha256": ref(ticket)["sha256"],
        "step": step,
        "elapsed_seconds": elapsed,
        "state_has": list(supervisor.CHECKPOINT_STATE),
        "files": {"weights": ref(weights), "trainer_state": ref(state)},
    }))
    return put(output / "training.json", {
        "schema": supervisor.SCHEMA,
        "kind": "training",
        "admission_sha256": ref(ticket)["sha256"],
        "resumed_from": admission["resume"],
        "elapsed_seconds": elapsed,
        "step": step,
        "checkpoints": [checkpoint],
    })


def evaluate(path, plan, completed, *, passed):
    return put(path, {
        "kind": "evaluation",
        "checkpoint": load(completed)["checkpoint"],
        "evaluation_manifest_sha256": plan["inputs"]["evaluation"]["sha256"],
        "gates": dict.fromkeys(GATES, passed),
        "evidence": [plan["inputs"]["evaluation"]],
    })


def run_pilot(tmp_path, plan, monkeypatch):
    run, registry = prepare_run(tmp_path, plan, monkeypatch)
    ticket, job_id = submit(run, registry, tmp_path)
    registry.finish(job_id)
    completed = run.finish(registry, 1, job_id, worker_receipt=worker_receipt(ticket))
    review = run.review(1, evaluation=evaluate(run.root / "evaluation.json", plan, completed, passed=True))
    return run, review


@pytest.mark.parametrize("converges", [True, False])
def test_unattended_cycle_resumes_only_after_passing_review(tmp_path, plan, monkeypatch, converges):
    runner = RegistryRunner(tmp_path)
    monkeypatch.setattr(supervisor, "discover", snapshot)
    entry = put(tmp_path / "worker.py", {})
    settings = put(tmp_path / "launch.json", {
        "plan": ref(put(tmp_path / "sealed-plan.json", plan)), "run_directory": str(tmp_path / "cycle"),
        "working_directory": str(tmp_path), "gpu_uuids": [GPU_A], "vram_mib": 10_000,
        "segment_seconds": 100, "max_segments": 3, "trainer": {"entry": ref(entry), "argv": [str(entry)]},
        "evaluator": {"entry": ref(entry), "argv": [str(entry)]},
    })
    steps = []
    real_start = runner.start

    def start(**kwargs):
        job = real_start(**kwargs)
        ticket = Path(kwargs["environment"]["SOPHON_VOICE_ADMISSION"])
        admission = load(ticket)
        steps.append(admission["resume"])
        worker_receipt(ticket, step=16 * admission["index"])
        runner.finish(job)
        return job

    def scoring(argv, **kwargs):
        completion, output = map(Path, (argv[-3], argv[-1]))
        evaluate(output, plan, completion, passed=converges)
        put(output, {**load(output), "converged": len(steps) == 2})

    monkeypatch.setattr(runner, "start", start)
    monkeypatch.setattr(cycles.subprocess, "run", scoring)
    result = cycles._run_cycle(settings, runner)
    assert result["status"] == ("converged" if converges else "quality_gate_failed")
    assert len(steps) == (2 if converges else 1)
    if converges:
        assert steps[1] == load(tmp_path / "cycle/000001.review.json")["resume"]
    assert cycles._run_cycle(settings, runner) == result


def test_campaign_waits_for_admission_and_resumes_winner_without_rerunning_pilots(tmp_path, plan, monkeypatch):
    runner = RegistryRunner(tmp_path)
    monkeypatch.setattr(supervisor, "discover", snapshot)
    variants = ["latent-control", "codec-rehearsal"]
    config = put(tmp_path / "campaign.json", {
        "schema": campaign.SCHEMA, "variants": [{"id": name} for name in variants],
        "seeds": [11, 22, 33], "promote": "codec-rehearsal", "selection_metric": "heldout_score",
    })
    assert campaign.run_campaign(config, runner)["status"] == "waiting_for_admitted_inputs"
    assert runner.store.list_jobs() == []
    entry = put(tmp_path / "native.py", {})
    command = {"entry": ref(entry), "argv": [str(entry)]}
    rollout = {"gpu_uuids": [GPU_A], "vram_mib": 10_000, "segment_seconds": 100}

    for name in variants:
        directory = tmp_path / name
        directory.mkdir()
        put(directory / "admitted.json", {
            "variant": name, "trainer": command, "evaluator": command, "sanity": command,
            "working_directory": str(tmp_path), "inputs": plan["inputs"],
            "checkpoint_every_updates": 200, "quality_gates": list(GATES),
            "pilot": {**rollout, "max_segments": 1}, "long": {**rollout, "max_segments": 2},
        })

    actual_start = runner.start

    def start(**kwargs):
        job_id = actual_start(**kwargs)
        ticket = Path(kwargs["environment"]["SOPHON_VOICE_ADMISSION"])
        data = load(ticket)
        next_step = (load(Path(data["resume"]["path"]))["step"] if data["resume"] else 0) + 16
        worker_receipt(ticket, step=next_step)
        runner.finish(job_id)
        return job_id

    def evaluate_or_sanity(argv, **kwargs):
        output = Path(argv[-1])
        if "--completion" not in argv:
            return put(output, {"kind": "sanity", "evidence": [plan["inputs"]["targets"]],
                                "inputs": {key: item["sha256"] for key, item in plan["inputs"].items()},
                                "gates": dict.fromkeys(campaign.SANITY_GATES, True)})
        completion = Path(argv[-3])
        completed = load(completion)
        admission = load(Path(completed["admission"]["path"]))
        evaluate(output, plan, completion, passed=True)
        data = {**load(output), "metrics": {"heldout_score": admission["seed"]},
                "converged": admission["phase"] == "long" and admission["index"] == 2}
        return put(output, data)

    monkeypatch.setattr(runner, "start", start)
    monkeypatch.setattr(cycles.subprocess, "run", evaluate_or_sanity)
    result = campaign.run_campaign(config, runner)
    assert result["status"] == "converged"
    assert result["selected"] == "codec-rehearsal"
    assert load(tmp_path / "selected.json")["seed"] == 33
    assert len(runner.store.list_jobs()) == 8
    assert campaign.run_campaign(config, runner) == result
    assert len(runner.store.list_jobs()) == 8


def test_cycle_distinguishes_reboot_from_a_same_boot_stale_job(tmp_path, plan, monkeypatch):
    run, runner = prepare_run(tmp_path, plan, monkeypatch)
    ticket, job_id = submit(run, runner, tmp_path)
    boot = put(tmp_path / "boot", "boot-1")
    monkeypatch.setattr(supervisor, "BOOT_ID", boot)
    job = runner.store.get_job(job_id)
    metadata = {**job["metadata"], "host_boot_id": boot.read_text(),
                "gpu_lease": {**job["metadata"]["gpu_lease"], "owner": "voice-test"}}
    runner.store.update_job(job_id, status="running", started_at=NOW.isoformat(), metadata=metadata)
    active = runner.store.get_job(job_id)
    assert not cycles._record_reboot(runner, active, ticket)
    boot.write_text("boot-2", encoding="ascii")
    monkeypatch.setattr(supervisor, "discover", lambda: snapshot([{"owner": "voice-test"}]))
    assert not cycles._record_reboot(runner, active, ticket)
    monkeypatch.setattr(supervisor, "discover", snapshot)
    assert cycles._record_reboot(runner, active, ticket)
    assert runner.store.get_job(job_id)["metadata"]["confirmed_host_restart"]
    assert runner.store.get_job(job_id)["status"] == "failed"


def test_supervised_talker_optimizer_continues_exactly_across_boundary(tmp_path, plan, monkeypatch):
    import torch

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
    import fit_shared_talker as fit

    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(torch.cuda, "get_rng_state", torch.get_rng_state)
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state: None)
    inputs = {
        "train": [fit.Utterance(torch.eye(2) * strength, torch.zeros((2, 2)),
                               torch.full((2, 2), strength), torch.zeros(2, dtype=torch.long))
                  for strength in (.25, .5, 1.)],
    }
    plan_pin = ref(put(tmp_path / "native-plan.json", plan))

    def fit_updates(name, updates, resume=None):
        out = tmp_path / name
        out.mkdir()
        args = SimpleNamespace(seed=42, rank=2, rate=.001, out=out, supervised_arm="latent",
                               rehearsal_weight=fit.REHEARSAL_WEIGHT, rehearsal_loss="codes", human_latent_weight=1.,
                               rehearsal_acoustic_weight=fit.REHEARSAL_ACOUSTIC_WEIGHT, rehearsal_pool_weights={})
        admission = {"plan": plan_pin, "resume": resume, "elapsed_seconds": 400,
                     "checkpoint_every_updates": 2}
        ticket = ref(put(out / "admission.json", admission))
        fit.fit_supervised(args, (ticket, admission, updates), monotonic(), (2, 2), inputs,
                           None, torch.ones(2), torch.eye(2), None)
        training = load(out / "training.json")
        return training["checkpoints"][-1]

    first = fit_updates("first", 3)
    second = fit_updates("second", 4, first)
    direct = fit_updates("direct", 7)
    resumed = load(Path(second["path"]))
    uninterrupted = load(Path(direct["path"]))
    assert resumed["step"] == uninterrupted["step"] == 7
    assert resumed["files"]["weights"]["sha256"] == uninterrupted["files"]["weights"]["sha256"]


def test_shared_talker_focus_loss_targets_word_and_preserves_native_background(monkeypatch):
    import torch

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
    import fit_shared_talker as fit

    code_mask, frame_mask = fit.focus_masks([23, 27], 28, 8, torch.device("cpu"))
    assert code_mask.nonzero().flatten().tolist() == [23, 27]
    assert frame_mask.nonzero().flatten().tolist() == [5, 7]

    stock = torch.tensor([[4., 0.], [4., 0.], [0., 4.]])
    labels = torch.tensor([1, 1, 0])
    focus = torch.tensor([False, True, False])
    example = fit.Utterance(stock, stock, stock, labels, focus)
    monkeypatch.setattr(fit, "emit", lambda adapter, frames, count: (frames, None, None))
    baseline, background = fit.focused_codec_terms(None, stock, example)
    changed = stock.clone()
    changed[1] = changed[1].flip(0)
    target, unchanged_background = fit.focused_codec_terms(None, changed, example)
    assert target < baseline
    assert unchanged_background.item() == pytest.approx(background.item())

    changed[0] = changed[0].flip(0)
    same_target, changed_background = fit.focused_codec_terms(None, changed, example)
    assert same_target.item() == pytest.approx(target.item())
    assert changed_background > background


def test_frame_feedback_refreshes_detached_predictions_with_equal_rehearsal_weights(monkeypatch):
    import torch

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
    import fit_shared_talker as fit

    zero = torch.zeros(2, 1)
    labels = torch.zeros(2, dtype=torch.long)
    original = torch.full_like(zero, .1)
    projection = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        projection.weight.fill_(.25)
    optimizer = torch.optim.SGD(projection.parameters(), lr=1)
    inputs = []

    def decode(prediction):
        assert not prediction.requires_grad
        inputs.append(prediction.clone())
        return 3 * prediction, zero, None

    replay = fit.Utterance(torch.ones_like(zero), zero, zero, labels,
                            feedback=fit.RehearsalFeedback(decode, original))
    utterance = fit.Utterance(zero, zero, zero, labels)
    monkeypatch.setattr(fit, "predict", lambda projection, frames, scale, tail: projection(frames.hidden))

    def objective(adapter, prediction, reference, labels, scale, **settings):
        return (prediction - reference).square().mean()

    monkeypatch.setattr(fit, "rehearsal_objective", objective)
    fit.update_projection(projection, optimizer, utterance, None, torch.ones(1), None,
                          codec_weight=0., replay=replay, rehearsal_weight=.2, rehearsal_loss="distill")

    assert len(inputs) == 1
    torch.testing.assert_close(inputs[0], torch.full_like(zero, .25))
    assert projection.weight.item() == pytest.approx(.186875)


def test_native_flow_projection_trains_generated_coordinates_only(monkeypatch):
    from dataclasses import replace

    import torch
    from torch import nn

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
    from fit_shared_talker import FlowProjection, Utterance, predict

    class Flow(nn.Module):
        K = 1

        def __init__(self):
            super().__init__()
            self.out = nn.Linear(1, 1, bias=False)

        def forward(self, state, time, hidden):
            return self.out(state + hidden + time[:, None])

        def from_z(self, state):
            return state

    flow = Flow().requires_grad_(False)
    flow.out.weight.fill_(.25)
    hidden = torch.ones(2, 1)
    tail = torch.tensor([[.4], [-.8]])
    first = flow(torch.zeros_like(hidden), torch.zeros(2), hidden) / 2
    stock = torch.cat((first + flow(first, torch.full((2,), .5), hidden) / 2, tail), dim=1)
    utterance = Utterance(hidden, stock, stock, labels=None, flow_tail=tail)
    projection = FlowProjection(flow, steps=2, rank=1)
    projection.down.weight.detach().fill_(1.)
    native = stock + torch.tensor([.02, .1])
    anchored = replace(utterance, fitted=native, anchor_native=True)

    torch.testing.assert_close(projection(utterance), stock, rtol=0, atol=0)
    torch.testing.assert_close(predict(projection, anchored, None, None), native, rtol=0, atol=0)
    optimizer = torch.optim.SGD(projection.parameters(), lr=.01)
    projection(utterance)[:, 0].sum().backward()
    assert torch.count_nonzero(projection.up.weight.grad)
    assert set(projection.state_dict()) == {"down.weight", "up.weight"}
    optimizer.step()

    fitted = projection(utterance)
    assert (fitted[:, 0] < stock[:, 0]).all()
    torch.testing.assert_close(fitted[:, 1:], tail, rtol=0, atol=0)
    torch.testing.assert_close(predict(projection, anchored, None, None), native + (fitted - stock))
    assert flow.out.weight.item() == .25


def test_contextual_target_arm_selection_excludes_held_cases(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
    from assemble_contextual_shared_fit import score_arms

    records, pairs = [], []
    for arm in ("stock", "uniform", "word-weighted"):
        for part in ("train", "held"):
            correct = (arm == "uniform" and part == "train") or (arm == "word-weighted" and part == "held")
            ids = []
            for index in range(2):
                key = f"{part}-{index}"
                ids.append(f"{key}-{arm}")
                records.append({"id": ids[-1], "anchor_case": key, "arm": arm,
                                "consensus": "target" if correct else "other",
                                "lexical": {clock: {"edits": 0, "exact_local_words": True}
                                            for clock in ("ctc", "whisper")}})
            pairs.append({"arm": arm, "cases": ids, "both_roles_supported": correct})
    selected, evidence = score_arms({"records": records, "pair_results": pairs}, {"train-0", "train-1"})
    assert selected == "uniform"
    assert evidence["word-weighted"]["correct_pairs"] == 0
    assert evidence["word-weighted"]["cases"] == 2


def test_broker_submission_and_verified_resume_roundtrip(tmp_path, plan, monkeypatch):
    run, registry = prepare_run(tmp_path, plan, monkeypatch)
    ticket, job_id = submit(run, registry, tmp_path)
    lease = registry.arguments["gpu_lease"]
    assert lease.gpu_uuids == (GPU_A, GPU_B)
    assert lease.vram_mib == 30000
    assert registry.arguments["environment"]["SOPHON_VOICE_ADMISSION"] == str(ticket)
    assert registry.arguments["command"] == ["timeout", "--signal=TERM", "--kill-after", "5s", "95s", "trainer", "--fit"]
    assert load(ticket)["gpu_seconds"] == 200
    assert load(ticket)["broker"]["warnings"]
    with pytest.raises(supervisor.SegmentRejected, match="awaiting"):
        submit(run, registry, tmp_path)
    with pytest.raises(supervisor.SegmentRejected, match="not terminal"):
        run.finish(registry, 1, job_id)
    registry.finish(job_id)
    completed = run.finish(registry, 1, job_id, worker_receipt=worker_receipt(ticket))
    assert load(completed)["gpu_seconds"] == 140
    checked = evaluate(run.root / "evaluation.json", plan, completed, passed=True)
    receipt = run.review(1, evaluation=checked)
    assert load(receipt)["passed"] is True
    with pytest.raises(FileExistsError):
        run.review(1, evaluation=checked)

    reopened = supervisor.SegmentSupervisor(run.root)
    resumed_ticket, next_job = submit(reopened, registry, tmp_path)
    assert load(resumed_ticket)["resume"] == load(completed)["checkpoint"]
    assert load(resumed_ticket)["previous_gpu_seconds"] == 140
    registry.finish(next_job)
    finished = reopened.finish(registry, 2, next_job, worker_receipt=worker_receipt(resumed_ticket, step=32))
    assert load(finished)["step"] == 32


def test_checkpoint_tamper_and_review_failure_block_training(tmp_path, plan, monkeypatch):
    run, registry = prepare_run(tmp_path, plan, monkeypatch)
    ticket, job_id = submit(run, registry, tmp_path)
    registry.finish(job_id)
    worker = worker_receipt(ticket)
    weights = worker.parent / "weights.safetensors"
    original = weights.read_bytes()
    weights.write_bytes(b"changed")
    with pytest.raises(supervisor.SegmentRejected, match="SHA-256 mismatch"):
        run.finish(registry, 1, job_id, worker_receipt=worker)
    weights.write_bytes(original)
    completed = run.finish(registry, 1, job_id, worker_receipt=worker)
    gate = evaluate(run.root / "evaluation.json", plan, completed, passed=False)
    denied = run.review(1, evaluation=gate)
    assert not load(denied)["passed"]
    with pytest.raises(supervisor.SegmentRejected, match="failed its checkpoint or quality review"):
        submit(run, registry, tmp_path)


def test_bad_cadence_or_job_binding_cannot_complete(tmp_path, plan, monkeypatch):
    run, registry = prepare_run(tmp_path, plan, monkeypatch)
    ticket, job_id = submit(run, registry, tmp_path, seconds=3600)
    registry.finish(job_id, seconds=3600)
    worker = worker_receipt(ticket, elapsed=1801)
    with pytest.raises(supervisor.SegmentRejected, match="cadence"):
        run.finish(registry, 1, job_id, worker_receipt=worker)
    registry.store.update_job(job_id, metadata={})
    with pytest.raises(supervisor.SegmentRejected, match="exact admission"):
        run.finish(registry, 1, job_id, worker_receipt=worker)


def test_explicit_retry_uses_verified_interrupted_checkpoint_and_charges_time(tmp_path, plan, monkeypatch):
    run, registry = prepare_run(tmp_path, plan, monkeypatch)
    ticket, job_id = submit(run, registry, tmp_path)
    registry.finish(job_id, status="failed")
    completed = run.finish(registry, 1, job_id, worker_receipt=worker_receipt(ticket))
    retry = run.review(1, retry_failed_job=True)
    assert not load(retry)["passed"]
    assert load(retry)["retry"]
    resumed, _ = submit(run, registry, tmp_path)
    assert load(resumed)["resume"] == load(completed)["checkpoint"]
    assert load(resumed)["previous_gpu_seconds"] == 140
    assert load(resumed)["unreviewed_seconds"] == 70


def test_parallel_admissions_are_serialized(tmp_path, plan, monkeypatch):
    run, _ = prepare_run(tmp_path, plan, monkeypatch)
    with ThreadPoolExecutor(2) as pool:
        attempts = [pool.submit(run.admit, gpu_uuids=(GPU_A,), vram_mib=30000, elapsed_seconds=100,
                                snapshot=snapshot()) for _ in range(2)]
    passed = [attempt for attempt in attempts if attempt.exception() is None]
    assert len(passed) == 1
    assert sum(isinstance(attempt.exception(), supervisor.SegmentRejected) for attempt in attempts) == 1


def test_budget_and_broker_capacity_fail_closed(tmp_path, plan, monkeypatch):
    run, _ = prepare_run(tmp_path, plan, monkeypatch)
    with pytest.raises(supervisor.SegmentRejected, match="GPU-hour budget"):
        run.admit(gpu_uuids=(GPU_A, GPU_B), vram_mib=30000, elapsed_seconds=36 * supervisor.HOUR + 1, snapshot=snapshot())
    existing = snapshot([{"owner": "live", "gpu_uuids": [GPU_A], "committed_mib": 60000, "requested_mib": 60000,
                          "exclusive": False, "sharing": "shared", "state": "active"}])
    with pytest.raises(supervisor.SegmentRejected, match="conflicts"):
        run.admit(gpu_uuids=(GPU_A, GPU_B), vram_mib=30000, elapsed_seconds=100, snapshot=existing)
    with pytest.raises(supervisor.SegmentRejected, match="capacity"):
        run.admit(gpu_uuids=(GPU_A,), vram_mib=30000, elapsed_seconds=100, snapshot=existing)
    existing["unregistered_gpu_quarantine"] = [GPU_B]
    with pytest.raises(supervisor.SegmentRejected, match="quarantined"):
        run.admit(gpu_uuids=(GPU_B,), vram_mib=30000, elapsed_seconds=100, snapshot=existing)


def test_three_distinct_pilot_seeds_before_100_hour_long_segment(tmp_path, plan, monkeypatch):
    reviews = [
        ref(run_pilot(tmp_path, {**plan, "run_id": f"pilot-{seed}", "seed": seed}, monkeypatch)[1])
        for seed in (12, 13, 14)
    ]
    long_plan = {**plan, "run_id": "voice-long", "phase": "long", "seed": 13, "pilot_reviews": reviews}
    with pytest.raises(supervisor.SegmentRejected, match="distinct"):
        supervisor.SegmentSupervisor(tmp_path / "bad").initialize({**long_plan, "pilot_reviews": [reviews[0]] * 3})
    run, registry = prepare_run(tmp_path, long_plan, monkeypatch)
    with pytest.raises(supervisor.SegmentRejected, match="100 hours"):
        submit(run, registry, tmp_path, seconds=100 * supervisor.HOUR + 1)
    ticket, _ = submit(run, registry, tmp_path, seconds=100 * supervisor.HOUR)
    assert load(ticket)["gpu_seconds"] == 200 * supervisor.HOUR
    assert load(ticket)["resume"] == load(Path(reviews[1]["path"]))["resume"]


def test_tampered_preflight_or_mutated_inputs_refuse_admission(tmp_path, plan, monkeypatch):
    run, registry = prepare_run(tmp_path, plan, monkeypatch)
    Path(plan["inputs"]["targets"]["path"]).write_bytes(b"new inputs")
    with pytest.raises(supervisor.SegmentRejected, match="SHA-256 mismatch"):
        submit(run, registry, tmp_path)
