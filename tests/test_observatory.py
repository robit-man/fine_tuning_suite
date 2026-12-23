import time
import json
import os

from training_suite.observatory import mcp_server, paths
from training_suite.observatory.estimate import Rate
from training_suite.observatory.server import Observatory
from training_suite.observatory.sources import Source
from training_suite.observatory.store import Store
from training_suite.observatory.summary import summary


def test_rate_waits_for_live_increments_then_estimates():
    rate = Rate()
    rate.add(50, 0)  # backfilled on attach
    rate.add(51, 60)
    assert rate.eta_seconds(51, 100) is None
    rate.add(52, 120)
    rate.add(53, 180)
    assert 2500 < rate.eta_seconds(53, 100) < 3500


def test_native_bridge_forecast_excludes_completed_validation_from_optimizer_rate(tmp_path):
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism/observe_native_bridge_fit.py"
    spec = importlib.util.spec_from_file_location("native_bridge_forecast", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "progress.jsonl").write_text("\n".join(json.dumps({"step": step, "elapsed_seconds": elapsed})
                                                        for step, elapsed in ((1, 10), (2, 20), (3, 36))))
    for step, done, total, elapsed in ((0, 10, 10, 4), (2, 10, 10, 6), (4, 5, 10, 3)):
        (tmp_path / f"validation-{step:06d}.jsonl").write_text(json.dumps({"done": done, "total": total, "elapsed_s": elapsed}))
    result = module.forecast(tmp_path, 6, 2)
    assert result["done"] == 4 and result["active_validation"] == 4
    assert result["seconds_per_update"] == 10
    assert result["optimizer_seconds"] == 20
    assert result["validation_seconds"] == 8
    assert result["remaining_seconds"] == 28


def test_completed_gpu_scope_retries_normal_release_and_leaves_peer_running(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from training_suite.observatory import release_gpu_scope as scope

    owner, gpu, token = "completed-worker", "GPU-fixture", "fixture-token"
    finished = {"owner": owner, "gpu_uuids": [gpu], "token": token}
    peer = {"owner": "peer", "gpu_uuids": [gpu]}
    state = tmp_path / "leases.json"
    state.write_text(json.dumps({"leases": [finished]}))
    current = iter(([finished, peer], [finished, peer], [peer]))
    release_codes = iter((1, 0))
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if command[-1] == "discover":
            return SimpleNamespace(stdout=json.dumps({"available": True, "active_leases": next(current)}))
        return SimpleNamespace(returncode=next(release_codes))

    monkeypatch.setattr(scope, "BROKER_LEASES", state)
    monkeypatch.setattr(scope.subprocess, "run", run)
    monkeypatch.setattr(scope, "sleep", lambda _: None)
    snapshot = scope.release(owner, gpu, 2147483647, 60)
    assert snapshot["active_leases"] == [peer]
    assert [args for args in commands if args[2] == "release"] == [["docker", "gpu", "release", token]] * 2


def test_rate_does_not_overweight_a_short_first_interval():
    rate = Rate()
    for step, when in enumerate((0., .5, 9.5, 18.5)):
        rate.add(step, when)
    assert .1 < rate.per_second < .19
    assert 500 < rate.eta_seconds(3, 103) < 800


def test_live_source_restart_preserves_the_measured_rate(tmp_path):
    state = tmp_path / "state.json"
    store = Store(state)
    source = {"workflow": "train", "via": "attached glob /targets/*.json", "unit": "targets"}
    for step in range(4):
        estimate = store.report({**source, "done": step, "total": 10, "time": 100 + 10 * step})
    store.save()
    restored = Store(state)
    attached = restored.report({**source, "done": 3, "total": 10, "backfill": True, "time": 133})
    assert attached["eta_seconds"] == estimate["eta_seconds"] == 70
    assert attached["eta_samples"] == estimate["eta_samples"]
    assert attached["history"] == estimate["history"]


def test_backfill_and_new_phase_start_fresh_eta_samples(tmp_path):
    store = Store()
    store.report({"workflow": "eval", "done": 0, "total": 120, "unit": "replays", "time": 100})
    for index in range(3):
        (tmp_path / f"replay-{index}.json").touch()
    feed = Source({"workflow": "eval", "type": "glob", "pattern": str(tmp_path / "*.json")})
    store.report({**feed.poll(), "time": 110})
    assert store.report({"workflow": "eval", "done": 4, "time": 120})["eta_seconds"] is None
    assert store.report({"workflow": "eval", "done": 5, "time": 130})["eta_seconds"] == 1150
    store.report({"workflow": "eval", "done": 0, "total": 60, "unit": "prompts", "time": 140})
    assert store.report({"workflow": "eval", "done": 1, "time": 145})["eta_seconds"] is None
    assert store.report({"workflow": "eval", "done": 2, "time": 150})["eta_seconds"] == 290


def test_live_case_output_starts_a_pending_workflow(tmp_path):
    path = tmp_path / "typed.jsonl"
    path.write_text('{"id": "archived", "passed": true}\n')
    store = Store()
    store.report({"workflow": "typed", "status": "pending", "done": 0, "total": 3})
    feed = Source({"id": "typed:jsonl", "workflow": "typed", "type": "jsonl", "path": str(path),
                   "require": "id", "pass_field": "passed"})
    backfill = store.report(feed.poll())
    assert (backfill["status"], backfill["done"]) == ("pending", 1)

    with path.open("a") as stream:
        stream.write('{"id": "next", "passed": true}\n')
    live = store.report(feed.poll())
    assert (live["status"], live["done"], live["passed"]) == ("running", 2, 2)
    assert live["history"][-1][0] == live["rate_since"]

    with path.open("a") as stream:
        stream.write('{"id": "last", "passed": false}\n')
    completed = store.report(feed.poll())
    assert (completed["status"], completed["done"], completed["failed"]) == ("done", 3, 1)


def test_process_heartbeat_preserves_newer_reported_progress(tmp_path, monkeypatch):
    monkeypatch.setattr("training_suite.observatory.sources.alive", lambda _: True)
    path = tmp_path / "fit.jsonl"
    path.write_text('{"step": 1}\n')
    feed = Source({"id": "fit:jsonl", "workflow": "fit", "type": "jsonl", "path": str(path),
                   "require": "step", "total": 3, "process": "live-worker", "complete_on_total": False})
    store = Store()
    assert store.report(feed.poll())["done"] == 1

    store.report({"workflow": "fit", "done": 2, "status": "running"})
    feed.process_reported_at = time.monotonic() - 61
    heartbeat = feed.poll()
    assert heartbeat["status"] == "running"
    assert "done" not in heartbeat
    assert store.report(heartbeat)["done"] == 2

    path.write_text('{"step": 1}\n{"step": 2}\n{"step": 3}\n')
    assert store.report(feed.poll())["done"] == 3


def test_report_merges_progress_metrics_and_dedupes_log():
    store = Store()
    store.report({"workflow": "fit", "done": 1, "total": 4, "metrics": {"loss": 0.9}, "message": "go", "time": 10})
    store.report({"workflow": "fit", "done": 4, "metrics": {"loss": 0.5}, "message": "go", "time": 20})
    workflow = store.view()["workflows"]["fit"]
    assert workflow["status"] == "done" and workflow["metrics"]["loss"][-1][1] == 0.5
    assert len(workflow["log"]) == 1


def test_curriculum_stage_follows_linked_workflow_and_sums_estimates():
    store = Store()
    store.curriculum({"id": "c", "stages": [
        {"id": "a", "title": "A", "workflows": ["w"]}, {"id": "b", "title": "B", "estimate_minutes": 10}]})
    store.report({"workflow": "w", "done": 1, "total": 2})
    view = store.view()["curricula"][0]
    assert view["stages"][0]["status"] == "running"
    assert view["remaining_seconds"] == 600 and not view["remaining_complete"]


def test_curriculum_reload_keeps_live_stage_edits_at_the_same_revision(tmp_path, monkeypatch):
    definitions = tmp_path / "curricula"
    definitions.mkdir()
    monkeypatch.setattr(paths, "CURRICULA", definitions)
    monkeypatch.setenv("FTS_OBSERVATORY_STATE", str(tmp_path / "state"))
    path = definitions / "voice.json"
    definition = {"id": "voice", "revision": 1, "title": "Voice", "stages": [{"id": "capture", "title": "Capture"}]}
    path.write_text(json.dumps(definition))
    observatory = Observatory()
    observatory.store.stage("voice", "capture", status="done")
    observatory.load_curricula()
    assert observatory.store.view()["curricula"][0]["stages"][0]["status"] == "done"

    # The running daemon must discover a new stage even when an agent edits
    # the curriculum file without increasing its revision.
    same_revision = {**definition, "stages": [
        definition["stages"][0], {"id": "additional", "title": "Additional fit", "workflows": ["fit"]},
    ]}
    path.write_text(json.dumps(same_revision))
    observatory.store.report({"workflow": "fit", "status": "running", "done": 1, "total": 10})
    observatory.load_curricula()
    captured, additional = observatory.store.view()["curricula"][0]["stages"]
    assert captured["status"] == "done"
    assert additional["id"] == "additional"
    assert additional["status"] == "running"

    (definitions / "partial.json").write_text("{")
    revised = {**definition, "revision": 2, "stages": [
        {"id": "capture", "title": "Capture", "status": "done"}, {"id": "qualify", "title": "Qualification"},
    ]}
    path.write_text(json.dumps(revised))
    observatory.load_curricula()
    assert observatory.store.view()["curricula"][0]["stages"][-1]["id"] == "qualify"

    path.write_text(json.dumps(definition))
    observatory.load_curricula()
    assert observatory.store.view()["curricula"][0]["revision"] == 2


def test_summary_reports_unknown_eta_instead_of_zero():
    store = Store()
    store.curriculum({"id": "voice", "title": "Voice", "stages": [{"id": "fit", "title": "Fit", "status": "planned"}]})
    assert "ETA unavailable" in summary(store.view())


def test_curriculum_revision_preserves_the_active_validation_estimate(tmp_path, monkeypatch):
    now = 1000
    monkeypatch.setattr(time, "time", lambda: now)
    monkeypatch.setattr(paths, "CURRICULA", tmp_path)
    monkeypatch.setenv("FTS_OBSERVATORY_STATE", str(tmp_path / "state"))
    path = tmp_path / "voice.json"
    definition = {"id": "voice", "revision": 1, "stages": [{"id": "fit", "title": "Fit", "status": "waiting"}]}
    path.write_text(json.dumps(definition))
    observatory = Observatory()
    for step in range(1, 5):
        observatory.store.report({"workflow": "train", "curriculum": "voice", "stage": "fit",
                                  "done": step, "total": 5, "time": now - 40 + step * 10})
    observatory.store.stage("voice", "fit", remaining_minutes=3, remaining_workflow="train")

    now += 15
    definition["revision"] = 2
    definition["stages"][0]["note"] = "Final grouped validation"
    path.write_text(json.dumps(definition))
    observatory.load_curricula()
    [stage] = observatory.store.view()["curricula"][0]["stages"]
    assert stage["note"] == "Final grouped validation"
    assert stage["eta_kind"] == "revised-estimate"
    assert stage["estimated_workflow"] == "train"
    assert stage["left_seconds"] == 165

    observatory.store.stage("voice", "fit", remaining_minutes=2, remaining_workflow="train",
                            measured_remaining_seconds=45, note="Thirty voice clips remain")
    definition["revision"] = 3
    definition["stages"][0]["note"] = "Qualification waits for the selected checkpoint"
    path.write_text(json.dumps(definition))
    observatory.load_curricula()
    [stage] = observatory.store.view()["curricula"][0]["stages"]
    assert stage["note"] == "Thirty voice clips remain"
    assert stage["left_seconds"] == 120
    assert stage["eta_kind"] == "revised-live" and stage["eta_seconds"] == 45

    observatory.store.report({"workflow": "train", "status": "done"})
    [stage] = observatory.store.view()["curricula"][0]["stages"]
    assert stage["note"] == "Qualification waits for the selected checkpoint"

    definition["revision"] = 4
    definition["stages"][0]["status"] = "done"
    path.write_text(json.dumps(definition))
    observatory.load_curricula()
    [stage] = observatory.store.view()["curricula"][0]["stages"]
    assert stage["status"] == "done"
    assert "estimated_end" not in stage


def test_curricula_prioritize_live_jobs_and_keep_recent_runs_above_history():
    store = Store()
    now = time.time()
    for name in ("computer-use", "voice", "unstarted"):
        store.curriculum({"id": name, "stages": [{"id": "train"}]})
    store.report({"workflow": "old", "curriculum": "computer-use", "stage": "train", "status": "done",
                  "time": now - 120})
    store.report({"workflow": "fit", "curriculum": "voice", "stage": "train", "status": "running",
                  "time": now - 60})
    store.report({"workflow": "server", "curriculum": "computer-use", "stage": "train", "kind": "server",
                  "time": now})
    assert [row["id"] for row in store.view()["curricula"]] == ["voice", "computer-use", "unstarted"]

    store.report({"workflow": "fit", "status": "done", "time": now})
    view = store.view()["curricula"]
    assert not any(row["running"] for row in view)
    assert [row["id"] for row in view] == ["voice", "computer-use", "unstarted"]


def test_active_training_stays_on_first_page_during_device_qualification():
    store = Store()
    for name in ("repair", "voice"):
        store.curriculum({"id": name, "stages": [{"id": "active", "title": "Active"}]})
    store.report({"workflow": "repair", "curriculum": "repair", "stage": "active", "kind": "eval"})
    store.report({"workflow": "voice", "curriculum": "voice", "stage": "active", "kind": "train"})
    assert [row["id"] for row in store.view()["curricula"]] == ["voice", "repair"]


def test_jsonl_source_counts_passes_from_the_start_and_new_lines(tmp_path):
    log = tmp_path / "run.log"
    log.write_text('noise\n{"id": "a", "passed": true}\n{"id": "b", "passed": false}\n')
    source = Source({"workflow": "w", "type": "jsonl", "path": str(log), "require": "id", "pass_field": "passed"})
    event = source.poll()
    assert (event["done"], event["passed"], event["failed"]) == (2, 1, 1)
    assert source.poll() is None
    with log.open("a") as handle:
        handle.write('{"id": "c", "passed": true, "seconds": 4.5}\n')
    event = source.poll()
    assert event["done"] == 3 and event["metrics"]["seconds"] == 4.5


def test_attaching_an_archived_log_preserves_its_age(tmp_path):
    log = tmp_path / "finished.jsonl"
    log.write_text('{"id": "finished"}\n')
    os.utime(log, (100, 100))
    store = Store()
    source = Source({"workflow": "old", "type": "jsonl", "path": str(log), "total": 1})
    store.report(source.poll())
    workflow = store.view()["workflows"]["old"]
    assert workflow["updated"] == 100 and workflow["status"] == "done"

    archived = Source({"workflow": "old", "type": "regex", "path": str(log), "pattern": r"steps (?P<done>\d+)"})
    store.report(archived.poll())
    assert store.view()["workflows"]["old"]["updated"] == 100


def test_regex_source_reads_progress_and_metrics(tmp_path):
    log = tmp_path / "fit.log"
    log.write_text("step 3/10 loss 0.75\r step 4/10 loss 0.70\n")
    source = Source({"workflow": "fit", "type": "regex", "path": str(log),
                     "pattern": r"step (?P<done>\d+)/(?P<total>\d+) loss (?P<loss>[\d.]+)"})
    event = source.poll()
    assert (event["done"], event["total"], event["metrics"]["loss"]) == (4, 10, 0.70)


def test_regex_phase_waits_for_own_progress_and_completes_while_worker_lives(tmp_path, monkeypatch):
    from training_suite.observatory import sources

    monkeypatch.setattr(sources, "alive", lambda _: True)
    log = tmp_path / "fit.log"
    log.write_text("optimizer ready\n")
    source = Source({"workflow": "validation", "type": "regex", "path": str(log),
                     "process": "fit-worker", "start_on_progress": True,
                     "pattern": r"validation (?P<done>\d+)/(?P<total>\d+)"})
    assert source.poll()["status"] == "pending"
    with log.open("a") as handle:
        handle.write("validation 1/2\n")
    assert source.poll()["status"] == "running"
    with log.open("a") as handle:
        handle.write("validation 2/2\n")
    event = source.poll()
    assert (event["status"], event["done"], event["total"]) == ("done", 2, 2)
    assert source.poll() is None


def test_source_waits_for_explicit_completion_after_last_count(tmp_path):
    log = tmp_path / "fit.log"
    log.write_text("30/30 updates\n")
    spec = {"workflow": "fit", "type": "regex", "path": str(log), "complete_on_total": False,
            "pattern": r"^(?P<done>\d+)/(?P<total>\d+) updates"}
    store = Store()
    store.report({"workflow": "fit", "status": "running", "resources": ["gpu:1"]})
    progress = store.report(Source(spec).poll())
    assert progress["status"] == "running" and progress["done"] == 30
    assert progress["resources"] == ["gpu:1"]
    store.report({"workflow": "fit", "status": "done", "resources": []})
    assert store.report(Source(spec).poll())["status"] == "done"


def test_source_keeps_resource_tokens_and_skipped_workflow_terminal(tmp_path):
    log = tmp_path / "fit.log"
    log.write_text("2/10 updates\n")
    spec = {"id": "fit-log", "workflow": "fit", "type": "regex", "path": str(log),
            "pattern": r"^(?P<done>\d+)/(?P<total>\d+) updates",
            "resources": "gpu:2, lease:word-fit, path:/var/eval"}
    store = Store()
    state = store.report(Source(spec).poll())
    assert state["resources"] == ["gpu:2", "lease:word-fit", "path:/var/eval"]

    skipped = store.report({"workflow": "fit", "status": "skipped", "resources": []})
    assert skipped["status"] == "skipped"
    assert store.report(Source(spec).poll())["resources"] == []


def test_mcp_lists_tools_and_answers_without_a_daemon(monkeypatch):
    listed = mcp_server.respond({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    names = {tool["name"] for tool in listed["result"]["tools"]}
    assert {"observe_launch", "observe_report", "observe_attach", "observe_stage"} <= names
    monkeypatch.setattr(mcp_server.client, "ensure_running", lambda: False)
    monkeypatch.setattr(mcp_server.client, "call", lambda route, body=None, timeout=1.5: {"error": "unreachable"})
    answer = mcp_server.respond({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                 "params": {"name": "observe_report", "arguments": {"workflow": "w", "done": 1}}})
    assert answer["result"]["isError"] is True
    assert mcp_server.respond({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_room_excludes_ollama_and_leases():
    from training_suite.observatory.broker import available_mib

    gpu = {"total_mib": 81920, "used_mib": 30000, "leases": [{"mib": 40000}], "ollama": [{"mib": 12000}]}
    assert available_mib(gpu) == 81920 - 52000 - 1024
    gpu["used_mib"] = 70000
    assert available_mib(gpu) == 81920 - 70000 - 1024
    gpu["leases"] = [{"mib": 40000, "state": "revoking"}]
    assert available_mib(gpu) == 0
    gpu["leases"] = [{"mib": 40000, "state": "pending", "exclusive": True}]
    assert available_mib(gpu) == 0
    gpu["leases"][0]["exclusive"] = False
    assert available_mib(gpu) == 81920 - 70000 - 1024


def test_headroom_preserves_full_lane_and_lease_reservations():
    from training_suite.observatory.broker import reservation_headroom

    uuid = "GPU-test"
    lease = {"state": "active", "gpu_uuids": [uuid], "requested_mib": 16000, "capacity_mib": 81152,
             "exclusive": False, "cuda_processes": [f"10@{uuid}"]}
    lane = {"kind": "managed", "exclusive": False, "gpu_uuids": [uuid],
            "reserved_mib_by_gpu": {uuid: 59267}}
    detail = {"selected_gpu_ids": [uuid], "gpus": [{"uuid": uuid, "total_mib": 81920, "free_mib": 17268}],
              "leases": [lease], "parallel_pool": {"lanes": [lane]},
              "foreign_gpu_processes": {f"10@{uuid}": 9314}}
    gpu = {"uuid": uuid, "processes": [{"pid": 20, "command": "llama-server", "mib": 54558}]}

    assert reservation_headroom(detail, [gpu]) == {uuid: 4849}
    lease["state"] = "pending"
    assert reservation_headroom(detail, [gpu]) == {uuid: 0}
    detail["unregistered_gpu_quarantine"] = [uuid]
    assert reservation_headroom(detail, [gpu]) == {}
    assert reservation_headroom({}, [gpu]) == {}


def test_events_log_ollama_and_lease_changes():
    from training_suite.observatory.broker import Events

    events = Events()
    base = {"index": 0, "ollama": [], "leases": []}
    events.update([base], {})
    loaded = {"index": 0, "ollama": [{"name": "m", "mib": 9000}], "leases": [{"owner": "x", "mib": 100}]}
    texts = [e["text"] for e in events.update([loaded], {})]
    assert "GPU 0: Ollama loaded m (9000 MiB)" in texts and "GPU 0: lease x took 100 MiB" in texts
    texts = [e["text"] for e in events.update([base], {})]
    assert "GPU 0: Ollama unloaded m" in texts and "GPU 0: lease x released" in texts


def test_stage_links_reported_workflows_and_splits_measured_from_planned():
    from training_suite.observatory.store import Store

    store = Store()
    store.curriculum({"id": "c", "stages": [{"id": "a", "estimate_minutes": 10}, {"id": "b", "estimate_minutes": 20}]})
    view = store.view()["curricula"][0]
    assert view["planned_seconds"] == 1800 and view["measured_seconds"] == 0 and view["running"] == []
    store.report({"workflow": "w", "curriculum": "c", "stage": "a", "done": 1, "total": 10, "time": time.time() - 60})
    view = store.view()["curricula"][0]
    stage = view["stages"][0]
    assert stage["workflows"] == ["w"] and stage["status"] == "running" and view["running"] == ["w"]
    assert stage["eta_kind"] == "estimate-elapsed" and stage["left_seconds"] <= 540  # estimate minus time run
    assert view["idle_since"] is None


def test_revised_stage_eta_starts_when_reported_and_survives_restart(tmp_path, monkeypatch):
    now = 1000
    monkeypatch.setattr(time, "time", lambda: now)
    snapshot = tmp_path / "state.json"
    store = Store(snapshot)
    store.curriculum({"id": "c", "stages": [{"id": "a", "estimate_minutes": 5}]})
    for step in range(4):
        store.report({"workflow": "w", "curriculum": "c", "stage": "a",
                      "done": step, "total": 10, "time": 500 + step * 10})
    store.stage("c", "a", remaining_minutes=4)
    state = store.view()["curricula"][0]
    assert state["remaining_seconds"] == state["planned_seconds"] == 240
    assert state["stages"][0]["eta_kind"] == "revised-estimate"
    now += 30
    restored = Store(snapshot)
    assert restored.view()["curricula"][0]["remaining_seconds"] == 210
    restored.stage("c", "a", remaining_minutes=0)
    assert restored.view()["curricula"][0]["stages"][0]["eta_kind"] == "measured"


def test_workflow_estimate_applies_only_to_the_named_phase(monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 1000)
    store = Store()
    store.curriculum({"id": "voice", "title": "Voice", "stages": [{"id": "eval", "title": "Evaluate"}]})
    for workflow, status in (("render", "running"), ("score", "pending")):
        store.report({"workflow": workflow, "curriculum": "voice", "stage": "eval", "status": status})
    for step in range(4):
        store.report({"workflow": "render", "done": step, "total": 10, "time": 960 + step * 10})
    store.stage("voice", "eval", remaining_minutes=4, remaining_workflow="render")
    state = store.view()
    curriculum = state["curricula"][0]
    assert curriculum["remaining_seconds"] == curriculum["planned_seconds"] == 240
    assert not curriculum["remaining_complete"]
    assert not any("eta" in line for line in summary(state).splitlines() if "[running] render" in line)

    store.report({"workflow": "render", "status": "done", "done": 10})
    for step in range(4):
        store.report({"workflow": "score", "status": "running", "done": step, "total": 10,
                      "time": 1000 + step * 10})
    curriculum = store.view()["curricula"][0]
    assert curriculum["stages"][0]["eta_kind"] == "measured"
    assert curriculum["remaining_seconds"] == curriculum["measured_seconds"] == 70
    assert curriculum["planned_seconds"] == 0


def test_mixed_revision_counts_down_live_phase_before_planned_phase(tmp_path, monkeypatch):
    now = 1000
    monkeypatch.setattr(time, "time", lambda: now)
    snapshot = tmp_path / "state.json"
    store = Store(snapshot)
    store.curriculum({"id": "voice", "title": "Voice", "stages": [{"id": "fit", "title": "Fit"}]})
    store.report({"workflow": "fit", "curriculum": "voice", "stage": "fit", "status": "running"})
    store.stage("voice", "fit", remaining_minutes=3, remaining_workflow="fit", measured_remaining_seconds=75)

    now += 20
    store = Store(snapshot)
    [curriculum] = store.view()["curricula"]
    assert curriculum["remaining_seconds"] == 160
    assert curriculum["measured_seconds"] == 55
    assert curriculum["planned_seconds"] == 105

    now += 60
    [curriculum] = store.view()["curricula"]
    assert curriculum["remaining_seconds"] == curriculum["planned_seconds"] == 100
    assert curriculum["measured_seconds"] == 0

    store.stage("voice", "fit", remaining_minutes=2, remaining_workflow="fit")
    [stage] = store.view()["curricula"][0]["stages"]
    assert stage["eta_kind"] == "revised-estimate"


def test_expired_revised_estimate_falls_back_to_live_progress(monkeypatch):
    now = 1000
    monkeypatch.setattr(time, "time", lambda: now)
    store = Store()
    store.curriculum({"id": "voice", "stages": [{"id": "eval"}]})
    store.stage("voice", "eval", remaining_minutes=1, remaining_workflow="render")
    now += 75
    for step in range(4):
        store.report({"workflow": "render", "curriculum": "voice", "stage": "eval",
                      "done": step, "total": 10, "time": now - 30 + step * 10})
    curriculum = store.view()["curricula"][0]
    assert curriculum["stages"][0]["eta_kind"] == "measured"
    assert curriculum["remaining_seconds"] == curriculum["measured_seconds"] == 70


def test_unmeasured_diagnostic_preserves_partial_training_eta(monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 300)
    store = Store()
    store.curriculum({"id": "c", "title": "Voice", "stages": [{"id": "fit", "title": "Fit"}]})
    for step in range(4):
        store.report({"workflow": "train", "curriculum": "c", "stage": "fit", "kind": "train",
                      "done": step, "total": 10, "time": 100 + step * 10})
    store.report({"workflow": "audit", "curriculum": "c", "stage": "fit", "kind": "eval",
                  "status": "running"})
    view = store.view()
    curriculum = view["curricula"][0]
    stage = curriculum["stages"][0]
    assert stage["eta_seconds"] == curriculum["measured_seconds"] == 70
    assert stage["eta_partial"] and not curriculum["remaining_complete"]
    assert "(partial estimate)" in summary(view)

    store.report({"workflow": "audit", "status": "done"})
    curriculum = store.view()["curricula"][0]
    assert not curriculum["stages"][0]["eta_partial"]
    assert curriculum["remaining_complete"]


def test_parallel_stage_estimates_use_the_longest_active_path(monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 1000)
    store = Store()
    store.curriculum({"id": "voice", "stages": [{"id": "render"}, {"id": "other-render"},
                                                   {"id": "review", "estimate_minutes": 2}]})
    for stage, total in (("render", 10), ("other-render", 6)):
        for step in range(4):
            store.report({"workflow": stage, "curriculum": "voice", "stage": stage,
                          "done": step, "total": total, "time": 970 + step * 10})
    curriculum = store.view()["curricula"][0]
    assert curriculum["measured_seconds"] == 70
    assert curriculum["planned_seconds"] == 120
    assert curriculum["remaining_seconds"] == 190



def test_longer_unmeasured_parallel_stage_retains_live_fit_eta(monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 1000)
    store = Store()
    store.curriculum({"id": "voice", "stages": [
        {"id": "fit"}, {"id": "capture", "estimate_minutes": 3},
        {"id": "review", "estimate_minutes": 2},
    ]})
    for step in range(4):
        store.report({"workflow": "fit", "curriculum": "voice", "stage": "fit", "kind": "train",
                      "done": step, "total": 10, "time": 970 + step * 10})
    store.report({"workflow": "capture", "curriculum": "voice", "stage": "capture",
                  "status": "running", "time": 1000})
    curriculum = store.view()["curricula"][0]
    assert curriculum["remaining_seconds"] == 300
    assert curriculum["measured_seconds"] == 70
    assert curriculum["planned_seconds"] == 230


def test_running_eta_is_partial_while_linked_scoring_is_pending(monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 1000)
    store = Store()
    store.curriculum({"id": "voice", "stages": [{"id": "eval"}]})
    store.report({"workflow": "score", "curriculum": "voice", "stage": "eval", "status": "pending"})
    for step in range(4):
        store.report({"workflow": "render", "curriculum": "voice", "stage": "eval",
                      "done": step, "total": 10, "time": 970 + step * 10})
    curriculum = store.view()["curricula"][0]
    assert curriculum["stages"][0]["eta_partial"]
    assert curriculum["remaining_seconds"] == 70 and not curriculum["remaining_complete"]

    store.report({"workflow": "score", "status": "done"})
    curriculum = store.view()["curricula"][0]
    assert not curriculum["stages"][0]["eta_partial"]
    assert curriculum["remaining_complete"]


def test_partial_preparation_eta_is_preserved_inside_a_longer_stage_plan(monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 1000)
    store = Store()
    store.curriculum({"id": "voice", "stages": [{"id": "fit", "estimate_minutes": 3}]})
    store.report({"workflow": "train", "curriculum": "voice", "stage": "fit", "status": "pending"})
    for step in range(4):
        store.report({"workflow": "prepare", "curriculum": "voice", "stage": "fit",
                      "done": step, "total": 5, "time": 970 + step * 10})
    curriculum = store.view()["curricula"][0]
    assert curriculum["stages"][0]["eta_seconds"] == 20
    assert curriculum["remaining_seconds"] == curriculum["stages"][0]["left_seconds"] == 150
    assert (curriculum["measured_seconds"], curriculum["planned_seconds"]) == (20, 130)
    assert not curriculum["remaining_complete"]
    assert curriculum["stages"][0]["eta_kind"] == "estimate-elapsed"

    store.report({"workflow": "prepare", "status": "done"})
    for step in range(4):
        store.report({"workflow": "train", "status": "running", "done": step, "total": 15,
                      "time": 1000 + step * 5})
    curriculum = store.view()["curricula"][0]
    assert curriculum["remaining_seconds"] == curriculum["measured_seconds"] == 60
    assert curriculum["stages"][0]["eta_kind"] == "measured"


def test_live_rate_omits_time_waiting_for_a_workflow(tmp_path):
    snapshot = tmp_path / "state.json"
    store = Store(snapshot)
    store.report({"workflow": "w", "status": "waiting", "done": 27, "total": 32, "time": 100})
    store.report({"workflow": "w", "status": "running", "time": 800})
    store.report({"workflow": "w", "log": "loading model", "time": 801})
    first = store.report({"workflow": "w", "done": 28, "time": 810})
    assert first["eta_seconds"] is None and first["eta_samples"] == 0
    store.report({"workflow": "w", "done": 29, "time": 814})
    store.save()
    resumed = Store(snapshot)
    measured = resumed.report({"workflow": "w", "done": 30, "time": 818})
    assert measured["eta_seconds"] == 8 and measured["eta_samples"] == 2


def test_failed_stage_no_longer_counts_its_old_estimate():
    store = Store()
    store.curriculum({"id": "c", "stages": [
        {"id": "failed", "status": "failed", "estimate_minutes": 10},
        {"id": "planned", "estimate_minutes": 5},
    ]})
    view = store.view()["curricula"][0]
    assert view["remaining_seconds"] == 300
    assert not view["remaining_complete"]
    assert "left_seconds" not in view["stages"][0]


def test_waiting_gate_survives_completed_diagnostics():
    store = Store()
    store.curriculum({"id": "voice", "stages": [{"id": "qualify", "status": "waiting"}]})
    job = {"workflow": "diagnostic", "curriculum": "voice", "stage": "qualify"}
    store.report({**job, "status": "running"})
    assert store.view()["curricula"][0]["stages"][0]["status"] == "running"
    store.report({**job, "status": "done"})
    store.report({**job, "workflow": "old-attempt", "status": "failed"})
    store.report({**job, "workflow": "live-service", "kind": "server", "status": "running"})
    assert store.view()["curricula"][0]["stages"][0]["status"] == "waiting"
    store.stage("voice", "qualify", status="done")
    assert store.view()["curricula"][0]["stages"][0]["status"] == "done"


def test_queued_gpu_stages_keep_their_planned_time_until_admission(monkeypatch):
    now = 1000
    monkeypatch.setattr(time, "time", lambda: now)
    store = Store()
    store.curriculum({"id": "voice", "stages": [
        {"id": "fit", "status": "waiting", "estimate_minutes": 20},
        {"id": "eval", "status": "waiting", "estimate_minutes": 10},
    ]})
    for stage in ("fit", "eval"):
        store.report({"workflow": stage, "curriculum": "voice", "stage": stage, "status": "waiting"})

    now += 100
    queued = store.view()["curricula"][0]
    assert [stage["status"] for stage in queued["stages"]] == ["waiting", "waiting"]
    assert queued["planned_seconds"] == 1800
    assert not queued["remaining_complete"]

    store.report({"workflow": "fit", "status": "running"})
    now += 20
    admitted = store.view()["curricula"][0]
    fit, evaluation = admitted["stages"]
    assert fit["status"] == "running"
    assert fit["started"] == 1100 and fit["left_seconds"] == 1180
    assert evaluation["status"] == "waiting" and evaluation["left_seconds"] == 600
    assert admitted["remaining_seconds"] == 1780


def test_reattaching_finished_feed_preserves_activity_time(tmp_path):
    snapshot = tmp_path / "snapshot.json"
    store = Store(snapshot)
    store.report({"workflow": "previous", "status": "done", "done": 5, "total": 5, "time": 100})
    store.save()
    restored = Store(snapshot)
    previous = restored.report({"workflow": "previous", "done": 5, "total": 5,
                                "backfill": True, "time": 300})
    assert previous["updated"] == 100
    current = restored.report({"workflow": "previous", "done": 5, "total": 8,
                               "status": "running", "time": 330})
    assert current["updated"] == 330


def test_retry_log_cannot_change_an_explicitly_failed_attempt(tmp_path):
    snapshot = tmp_path / "snapshot.json"
    log = tmp_path / "progress.log"
    log.write_text("1/4\n")
    spec = {"id": "fit:regex", "workflow": "fit", "type": "regex", "path": str(log),
            "pattern": r"(?P<done>\d+)/(?P<total>\d+)", "resources": ["gpu:2"], "complete_on_total": False}
    store = Store(snapshot)
    source = Source(spec)
    store.report(source.poll())
    store.report({"workflow": "fit", "status": "failed", "done": 1, "resources": [], "time": 100})
    store.save()

    log.rename(tmp_path / "failed.log")
    log.write_text("4/4\n")
    restored = Store(snapshot)
    restored.report(Source(spec).poll())
    finished = restored.view()["workflows"]["fit"]
    assert (finished["status"], finished["done"], finished["resources"], finished["updated"]) == ("failed", 1, [], 100)

    restored.report({"workflow": "fit", "status": "running", "done": 0})
    resumed = restored.report(Source(spec).poll())
    assert (resumed["status"], resumed["done"], resumed["resources"]) == ("running", 4, ["gpu:2"])


def test_log_aliases_reach_the_log_and_unknown_keys_come_back():
    from training_suite.observatory.store import Store

    store = Store()
    result = store.report({"workflow": "w", "log": "lease refused", "colour": "red"})
    assert result["log"][-1][1] == "lease refused" and result["ignored"] == ["colour"]


def test_jsonl_unique_counts_distinct_ids(tmp_path):
    from training_suite.observatory.sources import Source

    log = tmp_path / "a.log"
    log.write_text('{"id": "s1", "passed": true}\n{"id": "s1", "passed": false}\n{"id": "s2", "passed": false}\n')
    event = Source({"id": "x", "workflow": "x", "type": "jsonl", "path": str(log), "unique": "id",
                    "pass_field": "passed"}).poll()
    assert event["done"] == 2 and event["passed"] == 1 and event["failed"] == 2


def test_server_workflows_do_not_blank_a_stage_eta():
    from training_suite.observatory.store import Store

    store = Store()
    store.curriculum({"id": "c", "stages": [{"id": "a", "estimate_minutes": 10}]})
    start = time.time() - 300
    for i in range(4):
        store.report({"workflow": "w", "curriculum": "c", "stage": "a", "done": i, "total": 10, "time": start + 60 * i})
    store.report({"workflow": "srv", "curriculum": "c", "stage": "a", "kind": "server"})
    stage = store.view()["curricula"][0]["stages"][0]
    assert stage["eta_kind"] == "measured" and stage["eta_seconds"] > 0


def test_a_source_whose_process_never_ran_is_pending(tmp_path):
    from training_suite.observatory.sources import Source

    event = Source({"id": "x", "workflow": "x", "type": "jsonl", "path": str(tmp_path / "none.log"),
                    "process": "[n]o-such-process-anywhere"}).poll()
    assert event["status"] == "pending"


def test_a_running_process_source_refreshes_without_adding_progress(monkeypatch):
    from training_suite.observatory import sources

    clock = 10_000
    running = True
    monkeypatch.setattr(sources.time, "time", lambda: clock)
    monkeypatch.setattr(sources.time, "monotonic", lambda: clock)
    monkeypatch.setattr(sources, "alive", lambda _pattern: running)
    store = Store()
    source = sources.Source({"id": "service", "workflow": "service", "type": "process",
                             "process": "test-service", "kind": "server"})
    store.report(source.poll())
    clock += 1
    assert source.poll() is None

    clock += 900
    store.report(source.poll())
    view = store.view()["workflows"]["service"]
    assert view["status"] == "running"
    assert view["updated"] == clock
    assert view["history"] == []

    running = False
    store.report(source.poll())
    assert store.view()["workflows"]["service"]["status"] == "done"


def test_a_file_feed_stays_active_between_phases_when_its_process_is_live(tmp_path, monkeypatch):
    from training_suite.observatory import sources

    clock = 10_000
    monkeypatch.setattr(sources.time, "time", lambda: clock)
    monkeypatch.setattr(sources.time, "monotonic", lambda: clock)
    monkeypatch.setattr(sources, "alive", lambda _pattern: True)
    path = tmp_path / "audio.jsonl"
    path.write_text('{"id": "heard"}\n')
    source = Source({"id": "audio:jsonl", "workflow": "audio", "type": "jsonl", "path": str(path),
                     "require": "id", "process": "evaluating", "total": 2, "complete_on_total": False})
    store = Store()
    first = store.report(source.poll())
    clock += 10
    assert source.poll() is None
    clock += 900
    live = store.report(source.poll())

    assert (live["status"], live["updated"], live["done"]) == ("running", clock, 1)
    assert live["history"] == first["history"]
    assert live["eta_samples"] == first["eta_samples"] == 0


def test_process_backed_validation_completes_at_its_count(tmp_path, monkeypatch):
    from training_suite.observatory import sources

    running = True
    monkeypatch.setattr(sources, "alive", lambda _pattern: running)
    path = tmp_path / "steps.jsonl"
    path.write_text('{"validation_groups": {"acoustic": 1.4}}\n')
    spec = {"workflow": "validation", "type": "jsonl", "path": str(path),
            "require": "validation_groups", "process": "trainer", "total": 2, "on_exit": "failed"}
    completed = Source(spec)
    interrupted = Source(spec)
    assert completed.poll()["status"] == interrupted.poll()["status"] == "running"

    running = False
    assert interrupted.poll()["status"] == "failed"

    running = True
    with path.open("a") as handle:
        handle.write('{"validation_groups": {"acoustic": 1.1}}\n')
    event = completed.poll()
    assert (event["done"], event["status"]) == (2, "done")

    running = False
    assert completed.poll() is None
    archived = Source(spec).poll()
    assert (archived["done"], archived["status"]) == (2, "done")


def test_dashboard_large_archive_uses_bounded_searchable_pages():
    from training_suite.observatory.dashboard import dashboard_view

    store = Store()
    store.curriculum({"id": "voice", "title": "Voice", "stages": [
        {"id": str(i), "title": f"Stage {i}", "status": "done"} for i in range(1200)
    ] + [{"id": "current", "title": "Current", "status": "running"},
         {"id": "next", "title": "Next", "status": "planned", "estimate_minutes": 10}]})
    store.curriculum({"id": "upload", "title": "Upload", "stages": [{"id": "upload", "title": "Upload"}]})
    for i in range(6000):
        store.report({"workflow": f"archived-{i}", "curriculum": "voice", "stage": str(i % 1200),
                      "status": "done", "message": "Recorded result"})
    store.report({"workflow": "eval", "curriculum": "voice", "stage": "current", "kind": "eval",
                  "status": "running", "done": 1, "total": 10, "resources": ["gpu:1"]})
    store.report({"workflow": "old-server", "curriculum": "voice", "stage": "0", "kind": "server", "status": "running"})
    store.report({"workflow": "upload", "curriculum": "upload", "stage": "upload", "kind": "deploy", "status": "running"})
    store.report({"workflow": "loose", "status": "running"})
    state = {**store.view(), "resources": {}}
    view = dashboard_view(state, {})
    assert view["runs"][0]["id"] == "voice"
    [voice] = view["curricula"]
    assert voice["stage_counts"]["total"] == 1202 and voice["stage_counts"]["done"] == 1200
    assert [s["id"] for s in voice["active_stages"]] == ["current"]
    assert voice["next_stage"]["id"] == "next"
    assert len(voice["stages"]) <= 20
    assert view["pages"]["history"]["total"] == 6000
    assert len(view["pages"]["history"]["ids"]) == 12
    assert len(view["workflows"]) < 200
    assert "upload" not in view["workflows"]
    assert dashboard_view(state, {"run": "voice", "history_q": "archived-1234"})["pages"]["history"]["ids"] == ["archived-1234"]
    assert dashboard_view(state, {"run": "voice", "history": "999999"})["pages"]["history"]["page"] == 499
    assert dashboard_view(state, {"run": "upload"})["pages"]["current"]["ids"] == ["upload"]
    assert dashboard_view(state, {"run": "__other__"})["pages"]["current"]["ids"] == ["loose"]
    assert len(state["workflows"]) == 6004


def test_process_monitor_accepts_legacy_pattern_and_recovers_after_restart(tmp_path, monkeypatch):
    from training_suite.observatory.sources import Watcher

    store = Store()
    now = time.time() - 100
    store.report({"workflow": "old-monitor", "status": "running", "time": now})
    monkeypatch.setattr("training_suite.observatory.sources.alive", lambda pattern: False)
    watcher = Watcher(store, tmp_path / "sources.json")
    source_id = watcher.attach({"workflow": "old-monitor", "type": "process", "pattern": "^previous-worker$"})
    event = watcher.sources[source_id].poll()
    assert event["status"] == "done"
    assert event["backfill"] is True
    assert store.report(event)["status"] == "done"


def test_duration_has_seconds_and_never_rounds_into_sixty_minutes():
    from training_suite.observatory.summary import duration

    assert duration(3599) == "59m 59s"
    assert duration(3661) == "1h 01m 01s"


def test_audition_discovers_latest_sealed_checkpoint(tmp_path):
    from training_suite.observatory import audition

    def seal(path, *files):
        path.write_text(''.join(f'{audition.digest(file)}  {file}\n' for file in files))

    source = tmp_path / 'source'
    source.mkdir()
    model = tmp_path / 'model'
    model.mkdir()
    audit = source / 'model-audit.json'
    audit.write_text('{}')
    (source / 'model.path').write_text(str(model))
    seal(source / 'inputs.sha256', audit, source / 'model.path')
    seal(source / 'evidence.sha256', source / 'inputs.sha256')
    fit = tmp_path / 'native-hift-band-waveform-fit.test'
    fit.mkdir()
    weights = fit / 'context-correction.safetensors'
    weights.write_bytes(b'pinned correction')
    plan = {'model': {'channels': 80}, 'geometry': {'packet_frames': 16}, 'strengths': {'half': .5, 'full': 1.},
            'source_fit': str(source), 'source_fit_evidence_sha256': audition.digest(source / 'evidence.sha256'),
            'source_model_audit_sha256': audition.digest(audit)}
    registration = fit / 'registration.json'
    registration.write_text(json.dumps(plan))
    result = fit / 'fit.json'
    result.write_text(json.dumps({'checkpoint_sha256': audition.digest(weights),
                                  'registration_sha256': audition.digest(registration), 'optimizer_updates': 95}))
    seal(fit / 'evidence.sha256', weights, registration, result)
    newer = tmp_path / 'newer-unfinished'
    newer.mkdir()
    (newer / weights.name).write_bytes(b'in-progress weights')
    snapshot = tmp_path / 'monitor' / 'snapshot'
    snapshot.mkdir(parents=True)
    interim = snapshot / weights.name
    interim.write_bytes(b'older optimizer group copied later')
    interim_registration = snapshot / 'registration.json'
    interim_registration.write_text(json.dumps({**plan, 'actual_optimizer_registration_sha256': audition.digest(registration)}))
    interim_result = snapshot / 'fit.json'
    interim_result.write_text(json.dumps({'checkpoint_sha256': audition.digest(interim),
                                          'registration_sha256': audition.digest(interim_registration),
                                          'actual_optimizer_groups': 24}))
    seal(snapshot / 'evidence.sha256', interim, interim_registration, interim_result, registration)
    checkpoint = audition.latest_checkpoint(tmp_path)
    assert checkpoint['id'] == audition.digest(weights)
    assert checkpoint['updates'] == 95 and checkpoint['strengths'] == [0., .5, 1.]
    weights.write_bytes(b'changed weights')
    assert audition.latest_checkpoint(tmp_path)['id'] == audition.digest(interim)
    interim.write_bytes(b'changed interim weights')
    assert audition.latest_checkpoint(tmp_path) is None


def test_audition_rejects_stale_pin_and_serializes_generation(tmp_path, monkeypatch):
    import pytest
    from types import SimpleNamespace
    from training_suite.observatory import audition

    monkeypatch.setattr(audition.paths, 'state_dir', lambda: tmp_path)
    checkpoint = {'id': 'a' * 64, 'label': 'test', 'trained_at': 10, 'status': 'candidate',
                  'updates': 10, 'training_cases': 100, 'strengths': [0., .5], 'affect_sha256': 'b' * 64}
    monkeypatch.setattr(audition, 'latest_checkpoint', lambda: checkpoint)
    calls = []
    monkeypatch.setattr(audition.subprocess, 'Popen', lambda *a, **kw: calls.append(a) or SimpleNamespace(pid=12345))
    valid = {'text': '[affect=joy:light] Good morning.', 'strength': .5, 'checkpoint': checkpoint['id'], 'seed': 123}
    with pytest.raises(ValueError, match='changed'):
        audition.start({**valid, 'checkpoint': 'old'})
    with pytest.raises(ValueError, match='registered correction strength'):
        audition.start({**valid, 'strength': 9})
    with pytest.raises(ValueError, match='unsupported markup'):
        audition.start({**valid, 'text': '<script>hi</script>'})
    status = audition.start(valid)
    assert status['status'] == 'queued' and status['seed'] == 123
    assert len(calls) == 1
    with pytest.raises(ValueError, match='already generating'):
        audition.start(valid)
    assert len(calls) == 1
    with pytest.raises(ValueError, match='identifier'):
        audition.audio_file('../other')


def test_explicit_waiting_queue_eta_overlaps_other_active_work(tmp_path, monkeypatch):
    now = 1000
    monkeypatch.setattr(time, "time", lambda: now)
    snapshot = tmp_path / "state.json"
    store = Store(snapshot)
    store.curriculum({"id": "port", "stages": [
        {"id": "qualify", "estimate_minutes": 2},
        {"id": "publish", "status": "waiting", "estimate_minutes": 25},
    ]})
    store.report({"workflow": "qualify", "curriculum": "port", "stage": "qualify", "status": "running"})
    store.report({"workflow": "publish", "curriculum": "port", "stage": "publish", "status": "waiting"})
    store.stage("port", "publish", remaining_minutes=5, measured_remaining_seconds=180,
                remaining_includes_wait=True)
    view = store.view()["curricula"][0]
    assert view["stages"][1]["status"] == "waiting"
    assert view["stages"][1]["eta_kind"] == "revised-live"
    assert view["timed_waiting"]
    assert view["remaining_seconds"] == 300
    assert view["measured_seconds"] == 180 and view["planned_seconds"] == 120
    now += 20
    restored = Store(snapshot)
    assert restored.view()["curricula"][0]["remaining_seconds"] == 280
    restored.stage("port", "publish", remaining_minutes=4, measured_remaining_seconds=120,
                   remaining_includes_wait=True)
    updated = restored.view()["curricula"][0]
    assert updated["remaining_seconds"] == 240
    assert updated["measured_seconds"] == 120 and updated["planned_seconds"] == 120
    restored.report({"workflow": "qualify", "status": "done"})
    waiting_only = restored.view()["curricula"][0]
    assert waiting_only["timed_waiting"] and waiting_only["remaining_seconds"] == 240


def test_http_stage_report_forwards_queue_inclusive_revision():
    from http.server import ThreadingHTTPServer
    from threading import Thread
    from types import SimpleNamespace
    from urllib.request import Request, urlopen
    from training_suite.observatory.server import handler

    store = Store()
    store.curriculum({"id": "port", "stages": [{"id": "publish", "estimate_minutes": 20}]})
    store.report({"workflow": "publish", "curriculum": "port", "stage": "publish", "status": "waiting"})
    observatory = SimpleNamespace(store=store, watcher=None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(observatory))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        body = {"curriculum": "port", "stage": "publish", "status": "waiting",
                "remaining_minutes": 5, "remaining_includes_wait": True,
                "measured_remaining_seconds": 180}
        url = f"http://127.0.0.1:{server.server_port}/api/stage"
        request = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=5) as response:
            assert json.load(response)["ok"]
        view = store.view()["curricula"][0]
        assert view["timed_waiting"]
        assert 298 <= view["remaining_seconds"] <= 300
        assert view["stages"][0]["eta_kind"] == "revised-live"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
