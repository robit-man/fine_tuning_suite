from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import importlib
from io import StringIO
import json
from pathlib import Path

import pytest


@pytest.fixture
def horizon(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(root))
    return importlib.import_module("prepare_tool_horizon"), importlib.import_module("score_tool_horizon")


def test_frozen_horizon_reaches_each_registered_cohort(horizon):
    panel, _ = horizon
    rows = panel.freeze(72)
    assert rows == panel.freeze(72)
    assert len({row["id"] for row in rows}) == 160
    assert Counter(row["horizon"] for row in rows) == {"short": 40, "medium": 40, "long": 40, "recovery": 40}
    assert {len(row["turns"]) for row in rows if row["horizon"] == "long"} == {6}
    assert sum(any(turn.get("restart_before") for turn in row["turns"]) for row in rows) == 20
    assert sum(any(turn.get("interrupt_pending") for turn in row["turns"]) for row in rows) == 10


def test_exact_end_state_still_requires_native_effect_and_audible_review(horizon):
    panel, scorer = horizon
    planned = panel.turn("Write a note and report it.", panel.write("note.txt", "linen flag"), spoken=["linen flag"])
    expected = scorer.digest(b"linen flag")
    observed = {
        "generation": 1, "commit_count": 1, "completed_playback": True, "speaker_sha256": "speaker",
        "executions": [{"dispatch_id": "first", "tool": "workspace_file", "model_native": True, "generation": 1,
                        "dispatch_after_commit": True, "resolved_workspace_path": "note.txt", "status": "ok",
                        "arguments": {"action": "write", "path": "note.txt", "content": "linen flag"},
                        "result": {"sha256": expected}, "independent_file_sha256": expected}],
    }
    review = {"reviewer": "reviewer", "speaker_sha256": "speaker", "facts_verified": ["linen flag"],
              "no_conflicting_facts": True}
    assert scorer.match_turn(planned, observed, review) == ([], Counter({("workspace_file", "ok"): 1}))
    assert "missing_independent_audible_review" in scorer.match_turn(planned, observed, None)[0]
    observed["executions"][0]["dispatch_after_commit"] = False
    assert "dispatch_outside_current_commit" in scorer.match_turn(planned, observed, review)[0]


def test_horizon_gate_distinguishes_locked_failure_from_missing_listening(horizon):
    _, scorer = horizon
    issues = [[], ["turn_1:missing_independent_audible_review", "turn_2:missing_independent_audible_review"],
              ["missing_attempt"], ["turn_1:missing_independent_audible_review", "wrong_or_missing_independent_end_state"]]
    rows = [{"case": str(index), "template_cluster": str(index // 2), "attempt_recorded": index != 2,
             "passed": not faults, "issues": faults} for index, faults in enumerate(issues)]
    possible = scorer.horizon_bounds(rows, minimum=4, threshold=0.75)
    assert possible["gate_result"] == "pending"
    assert possible["possible_final_rate"] == [0.25, 0.75]
    assert possible["awaiting_only_independent_listening"] == 1
    assert possible["uncaptured"] == 1
    assert possible["definitive_failures"] == 1

    rows[2].update(attempt_recorded=True, issues=["turn_1:missing_completed_speaker_capture"])
    locked = scorer.horizon_bounds(rows, minimum=4, threshold=0.75)
    assert locked["gate_result"] == "failed"
    assert locked["maximum_possible_passes"] == 2
    assert locked["possible_final_rate"] == [0.25, 0.5]
    rows[1].update(passed=True, issues=[])
    rows[2].update(passed=True, issues=[])
    assert scorer.horizon_bounds(rows, minimum=4, threshold=0.75)["gate_result"] == "passed"


def test_cancelled_mutation_requires_independent_post_cancellation_state(horizon):
    panel, scorer = horizon
    planned = panel.turn("Write the note.", panel.write("note.txt", "paper boat"),
                         hold_before_effect=True, cancellation_forbids=["note.txt"])
    observed = {"generation": 1, "commit_count": 1, "cancelled_while_pending": True, "previous_audio_drained": True,
                "executions": [{"dispatch_id": "first", "tool": "workspace_file", "model_native": True,
                                "generation": 1, "dispatch_after_commit": True, "resolved_workspace_path": "note.txt",
                                "status": "cancelled", "arguments": {"action": "write", "content": "paper boat"}}]}
    assert "missing_post_cancellation_workspace" in scorer.match_turn(planned, observed, None)[0]
    observed["workspace_sha256_after"] = {"note.txt": "changed"}
    assert "cancelled_write_reached_workspace" in scorer.match_turn(planned, observed, None)[0]
    observed["workspace_sha256_after"] = {}
    assert scorer.match_turn(planned, observed, None) == ([], Counter({("workspace_file", "cancelled"): 1}))


def test_caller_corpus_requires_matching_prompt_and_pcm_bytes(horizon, tmp_path):
    _, scorer = horizon
    prompt = "Read the note."
    key = scorer.digest(prompt.encode())
    pcm = b"\x00\x00\x01\x00"
    capture = tmp_path / f"{key}.pcm"
    capture.write_bytes(pcm)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"turns": [{"id": "task", "utterances": [
        {"prompt_sha256": key, "pcm_sha256": scorer.digest(pcm)},
    ]}]}))
    tasks = [{"id": "task", "turns": [{"prompt": prompt}]}]
    assert "task" in scorer.load_audio_inventory(tasks, path)
    capture.write_bytes(b"changed")
    with pytest.raises(ValueError, match="caller PCM differs"):
        scorer.load_audio_inventory(tasks, path)


def test_portal_keeps_cancelled_writes_pending_and_allows_the_correction(horizon, tmp_path):
    portal = importlib.import_module("tool_horizon_portal")
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    rows = []

    def provider(_session, name, args):
        assert name == "workspace_file"
        path = Path(args["path"])
        path.write_text(args["content"])
        return {"path": str(path)}

    scope = portal.WorkspaceScope(workspace, provider, rows.append, hold_timeout=3)
    hold = portal.HeldCall("write", "note.txt", before_effect=True)
    scope.arm(hold)
    original = {"action": "write", "path": "note.txt", "content": "original"}
    with ThreadPoolExecutor() as pool:
        receipt = pool.submit(scope.call, "workspace_file", original)
        assert hold.started.wait(2)
        assert not receipt.done()
        assert scope.call("workspace_file", original)[1]["error"] == "horizon_call_already_held"
        assert scope.snapshot() == {}
        scope.settle(hold, cancelled=True)
        assert hold.finished.wait(2)
        assert scope.snapshot() == {}
        assert receipt.result()[1]["error"] == "horizon_call_cancelled"
    assert scope.call("workspace_file", {**original, "content": "corrected"})[0] == 200
    assert (workspace / "note.txt").read_text() == "corrected"
    assert rows[1]["id"] == hold.receipt_id and rows[1]["status"] == "cancelled"


def test_portal_scopes_shell_input_and_denies_escape(horizon, tmp_path):
    portal = importlib.import_module("tool_horizon_portal")
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    (workspace / "escape").symlink_to(tmp_path / "outside.txt")
    rows = []
    scope = portal.WorkspaceScope(workspace, lambda *_: pytest.fail("denied request reached provider"), rows.append, 1)
    assert scope.call("workspace_file", {"action": "write", "path": "escape"})[0] == 403
    assert scope.call("shell", {"command": "wc -l private.txt; cat escape"})[0] == 403
    assert scope.call("web_search", {"query": "outside"})[0] == 403
    safe, path = portal.provider_scope(workspace, "shell", {"command": "wc -l < private.txt"})
    assert path == "private.txt"
    assert safe["command"] == f"wc -l -- {workspace}/private.txt"
    assert [row["status"] for row in rows] == ["denied"] * 3


def test_ornith_cancellation_requires_a_native_dispatch_and_pending_provider(horizon):
    capture = importlib.import_module("replay_ornith_tool_horizon")
    reference = {"id_sha256": "call", "name": "workspace_file"}
    proposal = {"event": "voice_native_decision", "committed": True, "tool_choice": "auto", "calls": [reference]}
    dispatch = {"event": "tool_call", "calls": [reference]}
    events = [{**proposal, "generation": 3, "monotonic_us": 20}, {**dispatch, "generation": 3, "monotonic_us": 22}]
    pending = {"id": "pending", "tool": "workspace_file", "status": "cancelled", "arguments_sha256": "payload",
               "start_monotonic_ns": 25_000, "pending_monotonic_ns": 26_000, "result_monotonic_ns": 51_000}
    linked, unlinked, orphaned = capture.native_executions(events, [pending], 3, 10, 50)
    assert linked[0]["model_native"] and linked[0]["dispatch_after_commit"]
    assert linked[0]["status"] == "cancelled"
    assert not unlinked and not orphaned
    linked, unlinked, orphaned = capture.native_executions(events, [pending], 3, 10, 24)
    assert not linked and unlinked[0]["matching_provider_receipts"] == 0 and orphaned == ["pending"]
    events[0]["tool_choice"] = "required"
    linked, _, _ = capture.native_executions(events, [pending], 3, 10, 50)
    assert not linked[0]["model_native"]


def test_rejected_mutation_requires_unchanged_independent_workspace(horizon):
    panel, scorer = horizon
    action = panel.replace("note.txt", "older", "newer", error="ambiguous_count")
    call = {"status": "error", "result": {"error": "ToolInputError", "message": "old_text occurrence mismatch"},
            "independent_files_before": {"note.txt": "original"}, "independent_files_after": {"note.txt": "original"}}
    assert scorer.result_matches(action, call)
    call["independent_files_after"] = {"note.txt": "original", "unexpected.txt": "other"}
    assert not scorer.result_matches(action, call)


def test_ornith_recorder_waits_for_latest_generation_after_a_split_turn(horizon):
    capture = importlib.import_module("replay_ornith_tool_horizon")
    events = [{"event": "turn_committed", "generation": 3}, {"event": "barge_in", "generation": 3},
              {"event": "turn_committed", "generation": 4}]
    assert capture.latest_terminal(events) is None
    events.append({"event": "turn_complete", "generation": 4})
    assert capture.latest_terminal(events) == events[-1]


def test_prism_links_only_a_visible_native_receipt_to_its_provider_effect(horizon):
    capture = importlib.import_module("replay_prism_tool_horizon")
    arguments = {"command": "wc -w -- note.txt", "intent": "inspect"}
    call = {"type": "response.tool.call", "id": "call", "name": "shell", "generation": 3,
            "arguments": arguments, "monotonic_ns": 25}
    reply = {"type": "tool.result", "id": "call", "name": "shell", "generation": 3, "status": "ok",
             "data": {"stdout": "2 note.txt", "exit_code": 0, "foreground_timeout_s": 15}, "monotonic_ns": 35}
    provider = {"id": "request", "tool": "shell", "status": "ok", "arguments": {**arguments, "timeout_seconds": 15},
                "start_monotonic_ns": 29, "result_monotonic_ns": 34, "result": {"stdout": "2 note.txt", "exit_code": 0}}
    linked, unlinked, orphaned = capture.native_executions([call, reply], [provider], 3, 20, None)
    assert len(linked) == 1 and linked[0]["dispatch_after_commit"] and not unlinked and not orphaned
    linked, unlinked, orphaned = capture.native_executions([call, reply], [provider], 3, 20, 33)
    assert not linked and unlinked[0]["dispatch_id"] == "call" and orphaned == ["request"]
    reply["data"]["stdout"] = "3 note.txt"
    linked, _, _ = capture.native_executions([call, reply], [provider], 3, 20, None)
    assert not linked


def test_prism_local_regex_receipt_uses_its_own_generation(horizon):
    capture = importlib.import_module("replay_prism_tool_horizon")
    call = {"type": "response.tool.call", "id": "regex-call", "name": "regex_build", "generation": 2,
            "arguments": {"parts": [{"kind": "shape", "value": "00"}]}, "monotonic_ns": 20}
    result = {"type": "tool.result", "id": "regex-call", "name": "regex_build", "generation": 2,
              "status": "ok", "data": {"pattern": "^[0-9]{2}$"}, "monotonic_ns": 21}
    linked, _, _ = capture.native_executions([call, result], [], 2, 15, None)
    assert linked[0]["authority"] == "native_harness_regex_provider"
    result["generation"] = 3
    linked, unlinked, _ = capture.native_executions([call, result], [], 2, 15, None)
    assert not linked and unlinked[0]["dispatch_id"] == "regex-call"


def test_horizon_default_provider_never_reads_episodic_state(horizon, tmp_path):
    portal = importlib.import_module("tool_horizon_portal")
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    traces = []
    replay = portal.WorkspaceScope(workspace, lambda *_: {"results": []}, traces.append, 1)
    assert replay.call("episodic_search", {"query": "test note"})[0] == 403
    scoped_recall = portal.WorkspaceScope(workspace, lambda *_: {"results": []}, traces.append, 1, episodic=True)
    assert scoped_recall.call("episodic_search", {"query": "test note"}) == (200, {"results": []})
    assert scoped_recall.call("conversation_search", {"query": "test note"})[0] == 403


def test_horizon_discovery_follows_private_provider_scope(horizon):
    portal = importlib.import_module("tool_horizon_portal")
    tools = {"safe_math_eval"}
    families = {"math": {"tools": ["safe_math_eval"]}, "memory": {"tools": ["memory_search"]}}
    discovery = {
        "available_tools": ["memory_search", "safe_math_eval"],
        "suggested_tools": ["memory_search", "safe_math_eval"],
        "results": [{"name": "memory_search"}, {"name": "safe_math_eval"}],
        "next_action": "Invoke the smallest relevant tool.",
    }
    scoped = portal.restrict_discovery(discovery, tools, families)
    assert scoped["available_tools"] == scoped["suggested_tools"] == ["safe_math_eval"]
    assert scoped["results"] == [{"name": "safe_math_eval"}]
    assert scoped["next_action"] == discovery["next_action"]
    assert discovery["available_tools"] == ["memory_search", "safe_math_eval"]

    empty = portal.restrict_discovery(discovery, set(), families)
    assert empty["available_tools"] == empty["suggested_tools"] == empty["results"] == []
    assert "no tools" in empty["next_action"]
    uncertain = portal.restrict_discovery({"available_families": [{"name": "memory"}, {"name": "math"}]}, tools, families)
    assert uncertain["available_families"] == [{"name": "math"}]


def test_horizon_resume_preserves_completed_failures_and_archives_partial_audio(horizon, tmp_path):
    recordings = importlib.import_module("tool_horizon_recording")
    output = tmp_path / "captures"
    identity = {"runtime_id": "pinned", "panel_sha256": "frozen"}
    with recordings.recording_directory(output, identity, resume=False):
        done = output / "done"
        done.mkdir()
        event = done / "client.json"
        event.write_text("[]")
        recordings.publish_receipt(done, {**identity, "error": "missed turn", "turns": [{"events_artifact": event.name}],
                                          "raw_artifacts": {event.name: recordings.file_sha(event)}})
        partial = output / "partial"
        partial.mkdir()
        (partial / "partial.pcm").write_bytes(b"\0\1")

    with recordings.recording_directory(output, identity, resume=True):
        assert not recordings.next_attempt(output, "done", "pinned", "frozen")
        assert recordings.next_attempt(output, "partial", "pinned", "frozen")
        assert not partial.exists()
        archived, = (output / "interrupted-attempts").glob("partial-*")
        assert (archived / "partial.pcm").read_bytes() == b"\0\1"
        event.write_text('["changed"]')
        with pytest.raises(ValueError, match="evidence changed"):
            recordings.next_attempt(output, "done", "pinned", "frozen")

    with pytest.raises(ValueError, match="configuration changed"), recordings.recording_directory(
            output, {**identity, "runtime_id": "different"}, resume=True):
        pass


def test_ornith_local_regex_requires_a_bounded_result_and_same_generation(horizon):
    capture = importlib.import_module("replay_ornith_tool_horizon")
    reference = {"id_sha256": "call", "name": "regex_build"}
    call = {"event": "tool_call", "generation": 4, "monotonic_us": 22, "calls": [reference]}
    proposal = {**call, "event": "voice_native_decision", "monotonic_us": 20, "committed": True, "tool_choice": "auto"}
    result = {"event": "tool_result", "name": "regex_build", "id_sha256": "call", "generation": 4,
              "monotonic_us": 30, "status": "ok", "validation_regex_receipt": {"arguments": {}, "result": {"pattern": "x"}}}
    linked, unlinked, _ = capture.native_executions([proposal, call, result], [], 4, 10, None)
    assert linked[0]["authority"] == "native_harness_regex_provider" and linked[0]["model_native"] and not unlinked
    linked, unlinked, _ = capture.native_executions([proposal, call, result], [], 4, 10, 29)
    assert not linked and unlinked[0]["tool"] == "regex_build"


def test_ornith_stage_adapter_disables_lora_during_all_perception_attempts(horizon):
    stages = importlib.import_module("trace_ornith_stage_adapter")
    requests = []

    class Probe:
        def _recognize(self, pcm):
            self._chat(pcm, cache_prompt=False)
            self._chat("retry payload", cache_prompt=False)
            raise RuntimeError("unreadable caller audio")

        def _chat(self, messages, **options):
            requests.append((messages, options))

    trace = StringIO()
    backplane = stages.stage_backplane(Probe, 2, trace)()
    with pytest.raises(RuntimeError, match="unreadable caller audio"):
        backplane._recognize(b"caller audio")
    backplane._chat("decision payload", max_tokens=160)

    assert requests == [
        (b"caller audio", {"cache_prompt": False, "lora": [{"id": 2, "scale": 0.0}]}),
        ("retry payload", {"cache_prompt": False, "lora": [{"id": 2, "scale": 0.0}]}),
        ("decision payload", {"max_tokens": 160, "lora": [{"id": 2, "scale": 1.0}]}),
    ]
    assert [json.loads(line)["stage"] for line in trace.getvalue().splitlines()] == ["perception", "perception", "decision"]
