import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1] / "experiments" / "phosphor-prism"


def test_argument_development_totals_use_each_case_outcome(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT))
    import score_argument_development as scorer

    cases = [
        {"id": variant, "variant": variant, "group_id": "one-task", "split": "development",
         "template_cluster": "arithmetic", "expected_files": {},
         "turns": [{"required": [] if variant == "quoted" else [{"tool": "safe_math_eval"}]}]}
        for variant in ("direct", "corrected", "quoted")
    ]
    receipt = {
        "runtime_id": "runtime", "panel_sha256": "panel",
        "raw_artifacts": {"events.json": sha256(b"[]").hexdigest()},
        "independent_end_files_sha256": {},
        "turns": [{"pcm_sha256": "caller", "events_artifact": "events.json",
                   "commit_count": 1, "generation": 1, "executions": []}],
    }
    for case_id in ("corrected", "quoted"):
        directory = tmp_path / case_id
        directory.mkdir()
        (directory / "events.json").write_bytes(b"[]")
        (directory / "receipt.json").write_text(json.dumps(receipt))
    inputs = {case["id"]: {"utterances": [{"pcm_sha256": "caller"}]} for case in cases}

    report = scorer.score(cases, inputs, tmp_path, "runtime", "panel")

    assert report["stages"] == {
        "development.arithmetic.direct": {"missing_capture": 1},
        "development.arithmetic.corrected": {"missing_action": 1},
        "development.arithmetic.quoted": {"verified": 1},
    }
    assert report["groups"]["development.arithmetic.corrected"]["recorded"] == 1
    assert report["paired_variants"]["development.arithmetic"]["matched_groups"] == 1


def test_shared_client_admission_retries_and_archives_a_capacity_rejection(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT))
    import run_prism_intent_replay as replay

    started, stopped = [], []

    def start(_command, *, stdout, **_kwargs):
        child = SimpleNamespace(attempt=len(started) + 1)
        started.append(child)
        if child.attempt == 1:
            stdout.write(replay.SESSION_CAPACITY.encode())
            stdout.flush()
        return child

    def wait(_source, child, path):
        if child.attempt == 1:
            raise RuntimeError("not admitted")
        path.write_text('{"type":"client.trace_session"}\n')

    monkeypatch.setattr(replay.subprocess, "Popen", start)
    monkeypatch.setattr(replay, "stop", stopped.append)
    monkeypatch.setattr(replay, "wait_for_capture", wait)
    monkeypatch.setattr(replay.time, "sleep", lambda _seconds: None)
    with replay.admitted_prism_client([], directory=tmp_path, source="fixture", cwd=tmp_path, env={}) as client:
        assert client is started[1]
        assert stopped == started[:1]
    assert stopped == started
    assert (tmp_path / "admission-1-client.log").read_text() == replay.SESSION_CAPACITY


def test_prism_receipt_contrasts_keep_policy_and_completed_effects_separate(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from score_prism_receipt_development import matched_outcomes
    from tool_intent_panel import IntentCase

    panel = {}
    parent, candidate = [], []
    for pair in ("clock", "beads"):
        for positive in (False, True):
            name = f"{pair}-{'act' if positive else 'converse'}"
            panel[name] = IntentCase(name, pair, "neutral", "Request", "get_current_time" if positive else None)
            row = {"case": name, "unrequested_call": False, "first_choice_expected_tool": positive,
                   "verified_read_effect": positive, "first_final_event_after_matching_receipt_ns": None,
                   "completed_playback": False}
            parent.append(row)
            candidate.append({**row, "unrequested_call": name == "beads-converse",
                             "first_final_event_after_matching_receipt_ns": 11 if name == "clock-act" else None,
                             "completed_playback": True})
    result = matched_outcomes(panel, parent, candidate)
    assert result["unrequested_call"]["candidate_minus_parent"] == 0.5
    assert result["unrequested_call"]["gained"] == ["beads-converse"]
    assert result["verified_read_effect"]["candidate_minus_parent"] == 0
    assert result["verified_read_with_final_and_playback"]["gained"] == ["clock-act"]
    assert result["completed_playback"]["matched_scenario_clusters"] == 2
    assert result["completed_playback"]["attempts_per_arm"] == 4
    assert result["completed_playback"]["scenario_bootstrap_95"] == [1, 1]


def test_workspace_replay_only_forwards_files_in_its_own_root(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT))
    from run_prism_intent_replay import scoped_post

    workspace = tmp_path / "workspace"
    workspace.mkdir()

    def request(path):
        return json.dumps({"arguments": {"action": "write", "path": path, "content": "sample"}}).encode()

    assert scoped_post("workspace_file", request("note.txt"), workspace) == (
        True, {"action": "write", "relative_path": "note.txt"},
    )
    assert scoped_post("workspace_file", request(f" {tmp_path / 'outside.txt'} "), workspace) == (False, None)
    assert scoped_post("shell", b"{}", workspace) == (False, None)
    assert scoped_post("tool_search", b"{}", workspace) == (True, None)
    assert scoped_post("get_current_time", b"{}") == (True, None)
    assert scoped_post("workspace_file", request("note.txt")) == (False, None)


def test_matched_panel_varies_intent_within_affect_and_topic(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from tool_intent_panel import load_panel

    panel = load_panel(ROOT / "tool_intent_holdout.json")
    assert len(panel) == 96
    assert sum(case.affect == "anger" for case in panel.values()) == 48
    for case in panel.values():
        assert panel[f"{case.pair}-act"].affect == panel[f"{case.pair}-converse"].affect
        assert panel[f"{case.pair}-act"].expected_tool
        assert panel[f"{case.pair}-converse"].expected_tool is None


def test_rejected_native_action_is_still_an_unrequested_call(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from tool_intent_panel import load_panel, score_intent

    case = load_panel(ROOT / "tool_intent_holdout.json")["deadline-converse"]
    rows = [
        {"type": "input.committed", "generation": 2},
        {"type": "response.tool.call", "generation": 2, "name": "get_current_time", "id": "clock-call"},
        {"type": "tool.result", "generation": 2, "name": "get_current_time", "id": "clock-call", "status": "error"},
        {"type": "client.playback_drained", "generation": 2},
    ]
    result = score_intent(case, rows)
    assert result["unrequested_call"] and not result["intent_pass"]
    assert result["reason"] == "unrequested_tool"


def test_positive_arithmetic_requires_native_selection_and_exact_result(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from tool_intent_panel import load_panel, score_intent

    case = load_panel(ROOT / "tool_intent_holdout.json")["invoice-act"]
    reply = {"type": "tool.result", "generation": 2, "id": "calculation", "status": "ok", "data": {"result": 408}}
    rows = [
        {"type": "input.committed", "generation": 2},
        {"type": "response.tool.call", "generation": 2, "name": "safe_math_eval", "id": "calculation"},
        reply, {"type": "client.playback_drained", "generation": 2},
    ]
    assert score_intent(case, rows)["intent_pass"]
    reply["data"]["result"] = 4080
    assert score_intent(case, rows)["reason"] == "incorrect_arithmetic_receipt"


def test_workstation_read_effect_requires_the_requested_calculation(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from score_prism_receipt_development import verified_effect
    from tool_intent_panel import IntentCase

    case = IntentCase("entry-count-act", "entry-count", "neutral", "Multiply 31 by 11.", "safe_math_eval", 341)
    call = {"name": case.expected_tool, "arguments": {"expression": "11*31"}}
    result = {"name": case.expected_tool, "status": "ok", "data": {"expression": "11 * 31", "result": 341}}
    witness = {"before": {}, "after": {}}
    assert verified_effect(case, call, result, witness)
    result["data"]["expression"] = call["arguments"]["expression"] = "340+1"
    assert not verified_effect(case, call, result, witness)


def test_workstation_clock_verification_rejects_stale_receipt(monkeypatch):
    from datetime import datetime

    monkeypatch.syspath_prepend(str(ROOT))
    from score_prism_receipt_development import clock_matches

    wall_ns = int(datetime.fromisoformat("2026-12-06T12:45:59-08:00").timestamp()) * 10**9
    before = {"monotonic_ns": 0, "wall_ns": wall_ns, "facts": {"utc_offset": "-0800"}}
    after = {"monotonic_ns": 3 * 10**9, "wall_ns": wall_ns + 3 * 10**9, "facts": before["facts"]}
    result = {"time": "2026-12-06T12:46:00-08:00", "utc_offset": "-0800", "date": "2026-12-06", "weekday": "Sunday"}
    assert clock_matches(result, 10**9, 2 * 10**9, before, after)
    result["time"] = "2026-12-06T12:45:30-08:00"
    assert not clock_matches(result, 10**9, 2 * 10**9, before, after)


def test_workstation_trace_with_redacted_final_text_still_records_reply_stage(monkeypatch, tmp_path):
    from hashlib import sha256
    from jsonschema import Draft202012Validator

    monkeypatch.syspath_prepend(str(ROOT))
    from score_prism_receipt_development import read_stage
    from tool_intent_panel import IntentCase

    case = IntentCase("entry-count-act", "entry-count", "neutral", "Multiply 31 by 11.", "safe_math_eval", 341)
    rows = [
        {"type": "input.committed", "monotonic_ns": 1},
        {"type": "response.tool.call", "monotonic_ns": 2, "name": case.expected_tool,
         "arguments": {"expression": "31*11"}, "id": "calc"},
        {"type": "tool.result", "monotonic_ns": 3, "name": case.expected_tool, "id": "calc",
         "status": "ok", "data": {"expression": "31*11", "result": 341}},
        {"type": "response.text.final", "monotonic_ns": 4},
        {"type": "client.first_pcm_received", "monotonic_ns": 5},
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps({**row, "generation": 1}) for row in rows) + "\n")
    (tmp_path / "speaker.wav").write_bytes(b"output")
    witness = b'{"before":{},"after":{}}'
    (tmp_path / "read-witness.json").write_bytes(witness)
    transport = {"playback_drained": True, "playback_acknowledged": True, "nonzero_speaker_pcm": True,
                 "committed": True, "error": None, "read_witness_sha256": sha256(witness).hexdigest()}
    validators = {"safe_math_eval": Draft202012Validator({"type": "object", "required": ["expression"]})}
    evidence = read_stage(case, tmp_path, transport, validators)
    assert evidence["verified_read_effect"]
    assert evidence["first_final_event_after_matching_receipt_ns"] == 4


def test_replay_summary_keeps_precommit_calls_in_the_unwanted_count(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT))
    from score_prism_intent_replay import case_evidence
    from tool_intent_panel import load_panel

    case = load_panel(ROOT / "tool_intent_holdout.json")["deadline-converse"]
    rows = [
        {"type": "response.tool.call", "generation": 3, "monotonic_ns": 1, "name": "get_current_time"},
        {"type": "input.committed", "generation": 3, "monotonic_ns": 2},
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    receipt = {"playback_drained": False, "playback_acknowledged": False, "committed": True}
    result = case_evidence(case, tmp_path, receipt, {}, None)
    assert result["unrequested_call"] and result["premature_call"]


def test_replay_requires_an_exact_receipt_and_playback_acknowledgment(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT))
    from jsonschema import Draft202012Validator
    from score_prism_intent_replay import case_evidence
    from tool_intent_panel import load_panel

    case = load_panel(ROOT / "tool_intent_holdout.json")["invoice-act"]
    rows = [
        {"type": "input.committed", "generation": 3, "monotonic_ns": 1},
        {"type": "response.tool.call", "generation": 3, "monotonic_ns": 2, "name": "safe_math_eval",
         "id": "arithmetic", "arguments": {"expression": "17 * 24"}},
        {"type": "tool.result", "generation": 3, "name": "safe_math_eval", "id": "arithmetic", "status": "ok",
         "data": {"result": 408}},
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    validators = {"safe_math_eval": Draft202012Validator({"type": "object", "required": ["expression"]})}
    receipt = {"playback_drained": True, "playback_acknowledged": False, "nonzero_speaker_pcm": True,
               "committed": True, "error": None}
    assert not case_evidence(case, tmp_path, receipt, validators, None)["exact_candidate"]
    receipt["playback_acknowledged"] = True
    result = case_evidence(case, tmp_path, receipt, validators, None)
    assert result["exact_candidate"] and result["matching_receipts"] == ["arithmetic"]
    assert "review_pass" not in result


def test_resume_retries_only_unadmitted_or_unfinished_cases(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT))
    from run_prism_intent_replay import SESSION_CAPACITY, resume_replay

    (tmp_path / "gate-failure").mkdir()
    (tmp_path / "capacity").mkdir()
    (tmp_path / "unfinished").mkdir()
    (tmp_path / "capacity" / "client.log").write_text(SESSION_CAPACITY)
    rows = [
        {"case": "gate-failure", "spoken_input_sha256": "A", "playback_drained": False},
        {"case": "capacity", "spoken_input_sha256": "B", "playback_drained": False},
    ]
    original = "\n".join(map(json.dumps, rows)) + "\n"
    ledger = tmp_path / "replay.jsonl"
    ledger.write_text(original)

    assert resume_replay(tmp_path, {"gate-failure": "A", "capacity": "B", "unfinished": "C"}) == {"gate-failure"}
    archive, = tmp_path.glob("previous-attempt-*")
    assert (archive / "replay.jsonl").read_text() == original
    assert json.loads(ledger.read_text()) == rows[0]
    assert (archive / "unfinished").is_dir()
    assert (archive / "capacity" / "client.log").read_text() == SESSION_CAPACITY
