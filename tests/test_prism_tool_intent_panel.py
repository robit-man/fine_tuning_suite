import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "experiments" / "phosphor-prism"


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
