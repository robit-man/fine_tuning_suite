from pathlib import Path
import sys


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
