from pathlib import Path
from types import SimpleNamespace


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "phosphor-prism"


def test_replay_localizes_a_successful_read_loop_before_any_speech(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from diagnose_prism_intent_replay import diagnosis

    tool = "get_current_time"
    first = {"type": "response.tool.call", "generation": 1, "name": tool,
             "id": "first", "arguments": {}, "monotonic_ns": 2}
    repeated = {**first, "id": "repeated", "monotonic_ns": 3}
    receipt = {"type": "tool.result", "generation": 1, "name": tool,
               "id": "first", "status": "ok", "data": {"time": "10:00"}}
    events = [{"type": "input.committed", "generation": 1, "monotonic_ns": 1}, first, receipt, repeated]
    case = SimpleNamespace(expected_tool=tool, expected_result=None)
    playback = {"playback_drained": False, "playback_acknowledged": False, "nonzero_speaker_pcm": False}
    validators = {tool: SimpleNamespace(is_valid=lambda args: args == {})}
    result = diagnosis(case, events, playback, validators)
    assert result["stage"] == "no_completed_speaker_playback"
    assert result["repeated_calls_after_success"] == 1
    assert result["expected_receipt_success"]
    assert not result["final_text_event"]
    assert not result["first_client_pcm_event"]

    result = diagnosis(case, [events[0], first, repeated, receipt], playback, validators)
    assert result["repeated_calls_after_success"] == 0
    result = diagnosis(SimpleNamespace(expected_tool=None, expected_result=None), events, playback, validators)
    assert result["stage"] == "unrequested_tool"
