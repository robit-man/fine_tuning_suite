import json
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


def test_worker_evidence_tracks_exact_session_and_generation(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from diagnose_prism_intent_replay import read_worker_timing, worker_outcome

    def trace(session, generation, phase, clock):
        return json.dumps({"type": "trace.turn.timing", "session": session, "generation": generation,
                           "phase": phase, "monotonic_ns": clock})

    log = tmp_path / "model.log"
    log.write_text("\n".join([
        trace("one", 2, "worker_error", 5),
        "Native acoustic generation 2 failed",
        "Traceback (most recent call last):",
        "ValueError: control markup in native assistant text",
        trace("two", 2, "worker_error", 6),
        "Native acoustic generation 1 failed",
        "RuntimeError: unrelated failure",
        trace("three", 2, "connection_closed", 7),
    ]) + "\n")
    timing = read_worker_timing([log])

    def rows(session):
        return [{"type": "client.trace_session", "session": session}, {"type": "input.committed", "generation": 2}]

    outcome = worker_outcome(rows("one"), timing)
    assert outcome["state"] == "worker_error"
    assert outcome["exception"]["type"] == "ValueError"
    assert "exception" not in worker_outcome(rows("two"), timing)
    assert worker_outcome(rows("three"), timing)["state"] == "connection_closed_without_worker_terminal"
