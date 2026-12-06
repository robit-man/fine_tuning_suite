from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "phosphor-prism"))
from replay_egg_production_voice import assess, drained_terminal, play_case, turn_boundary


def test_replay_keeps_native_result_and_speaker_completion_independent():
    case = {"expected_tool": "safe_math_eval", "expected_result": 21}
    stored = [
        {"event": "turn_committed", "generation": 2},
        {"event": "tool_call", "generation": 2, "names": ["safe_math_eval"]},
        {"event": "tool_result", "generation": 2, "name": "safe_math_eval", "status": "ok"},
        {"event": "first_non_silent_pcm", "generation": 1, "speaker_stream": True, "after_turn_commit_s": 0.5},
        {"event": "turn_complete", "generation": 2},
    ]
    result = assess(case, stored)
    assert result["returned_success"]
    assert not result["completed_speaker_reply"]
    assert not result["exact_effect_verified"]
    assert result["diagnosis"] == "no_completed_speaker_playback"


def test_replay_does_not_hide_an_unwanted_call_on_an_ambiguous_turn():
    case = {"expected_tool": None}
    stored = [
        {"event": "turn_committed", "generation": 1},
        {"event": "tool_call", "generation": 1, "names": ["get_current_time"]},
        {"event": "turn_committed", "generation": 2},
    ]
    result = assess(case, stored)
    assert result["diagnosis"] == "multiple_commits"
    assert result["unexpected_call"]
    assert result["all_native_calls"] == ["get_current_time"]


def test_replay_counts_a_rejected_committed_proposal_but_not_a_speculative_one():
    decision = {"event": "voice_native_decision", "generation": 2, "tool_choice": "auto",
                "calls": [{"name": "get_current_time", "id_sha256": "1" * 64}]}
    boundary = {"event": "turn_committed", "generation": 2}
    terminal = {"event": "turn_complete", "generation": 2}
    draft = assess({"expected_tool": None}, [{**decision, "committed": False}, boundary, terminal])
    assert not draft["unexpected_call"]
    result = assess({"expected_tool": None}, [boundary, {**decision, "committed": True}, terminal])
    assert result["unexpected_call"]
    assert not result["unexpected_dispatch"]
    assert result["raw_committed_tool_proposals"] == ["get_current_time"]
    assert result["native_auto_decision_observed"]


def test_expression_replay_drains_a_superseded_generation_without_passing_the_turn(monkeypatch):
    import replay_egg_production_voice as replay

    first = {"event": "turn_committed", "generation": 18, "monotonic_us": 10_100_000}
    barge = {"event": "barge_in", "generation": 18, "monotonic_us": 10_161_000, "merged": True}
    second = {"event": "turn_committed", "generation": 19, "monotonic_us": 12_100_000}
    terminal = {"event": "turn_complete", "generation": 19, "monotonic_us": 19_100_000}
    batches = iter([
        [{"__CURSOR": "baseline"}],
        [{"__CURSOR": index, "voice": row} for index, row in enumerate((first, barge, second))],
        [{"__CURSOR": "drained", "voice": terminal}],
    ])
    monkeypatch.setattr(replay, "journal", lambda *_: next(batches))
    monkeypatch.setattr(replay, "voice_event", lambda row: row.get("voice"))
    monkeypatch.setattr(replay, "inject", lambda *_: None)
    monkeypatch.setattr(replay.time, "monotonic_ns", lambda: 10_000_000_000)
    monkeypatch.setattr(replay.time, "sleep", lambda _: None)

    events, expired = play_case(None, b"", timeout=80, drain_timeout=65, drain_superseded=True)
    assert not expired
    assert drained_terminal(events) == terminal
    assert drained_terminal([first, second, terminal]) is None
    result = assess({"expected_tool": None}, events)
    assert result["diagnosis"] == "multiple_commits"
    assert not result["completed_speaker_reply"]


def test_replay_waits_for_the_committed_generation_and_records_late_failure(monkeypatch):
    import replay_egg_production_voice as replay

    commit = {"event": "turn_committed", "generation": 8, "monotonic_us": 10_100_000}
    failure = {"event": "turn_failed", "generation": 8, "monotonic_us": 92_000_000,
               "error_type": "DuplexTurnFailed"}
    batches = iter([
        [{"__CURSOR": "baseline"}],
        [{"__CURSOR": "committed", "voice": commit}],
        [{"__CURSOR": "failed", "voice": failure}],
    ])
    clock = iter([10_000_000_000, 90_500_000_000])
    monkeypatch.setattr(replay, "journal", lambda *_: next(batches))
    monkeypatch.setattr(replay, "voice_event", lambda row: row.get("voice"))
    monkeypatch.setattr(replay, "inject", lambda *_: None)
    monkeypatch.setattr(replay.time, "monotonic_ns", lambda: next(clock))
    monkeypatch.setattr(replay.time, "sleep", lambda _: None)

    events, overdue = play_case(None, b"", timeout=80, drain_timeout=65)
    result = assess({"expected_tool": None}, events, overdue)
    assert result["missed_replay_deadline"]
    assert result["terminal_event"] == "turn_failed"
    assert result["terminal_error"] == "DuplexTurnFailed"
    assert not result["completed_speaker_reply"]


def test_replay_does_not_advance_on_an_unrelated_terminal():
    commit = {"event": "turn_committed", "generation": 8}
    terminal = {"event": "turn_complete", "generation": 7}
    assert turn_boundary([commit, terminal]) == ([8], None)


def test_replay_attributes_model_calls_by_id_and_then_matches_receipts():
    model = {"name": "get_current_time", "id_sha256": "model-call"}
    routed = {"name": "get_current_time", "id_sha256": "runtime-call"}
    stored = [
        {"event": "turn_committed", "generation": 2},
        {"event": "voice_native_decision", "committed": True, "generation": 2, "calls": [model]},
        {"event": "tool_call", "generation": 2, "names": ["get_current_time", "get_current_time"],
         "calls": [model, routed]},
        {"event": "tool_result", "generation": 2, "status": "ok", **routed},
        {"event": "turn_complete", "generation": 2},
    ]
    result = assess({"expected_tool": "get_current_time"}, stored)
    assert result["attributed_model_dispatches"] == [{**model, "successful_receipt": False}]
