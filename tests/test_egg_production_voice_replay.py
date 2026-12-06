from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "phosphor-prism"))
from replay_egg_production_voice import assess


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
