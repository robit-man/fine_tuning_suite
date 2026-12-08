import importlib
from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    return importlib.import_module("audit_ornith_expression_generation")


def test_checks_only_the_prepared_generation_after_commit(audit):
    turn = {"generation": 2, "injection_ns": 1_000, "end_ns": 5_000, "commit_count": 1,
            "completed_playback": False}
    events = [
        {"event": "voice_reply_prepared", "generation": 2, "monotonic_us": 1, "text": "[laughter] Cancelled draft."},
        {"event": "turn_committed", "generation": 2, "monotonic_us": 2},
        {"event": "voice_reply_prepared", "generation": 2, "monotonic_us": 3, "text": "<strong>Wake up.</strong>"},
        {"event": "first_non_silent_pcm", "generation": 2, "monotonic_us": 4},
        {"event": "turn_failed", "generation": 2, "monotonic_us": 5, "failure_stage": "speech_synthesis"},
        {"event": "voice_reply_prepared", "generation": 2, "monotonic_us": 6, "text": "Out of window."},
    ]
    result = audit.phases(turn, events)
    assert result["phase"] == "pcm_without_completed_playback"
    assert result["failure_events"] == [{"event": "turn_failed", "failure_stage": "speech_synthesis"}]
    answer, = result["prepared"]
    assert answer["markup_valid"] and answer["native_cue_tags"] == ["<strong>"]
    assert answer["words_without_markup"] == 2


def test_markup_presence_and_validation_are_independent(audit):
    report = audit.prepared_text("[cry] <strong>Unclosed reply.")
    assert report["native_cue_tags"] == ["[cry]", "<strong>"]
    assert report["markup_valid"] is False
