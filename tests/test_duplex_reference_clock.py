"""The matched clock must only credit audio from a current, released request."""
from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def clock(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    return import_module("score_duplex_reference_clock")


def trial():
    events = [
        {"event": "request", "request": "old", "session_buffer": 1, "monotonic_ns": 1, "speculative": True},
        {"event": "drop", "request": "old", "monotonic_ns": 2},
        {"event": "request", "request": "current", "session_buffer": 1, "monotonic_ns": 3, "speculative": True},
        {"event": "first_text", "request": "current", "monotonic_ns": 4},
        {"event": "private_pcm", "request": "current", "monotonic_ns": 5, "pcm_sha256": "current-pcm"},
        {"event": "release", "request": "current", "monotonic_ns": 8},
        {"event": "commit", "request": "current", "session_buffer": 1, "monotonic_ns": 9},
        {"event": "output_pcm", "request": "current", "monotonic_ns": 10, "pcm_sha256": "current-pcm"},
    ]
    return {"started_ns": 1, "last_voiced_ns": 6, "model_events": events, "case": {},
            "events": [{"non_silent": True, "pcm_sha256": "current-pcm"}]}


def test_clock_requires_linked_playback_and_preserves_manual_review(clock):
    row = trial()
    blocks = [{"peak": 512, "read_ns": 12}]
    result = clock.evidence(row, [], blocks, "stock-4b")
    assert result["generation"] == "current"
    assert result["early_pcm_trace"] is True
    assert result["accepted_overlap"] == "review_pending"
    row["model_events"][4]["pcm_sha256"] = "different"
    assert not clock.evidence(row, [], blocks, "stock-4b")["early_pcm_trace"]


@pytest.mark.parametrize("failure", ["silent", "unattributed", "precommit_audio", "precommit_dispatch", "premature_turn", "missed_interruption"])
def test_clock_rejects_silent_stale_and_early_output(clock, failure):
    row = trial()
    blocks = [{"peak": 512, "read_ns": 12}]
    if failure == "silent":
        blocks[0]["peak"] = 0
    elif failure == "unattributed":
        row["model_events"][-1]["request"] = "old"
    elif failure == "precommit_audio":
        blocks[0]["read_ns"] = 7
    elif failure == "premature_turn":
        row["last_voiced_ns"] = 11
    elif failure == "missed_interruption":
        row["case"]["followup"] = {}
    else:
        row["precommit_tool_calls"] = [{"name": "shell"}]
    result = clock.evidence(row, [], blocks, "stock-4b")
    assert result["status"] == failure
    assert "early_pcm_trace" not in result


def test_comparison_preserves_misses_and_binds_to_one_frozen_panel(clock):
    reference = {"panel_sha256": "frozen", "arm": "stock-4b", "populations": {},
                 "records": [{"id": "one", "cohort": "held_human", "kind": "conversation",
                              "input_sha256": "original", "status": "missing"}]}
    candidate = {**reference, "arm": "stock-32b"}
    joined = clock.compare([reference, candidate])
    assert joined["cases"] == 1
    assert joined["rows"][0]["arms"]["stock-4b"]["status"] == "missing"
    with pytest.raises(ValueError):
        clock.compare([reference, {**candidate, "panel_sha256": "changed"}])


def test_native_clock_rejects_a_stale_commit(clock):
    # The earlier draft completed; the delivered PCM belongs to a newer turn.
    row = {"commits": {"1": 15}, "requests": [
        {"generation": 1, "first_content_ns": 8, "stage": "speculative_native_turn"}]}
    assert clock.native_events(row, [{"event": "first_non_silent_pcm", "generation": 2}], prism=False) == {}
