from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "phosphor-prism"))

from replay_egg_duplex_barge import classify
from replay_egg_revision import score_revision


def trace():
    return [
        {"event": "turn_committed", "generation": 2, "monotonic_us": 500_000},
        {"event": "first_non_silent_pcm", "generation": 2, "monotonic_us": 1_000_000},
        {"event": "barge_in", "generation": 2, "monotonic_us": 1_500_000, "merged": False},
        {"event": "turn_committed", "generation": 4, "monotonic_us": 3_000_000},
        {"event": "progress_voice", "generation": 4, "monotonic_us": 4_000_000},
        {"event": "first_non_silent_pcm", "generation": 4, "monotonic_us": 8_000_000},
        {"event": "turn_complete", "generation": 4, "monotonic_us": 9_000_000},
    ]


def test_measures_old_speaker_and_excludes_new_generation_progress():
    blocks = [
        {"read_ns": 1_050_000_000, "peak": 900},
        {"read_ns": 1_550_000_000, "peak": 200},
        {"read_ns": 4_100_000_000, "peak": 600},
    ]
    result = classify(trace(), blocks, old=2, fresh=4, injection_ns=1_200_000_000)
    assert result["pass"] is True
    assert result["last_prior_monitor_read_after_detection_ms"] == 50


def test_late_prior_speech_or_tool_fails_fence():
    blocks = [{"read_ns": 1_100_000_000, "peak": 500}, {"read_ns": 1_900_000_000, "peak": 500}]
    result = classify(trace(), blocks, old=2, fresh=4, injection_ns=1_200_000_000)
    assert result["pass"] is False
    assert result["post_detection_audible_blocks_past_monitor_tail_limit"] == 1
    events = trace() + [{"event": "tool_result", "generation": 2, "monotonic_us": 1_700_000}]
    result = classify(events, blocks[:1], old=2, fresh=4, injection_ns=1_200_000_000)
    assert result["pass"] is False
    assert result["prior_tool_after_interrupt"] is True


def test_revision_never_releases_a_replaced_draft():
    events = [
        {"event": "draft_started", "generation": 1, "monotonic_us": 1},
        {"event": "draft_revised", "generation": 1, "monotonic_us": 2},
        {"event": "draft_started", "generation": 2, "monotonic_us": 3},
        {"event": "turn_committed", "generation": 2, "monotonic_us": 4},
        {"event": "first_non_silent_pcm", "generation": 2, "monotonic_us": 6},
    ]
    assert score_revision(events)["revision_fence_passed"]
    assert not score_revision(events + [{"event": "tool_call", "generation": 1, "monotonic_us": 7}])[
        "revision_fence_passed"
    ]
