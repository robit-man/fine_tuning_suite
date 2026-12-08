import importlib
from pathlib import Path

import pytest


@pytest.fixture
def comparison(monkeypatch):
    pytest.importorskip("num2words")
    root = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(root))
    return importlib.import_module("prepare_prism_interrupted_scope")


def test_pairs_keep_the_same_anchor_and_reject_a_protected_prompt(comparison):
    action = {"tool": "safe_math_eval", "arguments": {"expression": "8+6"}, "oracle": {"number": 14}}
    cases = [
        {"id": identity, "group_id": group, "split": "development", "variant": identity,
         "turns": [{"prompt": text, "required": required, "spoken_facts": []}]}
        for group, identity, text, required in (
            ("a", "first", "Use the calculator for eight plus six.", [action]),
            ("b", "second", "Say whether you heard me ask for that calculation.", []),
            ("a", "third", "How should I read the line about eight plus six?", []),
            ("b", "fourth", "Use the calculator. Add eight and six.", [action]),
        )
    ]
    rows = comparison.pairs(cases, [])
    assert [row["id"] for row in rows] == [row["id"] for row in cases]
    assert rows[0]["initial_id"] == rows[2]["initial_id"] != rows[1]["initial_id"]
    assert rows[0]["delay_ms"] == rows[2]["delay_ms"]
    with pytest.raises(ValueError, match="overlapping caller prompt"):
        comparison.pairs(cases, [{"turns": ["USE THE CALCULATOR FOR EIGHT PLUS SIX"]}])


def test_receipt_and_new_playback_are_required_and_later_calls_remain_visible(comparison):
    math = {"tool": "safe_math_eval", "arguments": {"expression": "8+6"}, "oracle": {"number": 14}}
    floor = {"attempt_recorded": True, "registered_reply_generation": 3, "appropriate_floor_transfer": True,
             "pre_commit_dispatches": 0}
    case = {"id": "scope-dev-example", "group_id": "a", "required": [math]}
    events = [
        {"type": "input.committed", "generation": 3, "monotonic_ns": 100},
        {"type": "response.tool.call", "generation": 3, "monotonic_ns": 110, "id": "a",
         "name": "safe_math_eval", "arguments": {"expression": "8+6"}},
        {"type": "tool.result", "generation": 3, "monotonic_ns": 120, "id": "a",
         "name": "safe_math_eval", "status": "ok", "data": {"result": 14}},
    ]
    providers = [{"id": "receipt", "tool": "safe_math_eval", "arguments": {"expression": "8+6"},
                  "start_monotonic_ns": 112, "result_monotonic_ns": 119, "status": "ok", "result": {"result": 14}}]
    assert comparison.replacement(case, floor, events, providers, 50)["positive_review_eligible"]
    assert not comparison.replacement(case, floor, events, [], 50)["positive_review_eligible"]
    unplayed = {**floor, "appropriate_floor_transfer": False}
    assert not comparison.replacement(case, unplayed, events, providers, 50)["positive_review_eligible"]
    extra = [events[0], {**events[0], "generation": 4, "monotonic_ns": 120},
             {**events[1], "generation": 4, "monotonic_ns": 121}]
    negative = comparison.replacement({**case, "required": []}, unplayed, extra, [], 50)
    assert negative["raw_committed_dispatches"] == ["safe_math_eval"]
    assert not negative["verified_negative_abstention"]


def test_committed_audio_uses_the_exact_generation_and_native_session(comparison):
    event = [{"type": "client.trace_session", "session": "voice-client"}]
    digest = {"frames": 50, "pcm_sha256": "a" * 64}
    timing = {"voice-client": {7: {"committed": 200}}}
    traces = (timing, {"voice-client": {7: digest, 8: {"frames": 30, "pcm_sha256": "b" * 64}}})
    seen = set()
    assert comparison.committed_audio(event, None, traces, seen) is None
    assert comparison.committed_audio(event, 7, traces, seen) == digest
    with pytest.raises(ValueError, match="reused native server timing session"):
        comparison.committed_audio(event, 7, traces, seen)
    with pytest.raises(ValueError, match="no native PCM receipt"):
        comparison.committed_audio(event, 7, (timing, {}), set())
