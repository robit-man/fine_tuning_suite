"""The matched clock must only credit audio from a current, released request."""
import asyncio
from importlib import import_module
import json
from types import SimpleNamespace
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

def test_stock_response_done_does_not_truncate_the_caller(clock, monkeypatch, tmp_path):
    replay = import_module("replay_stock_sophon_overlap")
    sent = []
    data = [json.dumps({"type": name}) for name in ("session.created", "session.updated")]

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def recv(self):
            return data.pop(0)

        async def send(self, payload):
            if json.loads(payload)["type"] == "input_audio_buffer.append":
                sent.append(payload)

        async def __aiter__(self):
            yield json.dumps({"type": "response.done"})

    class Monitor:
        blocks = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    async def player(*args, **kwargs):
        async def wait():
            return 0

        return SimpleNamespace(stdin=SimpleNamespace(close=lambda: None), wait=wait, returncode=0)

    ticks = iter(range(0, 10**15, 1_000_000_000))
    monkeypatch.setattr(replay, "time", SimpleNamespace(monotonic_ns=lambda: next(ticks)))
    monkeypatch.setattr(replay.websockets, "connect", lambda *a, **kw: Client())
    monkeypatch.setattr(replay, "SpeakerMonitor", lambda *a, **kw: Monitor())
    monkeypatch.setattr(replay.asyncio, "create_subprocess_exec", player)
    result, _ = asyncio.run(replay.replay("ws://localhost", bytes(640 * 5), tmp_path, "monitor",
                                          vad=lambda frame: [1.0]))
    assert result["initial_input_finished"]
    assert result["last_voiced_ns"] == result["packets_ns"][4]
    assert len(sent) >= 5

def test_pair_waits_for_observed_monitor_pcm(clock, monkeypatch, tmp_path):
    paired = import_module("native_paired_replay")
    fixture = {"pcm": "follow.pcm", "sha256": paired.hashlib.sha256(bytes(640)).hexdigest()}
    (tmp_path / fixture["pcm"]).write_bytes(bytes(640))
    first = {"event": "first_non_silent_pcm", "generation": 2, "observed_ns": 10}
    blocks = iter([[], [{"read_ns": 20, "peak": 512}]])

    def wait(predicate, seconds):
        for _ in range(2):
            result = predicate([{"event": "turn_failed"}, {"event": "response.done", "generation": 1,
                                                                  "status": "cancelled"}, first])
            if result is not None:
                return result
        raise TimeoutError

    service = SimpleNamespace(events=[first], wait=wait)
    monitor = SimpleNamespace(audible=lambda *args: next(blocks))
    monkeypatch.setattr(paired, "time", SimpleNamespace(monotonic_ns=lambda: 250000020, sleep=lambda x: None))
    played = []
    result = paired.play_pair({"followup": fixture}, tmp_path, service, 0, monitor, played.append, prism=False)
    assert played == [bytes(640)]
    assert result["first_speaker_ns"] == 20
    assert result["trigger_error_ms"] == 0

def test_native_private_audio_needs_generation_and_byte_evidence(clock):
    row = {"commits": {"2": 30}, "requests": [], "floor_decisions": []}
    events = [
        {"event": "preview_pcm", "generation": 1, "pcm_sha256": "block", "observed_ns": 10},
        {"event": "first_generated_pcm", "generation": 2, "pcm_sha256": "block", "observed_ns": 40},
        {"event": "first_non_silent_pcm", "generation": 2, "observed_ns": 45},
    ]
    assert not clock.native_events(row, events, prism=False)["private_pcm_linked"]
    events.insert(1, {"event": "preview_matched", "generation": 2, "observed_ns": 20})
    assert clock.native_events(row, events, prism=False)["private_pcm_linked"]
    events[0]["pcm_sha256"] = "replaced"
    assert not clock.native_events(row, events, prism=False)["private_pcm_linked"]

def test_capture_reconnection_fences_the_lost_turn(clock):
    replay = import_module("replay_streaming_overlap")
    rows = [{"event": "turn_committed", "generation": 7, "observed_ns": 1},
            {"event": "microphone_reconnecting", "observed_ns": 2},
            {"event": "listening", "observed_ns": 3}]
    assert replay.settled_turn(rows[:2], 2_000_000_000) is None
    assert replay.settled_turn(rows, 2_000_000_000) == rows[-1]
    prism = import_module("replay_prism_native_overlap")
    rows[0]["event"] = "input.committed"
    assert prism.settled(rows[:2]) is None
    assert prism.settled(rows) == rows[-1]
