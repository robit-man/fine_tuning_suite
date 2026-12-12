import importlib
from pathlib import Path


def test_playout_measurement_uses_committed_numbers_after_discarded_drafts(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "experiments/phosphor-prism"))
    monkeypatch.syspath_prepend(str(root / "experiments/sophon-voice"))
    audit = importlib.import_module("audit_segment_playout")

    def event(name, generation, milliseconds):
        return {"type": name, "generation": generation, "monotonic_ns": milliseconds * 1_000_000}

    rows = [
        event("input.staged", 1, 2),
        event("client.speech_detected", None, 3),
        event("input.committed", 3, 8),
        event("client.first_pcm_received", 3, 12),
        event("client.playback_opened", 3, 20),
        event("client.speech_detected", None, 50),
        event("client.playback_aborted", 3, 54),
        event("input.committed", 7, 115),
        event("client.first_pcm_received", 7, 119),
        event("client.playback_opened", 7, 130),
        event("playback.acknowledged", 7, 170),
    ]
    monitor = [{"received_ns": ms * 1_000_000, "rms": rms}
               for ms, rms in [(10, 0), (26, 400), (53, 120), (71, 0), (137, 420)]]
    result = audit.metric(rows, monitor, 40_000_000, [{"number": 1, "cancelled": True}])
    assert result["first_generation"] == 3
    assert result["replacement_generation"] == 7
    assert result["first_pcm_to_monitor_ms"] == 14
    assert result["vad_to_abort_ms"] == 4
    assert result["old_monitor_after_vad_ms"] == 3
    assert result["replacement_playback_ack"]
    assert not result["first_playback_ack"]


def test_gateway_script_check_ignores_only_supported_vocal_cues(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "experiments/phosphor-prism"))
    monkeypatch.syspath_prepend(str(root / "experiments/sophon-voice"))
    audit = importlib.import_module("audit_segment_gateway")
    assert audit.contains_words("The [breath] <strong>lantern</strong> is on.", "The lantern is on.")
    assert audit.spoken_words("The trip is on. The lantern is <strong>on</strong>.") != audit.spoken_words("The lantern is on.")
    assert not audit.contains_words("The <think>lantern</think> is on.", "The lantern is on.")
    assert not audit.contains_words("The lantern is lit.", "The lantern is on.")
