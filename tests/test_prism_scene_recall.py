"""Check that a drained player and correct answer text cannot pass with silent captured audio."""

import importlib
from pathlib import Path
import wave


def test_scene_recall_score_requires_non_silent_speaker_capture(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments" / "phosphor-prism"))
    replay = importlib.import_module("replay_prism_visual_history")
    events = [
        {"type": "input.committed", "generation": 2},
        {"type": "client.media_committed", "generation": 2, "kind": "video"},
        {"type": "response.text.final", "generation": 2, "text": "Green."},
        {"type": "response.done", "generation": 2, "status": "ok"},
        {"type": "client.playback_drained", "generation": 2},
    ]
    for level, expected_pass in ((0, False), (-250, True)):
        pcm = level.to_bytes(2, "little", signed=True) * 480
        raw = tmp_path / "turn.pcm"
        raw.write_bytes(pcm)
        path = tmp_path / f"level-{level}.wav"
        capture = replay.seal_speaker_wav(raw, path)
        assert capture["sha256"] == replay.digest(path)
        with wave.open(str(path)) as audio:
            assert audio.getframerate() == 24_000
            assert audio.readframes(480) == pcm
        [result] = replay.verified_result(events, [2], [capture], [["green"]], ["video"])
        assert result["automated_passed"] is expected_pass
