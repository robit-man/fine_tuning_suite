"""Check that a drained player and correct answer text cannot pass with silent captured audio."""

import importlib
import json
from pathlib import Path
import wave

import pytest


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


def test_recorded_scene_words_are_scored_independently_of_final_text(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments" / "phosphor-prism"))
    scoring = importlib.import_module("score_prism_scene_speech")
    replay = importlib.import_module("replay_prism_visual_history")
    episode = tmp_path / "reverse"
    episode.mkdir()
    raw = episode / "speaker-1.pcm"
    raw.write_bytes(b"\x00\x01" * 480)
    audio = episode / "speaker-1.wav"
    capture = replay.seal_speaker_wav(raw, audio)
    panel = {"episodes": [{"id": "reverse", "expected": [["red"]]}]}
    (episode / "cases.json").write_text(json.dumps([{
        "turn": 1, "expected": ["red"], "reply": "Red.", "speaker_capture": capture, "automated_passed": True,
    }]))
    catalog = tmp_path / "recognition.json"
    scoring.stage(tmp_path, panel, catalog)
    catalog_sha = replay.digest(catalog)
    row = {"id": "reverse-1", "input_sha256": capture["sha256"], "transcript": "Blue."}
    recognition = {"rows": [row], "catalog_sha256": catalog_sha, "asr_model_sha256": "pinned-model"}
    assert scoring.score(tmp_path, panel, recognition, catalog_sha)["audio_and_turn_passes"] == 0
    row["transcript"] = "RED!"
    assert scoring.score(tmp_path, panel, recognition, catalog_sha)["audio_and_turn_passes"] == 1
    audio.write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match the speaker capture"):
        scoring.score(tmp_path, panel, recognition, catalog_sha)
