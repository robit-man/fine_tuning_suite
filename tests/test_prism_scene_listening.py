import csv
import importlib
import json
from pathlib import Path
import wave

import pytest


def test_prism_scene_listener_keeps_full_denominator_and_requires_sealed_audio(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments" / "phosphor-prism"))
    listener = importlib.import_module("prepare_prism_scene_listening")
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    caller = fixtures / "caller.wav"
    with wave.open(str(caller), "wb") as audio:
        audio.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\0\x02" * 320)
    panel = fixtures / "panel.json"
    panel.write_text(json.dumps({"prompts": [{"path": caller.name, "sha256": listener.digest(caller)}],
                                 "episodes": [{"id": "forward", "expected": [["green"]]}]}))
    run = tmp_path / "qualification"
    pair = {"episode": "forward", "turn": 1, "committed_pcm_identical": True}
    for arm in listener.ARMS:
        episode = run / arm / "replay" / "forward"
        episode.mkdir(parents=True)
        capture = None
        if arm == "stock":
            speaker = episode / "speaker-1.wav"
            with wave.open(str(speaker), "wb") as audio:
                audio.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
                audio.writeframes(b"\0\x02" * 480)
            capture = {"path": speaker.name, "sha256": listener.digest(speaker), "samples": 480, "peak_pcm16": 512}
        (episode / "cases.json").write_text(json.dumps([{"turn": 1, "expected": ["green"], "speaker_capture": capture}]))
        pair[arm] = {"expected": ["green"], "committed_pcm_sha256": "a" * 64}
    paired = run / "spoken-pair.json"
    paired.write_text(json.dumps({"registered_cases": 1, "pairs": [pair]}))
    packet = tmp_path / "packet"
    listener.prepare(run, panel, listener.digest(panel), listener.digest(paired), packet, seed=16)
    template = packet / "listening" / "ratings.csv"
    public_contents = template.read_text()
    assert all(word not in public_contents for word in ("stock", "combined", "forward", "green"))
    blank = listener.score(packet, template, "review-control")
    assert blank["completed_judgments"] == 0
    assert blank["registered_replies"] == 2
    with template.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    audible, = [row for row in rows if row["reply_wav"]]
    unaudible, = [row for row in rows if not row["reply_wav"]]
    ratings = tmp_path / "review.csv"

    def save_review():
        with ratings.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=listener.COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

    audible.update(outcome="heard", words_heard="Green.")
    unaudible.update(outcome="heard", words_heard="Green.")
    save_review()
    with pytest.raises(ValueError, match="invalid listening judgment"):
        listener.score(packet, ratings, "review-control")
    unaudible.update(outcome="silent", words_heard="")
    save_review()
    score = listener.score(packet, ratings, "review-control")
    assert score["completed_judgments"] == 2
    assert score["scores_by_arm"]["stock"]["matched_pcm_human_exact"] == 1
    assert score["scores_by_arm"]["combined"]["human_exact"] == 0
    reply = packet / "listening" / audible["reply_wav"]
    reply.write_bytes(b"changed")
    with pytest.raises(ValueError, match="listening WAV changed"):
        listener.score(packet, ratings, "review-control")
