import json
from pathlib import Path
import struct
import wave

import pytest

from training_suite.training.sophon_voice.data import (
    HOLDOUT_SCHEMA, MANIFEST_SCHEMA, inspect_model_audio, sha256_file, transcript_digest, validate_manifest,
)


def _artifact(root, name):
    return {"path": name, "sha256": sha256_file(root / name)}


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "license.txt").write_text("Fixture license for claimed deployable data.")
    (tmp_path / "source.txt").write_text("Original archive placeholder for verifier tests.")

    def sample(name, speaker, session, split, text, value):
        asset = f"{name}.wav"
        with wave.open(str(tmp_path / asset), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24_000)
            wav.writeframes(struct.pack("<h", value) * 240)
        frames, pcm = inspect_model_audio(tmp_path / asset)
        return {
            "id": name, "source": "fixture", "speaker_id": speaker, "session_id": session,
            "split": split, "language": "en", "style": "narration", "transform": "original",
            "text_verbatim": text, "origin": {"artifact": "source.txt", "recording_key": name},
            "audio": {**_artifact(tmp_path, asset), "frames": frames, "pcm_sha256": pcm},
        }

    data = {
        "schema": MANIFEST_SCHEMA, "lane": "deployable", "voice_mode": "multi-speaker",
        "sources": {"fixture": {
            "dataset_family": "example/voice", "revision": "fixture-commit",
            "license": {"id": "CC-BY-4.0", "lane": "deployable", "evaluation_only": False,
                        "terms": _artifact(tmp_path, "license.txt")},
            "artifacts": [_artifact(tmp_path, "source.txt")],
        }},
        "transforms": {"original": {"method": "Preserve WAV", "version": "1"}},
        "samples": [
            sample("first", "speaker-one", "session-one", "train", "I said hello.", 1),
            sample("second", "speaker-two", "session-two", "dev", "We'll meet again.", -1),
        ],
    }
    return tmp_path, data


def _write(root: Path, value: dict, name: str = "manifest.json") -> Path:
    path = root / name
    path.write_text(json.dumps(value))
    return path


def test_sophon_voice_manifest_measures_actual_model_pcm(corpus):
    root, data = corpus
    path = _write(root, data)
    verified = validate_manifest(path, lane="deployable")
    assert verified["manifest_sha256"] == sha256_file(path)
    assert verified["splits"]["train"] == {"samples": 1, "audio_seconds": .01}
    assert verified["speakers"] == 2


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda data: data["samples"][1].update(speaker_id="speaker-one"), "speaker appears in multiple splits"),
        (lambda data: data["samples"][1].update(text_verbatim="I said HELLO!"), "normalized transcript"),
        (lambda data: data["samples"][1].update(audio=data["samples"][0]["audio"]), "duplicate waveform"),
        (lambda data: data["samples"][1]["origin"].update(recording_key="first"), "duplicate original recording"),
        (lambda data: data["samples"][1]["origin"].update(artifact="unpinned.zip"), "unpinned original"),
        (lambda data: data["samples"][1]["audio"].update(sha256="0" * 64), "artifact hash mismatch"),
        (lambda data: data["samples"][1]["audio"].update(pcm_sha256="0" * 64), "waveform digest"),
        (lambda data: data["sources"]["fixture"]["license"].update(id="CC-BY-NC-4.0"), "noncommercial license"),
        (lambda data: data["sources"]["fixture"]["license"].update(lane="research-only"), "incompatible license lane"),
        (lambda data: data["sources"]["fixture"]["license"].update(evaluation_only=True), "evaluation-only"),
    ],
)
def test_sophon_voice_manifest_rejects_invalid_lineage(corpus, change, error):
    root, data = corpus
    change(data)
    with pytest.raises(ValueError, match=error):
        validate_manifest(_write(root, data), lane="deployable")


def test_sophon_voice_earlier_holdout_cannot_enter_fitting(corpus):
    root, data = corpus
    held_out = _write(root, {
        "schema": HOLDOUT_SCHEMA, "source_families": [], "audio_sha256": [], "pcm_sha256": [],
        "text_sha256": [transcript_digest("I said hello")],
    }, name="holdouts.json")
    with pytest.raises(ValueError, match="previous holdout"):
        validate_manifest(_write(root, data), lane="deployable", held_out=held_out)


def test_sophon_fixed_voice_can_have_one_speaker_in_distinct_sessions(corpus):
    root, data = corpus
    data.update(voice_mode="fixed", fixed_speaker_id="speaker-one")
    data["samples"][1]["speaker_id"] = "speaker-one"
    path = _write(root, data)
    assert validate_manifest(path, lane="deployable")["speakers"] == 1
    data["samples"][1]["session_id"] = "session-one"
    with pytest.raises(ValueError, match="recording session"):
        validate_manifest(_write(root, data), lane="deployable")


def test_sophon_voice_reference_rejects_cross_split_and_accepts_another_session(corpus):
    root, data = corpus
    data.update(voice_mode="fixed", fixed_speaker_id="speaker-one")
    data["samples"][0]["reference_id"] = "second"
    data["samples"][1]["speaker_id"] = "speaker-one"
    with pytest.raises(ValueError, match="reference requires"):
        validate_manifest(_write(root, data), lane="deployable")
    data["samples"][1]["split"] = "train"
    assert validate_manifest(_write(root, data), lane="deployable")["samples"] == 2


def test_sophon_voice_artifact_symlink_cannot_escape_corpus(corpus, tmp_path):
    root, data = corpus
    outside = tmp_path.parent / f"{tmp_path.name}-outside.wav"
    outside.write_bytes((root / "first.wav").read_bytes())
    (root / "escape.wav").symlink_to(outside)
    data["samples"][0]["audio"]["path"] = "escape.wav"
    with pytest.raises(ValueError, match="outside the corpus"):
        validate_manifest(_write(root, data), lane="deployable")
