from __future__ import annotations

import json
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from training_suite.training.audio_bridge_data import (
    AUDIO_BRIDGE_DATASET_SCHEMA,
    build_librispeech_augmented_audio_bridge_dataset,
    build_synthetic_audio_bridge_dataset,
    training_phrases,
)


def test_training_phrases_cover_provenance_and_background_work() -> None:
    phrases = training_phrases(96)

    assert len(phrases) == len(set(phrases)) == 96
    assert any("camera" in phrase for phrase in phrases)
    assert any("background task" in phrase for phrase in phrases)
    assert any("sanity check" in phrase for phrase in phrases)


def test_spoken_identifier_equivalence_preserves_exact_task_meaning():
    pytest.importorskip("num2words")
    source = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism/render_native_task_repair.py"
    spec = importlib.util.spec_from_file_location("render_native_task_repair", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    equivalent = module.identifier_equivalent
    assert equivalent("Read calendar dot c s v.", "Read calendar.csv.")
    assert equivalent("Send to reader at example dot org.", "Send to reader@example.org.")
    assert equivalent("Open data dot jason.", "Open data.json.")
    assert equivalent("Set the code to four eight zero five two.", "Set the code to 48052.")
    assert not equivalent("Set the code to four eight zero five two.", "Set the code to 4852.")
    assert not equivalent("Set the code to four eight zero five two.", "Read the code 48052.")
    assert not equivalent("Read calendar dot c s v.", "Delete calendar.csv.")
    assert not equivalent("Read calendar dot c s v.", "Read calendar.txt.")
    assert not equivalent("Send to reader at example dot org.", "Send to writer@example.org.")


def test_tiny_dataset_has_audio_only_evidence_and_all_splits(tmp_path, monkeypatch) -> None:
    worker = SimpleNamespace()
    requests = []

    def render(used_worker, text, language, *, sample_rate):
        assert used_worker is worker and language == "en" and sample_rate == 16_000
        requests.append(text)
        return b"\x10\x00" * 1600

    monkeypatch.setattr("training_suite.sophon_speech.render_sophon_pcm16", render)
    report = build_synthetic_audio_bridge_dataset(
        tmp_path,
        speech_workers=(worker,),
        phrase_count=20,
        variants_per_phrase=1,
        nonspeech_count=15,
        seed=9,
    )
    records = [
        json.loads(line)
        for line in (tmp_path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert report["schema"] == AUDIO_BRIDGE_DATASET_SCHEMA
    assert requests == training_phrases(20)
    assert report["samples"] == 35
    assert set(report["split_counts"]) == {"train", "validation", "test"}
    assert all(record["current_visual_input"] is False for record in records)
    assert all("<visual_observation>" not in record["assistant_target"] for record in records)
    assert any(record["transcript"] == "" for record in records)
    with wave.open(str(tmp_path / records[0]["audio"]), "rb") as handle:
        assert handle.getframerate() == 16_000
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2


def test_librispeech_augmentation_groups_speakers_and_preserves_provenance(
    tmp_path,
) -> None:
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("scipy")

    base = tmp_path / "base"
    base_audio = base / "audio"
    base_audio.mkdir(parents=True)
    samples = np.zeros(8_000, dtype=np.float32)
    sf.write(base_audio / "quiet.wav", samples, 16_000)
    base_record = {
        "schema": AUDIO_BRIDGE_DATASET_SCHEMA,
        "id": "quiet",
        "audio": "audio/quiet.wav",
        "split": "train",
        "transcript": "",
        "audio_observation": "Silence.",
        "assistant_target": (
            "<speech_transcript></speech_transcript>"
            "<audio_observation>Silence.</audio_observation>"
        ),
        "current_visual_input": False,
    }
    (base / "manifest.jsonl").write_text(json.dumps(base_record) + "\n")

    libri = tmp_path / "LibriSpeech" / "dev-clean" / "100" / "1"
    libri.mkdir(parents=True)
    sf.write(libri / "100-1-0001.flac", samples, 16_000)
    sf.write(libri / "100-1-0002.flac", samples, 16_000)
    (libri / "100-1.trans.txt").write_text(
        "100-1-0001 HELLO FROM THE FIRST RECORDING\n"
        "100-1-0002 THIS IS THE SECOND RECORDING\n"
    )

    report = build_librispeech_augmented_audio_bridge_dataset(
        tmp_path / "combined",
        base_manifest=base / "manifest.jsonl",
        librispeech_dir=tmp_path / "LibriSpeech" / "dev-clean",
        max_utterances=2,
        seed=7,
    )
    records = [
        json.loads(line)
        for line in (tmp_path / "combined" / "manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    real = [record for record in records if record["id"].startswith("librispeech-")]

    assert report["base_samples"] == 1
    assert report["librispeech_samples"] == 2
    assert len({record["split"] for record in real}) == 1
    assert all(record["current_visual_input"] is False for record in records)
    assert all("<visual_observation>" not in record["assistant_target"] for record in records)
    assert real[0]["transcript"].endswith(".")
