import csv
from hashlib import sha256
import json
from pathlib import Path

import pytest


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "phosphor-prism"


def test_prism_review_keeps_silent_attempts_and_verifies_audio_identity(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from prepare_prism_receipt_listening import prepare, write_mono_pcm

    source = tmp_path / "panel.json"
    source.write_text(json.dumps([{"id": "room", "affect": "neutral", "no_tool": "Describe the quiet room.",
                                   "with_tool": "Check the clock.", "expected_tool": "get_current_time"}]))
    inputs = tmp_path / "pcm"
    inputs.mkdir()
    cases = ("room-converse", "room-act")
    manifests, screened = [], []
    for case in cases:
        pcm = b"\x00\x00" * 15 + b"\xff\x01" * 160
        caller_digest = sha256(pcm).hexdigest()
        (inputs / f"{case}.pcm").write_bytes(pcm)
        manifests.append({"case": case, "sha256": caller_digest})
        for arm in ("parent", "candidate"):
            folder = tmp_path / arm / case
            folder.mkdir(parents=True)
            silent = arm == "candidate" and case == "room-act"
            wav = folder / "speaker.wav"
            write_mono_pcm(wav, bytes(320) if silent else pcm, 24_000)
            trace = folder / "events.jsonl"
            trace.write_text('{"type":"input.committed"}\n')
            with (folder.parent / "replay.jsonl").open("a") as ledger:
                ledger.write(json.dumps({"case": case, "spoken_input_sha256": caller_digest,
                                         "playback_acknowledged": not silent, "playback_drained": not silent}) + "\n")
            screened.append({"arm": arm, "case": case, "input_sha256": caller_digest,
                             "speaker_sha256": sha256(wav.read_bytes()).hexdigest(),
                             "events_sha256": sha256(trace.read_bytes()).hexdigest()})
    (inputs / "inputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in manifests))
    (inputs / "manifest.json").write_text(json.dumps({"panel_sha256": sha256(source.read_bytes()).hexdigest()}))
    screen = tmp_path / "screen.jsonl"
    screen.write_text("".join(json.dumps(row) + "\n" for row in screened))
    output = tmp_path / "review"
    prepare(tmp_path, source, inputs, screen, output, seed=71)

    pairs = json.loads((output / "private-key.json").read_text())["pairs"]
    with (output / "listening/ratings.csv").open(newline="") as file:
        ratings = list(csv.DictReader(file))
    assert len(ratings) == 2
    case = next(row for row in ratings if pairs[row["pair"]]["case"] == "room-act")
    assert sorted(bool(case[field]) for field in ("a_reply", "b_reply")) == [False, True]
    assert len(list((output / "listening/audio").glob("*.wav"))) == 5
    assert not (output / "listening/private-key.json").exists()

    (tmp_path / "candidate/room-act/events.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="differs from the independent screen"):
        prepare(tmp_path, source, inputs, screen, tmp_path / "mismatch", seed=71)
