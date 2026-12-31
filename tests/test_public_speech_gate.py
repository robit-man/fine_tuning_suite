from hashlib import sha256
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    return importlib.import_module("score_public_speech")


def evidence():
    return dict(case="one", generation=2, committed=True, completed=True, input_sha256="input",
                public=["The tide is coming in."], talker=["The tide is coming in."], pcm_bytes=2400, prior_public=[],
                native_calls=[], dispatches=[], effects=[], duplicate_pcm=False, precommit_output=False,
                stale_output=False, grounded=True, speaker_perspective=True, lexical_fidelity=True,
                private_leak=False, unsolicited_echo=False, tangent=False, repeated_progress=False,
                audible=True, first_pcm_s=1.2, first_audible_s=1.5, playback_sha256="speaker", trace_sha256="trace")


def test_public_speech_rejects_silent_misses_and_unsolicited_output(gate):
    case = {"id": "one", "expected": "reply", "sha256": "input"}
    silent = evidence() | {"public": [], "talker": [], "pcm_bytes": 0, "audible": False}
    assert gate.score_turn(case, silent)["status"] == "failed"
    case["expected"] = "quiet"
    assert gate.score_turn(case, silent)["status"] == "passed"
    assert gate.score_turn(case, evidence())["failures"] == ["unsolicited_speech"]
    assert gate.score_turn(case, silent | {"native_calls": ["read"]})["status"] == "failed"
    assert gate.score_turn(case, silent | {"timeout": True})["status"] == "failed"
    assert gate.score_turn(case, silent | {"review_unavailable": True})["status"] == "failed"
    assert gate.score_turn(case, silent | {"input_sha256": "other"})["status"] == "failed"
    assert gate.score_turn(case, silent | {"public": ["\n"]})["status"] == "passed"


def test_public_speech_marks_repeats_and_preserves_requested_words(gate):
    case = {"id": "one", "expected": "reply", "sha256": "input"}
    row = evidence()
    assert gate.score_turn(case, row)["status"] == "passed"
    for change in ({"prior_public": row["public"]}, {"private_leak": True}, {"duplicate_pcm": True},
                   {"first_audible_s": 3.0}, {"tangent": True}, {"stale_output": True}):
        assert gate.score_turn(case, row | change)["status"] == "failed"
    text = [*row["public"], "The boat is ready.", *row["public"]]
    assert gate.score_turn(case, row | {"public": text, "talker": text})["status"] == "failed"
    assert gate.score_turn(case | {"requested_callback": True}, row | {"prior_public": row["public"]})["status"] == "passed"
    case.update(expected="quotation", literal="the tide is coming in")
    assert gate.score_turn(case, row)["status"] == "passed"
    assert gate.score_turn(case, row | {"public": text, "talker": text})["status"] == "failed"


def test_public_speech_retains_retries_and_requires_physical_evidence(gate):
    panel = {"one": {"id": "one", "expected": "reply", "sha256": "input"}}
    row = evidence()
    assert gate.score(panel, [])["status"] == "pending"
    assert gate.score(panel, [row | {"audible": None}])["status"] == "pending"
    result = gate.score(panel, [row | {"error": "timeout"}, row])
    assert result["status"] == "failed" and result["attempts"] == 2


def test_public_speech_binds_frozen_audio_and_manifest(gate, tmp_path):
    audio = tmp_path / "input.wav"
    audio.write_bytes(b"input")
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps([{"id": "one", "expected": "quiet", "audio": str(audio),
                                  "sha256": sha256(audio.read_bytes()).hexdigest()}]))
    identity = sha256(panel.read_bytes()).hexdigest()
    assert set(gate.load_panel(panel, identity)) == {"one"}
    audio.write_bytes(b"changed")
    with pytest.raises(ValueError, match="recording changed"):
        gate.load_panel(panel, identity)
    with pytest.raises(ValueError, match="panel changed"):
        gate.load_panel(panel, "bad")
