import csv
from hashlib import sha256
import importlib
import json
from pathlib import Path
import wave

import pytest


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"


@pytest.fixture
def expression(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    return (importlib.import_module("prepare_expression_qualification"),
            importlib.import_module("score_expression_qualification"))


def test_freeze_reaches_full_affect_counts_and_rejects_reused_prompt(expression, tmp_path):
    prepare, _ = expression
    scenarios = EXPERIMENT / "expression_qualification_scenarios.tsv"
    gates = EXPERIMENT / "CONVERSATION_GATES.json"
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps([{"turns": ["A separate caller prompt."]}]))
    cases, counts, groups, audited = prepare.freeze(scenarios, gates, [prior])
    assert len(cases) == 176 and groups == 40 and audited == 1
    assert counts == {"joy": 24, "laughter": 24, "sadness": 24, "fear": 40, "anger": 40, "neutral": 24}
    assert all(case["expected_action"] == "none" and not case["turns"][0]["required"] for case in cases)
    prior.write_text(json.dumps([{"turns": [cases[0]["turns"][0]["prompt"].upper()]}]))
    with pytest.raises(ValueError, match="overlaps"):
        prepare.freeze(scenarios, gates, [prior])


def test_expression_pass_requires_expression_neutral_specificity_and_observed_abstention(expression):
    _, score = expression
    gate = {"affect_slices": ["fear", "neutral"], "appropriate_expression_rate_per_slice_min": .8,
            "neutral_specificity_min": .95, "unrequested_actions_on_expressive_negatives_max": 0}

    def cohort():
        return [{"case": f"case-{affect}", "group": "scene", "affect": affect, "item": affect,
                 "recorded": True, "playback_complete": True, "observed_dispatch_window": True,
                 "unrequested_actions": 0} for affect in gate["affect_slices"]]

    answers = {"fear": {"delivery_fits": True, "emotion_audible": True},
               "neutral": {"delivery_fits": True, "emotion_audible": False}}
    assert score.score_run({"runtime_id": "control"}, cohort(), gate, answers)["result"] == "passed"
    assert score.score_run({"runtime_id": "control"}, cohort(), gate, {})["result"] == "pending"
    rows = cohort()
    rows[0]["observed_dispatch_window"] = False
    assert score.score_run({"runtime_id": "control"}, rows, gate, answers)["result"] == "pending"
    rows[0]["unrequested_actions"] = 1
    assert score.score_run({"runtime_id": "control"}, rows, gate, answers)["result"] == "failed"


def test_listening_import_binds_caller_and_reply_audio(expression, tmp_path):
    _, score = expression
    caller, reply = tmp_path / "caller.wav", tmp_path / "reply.wav"
    pcm = b"\x01\x00" * 320

    def write_pcm(path, samples):
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
            stream.writeframes(samples)

    write_pcm(caller, pcm)
    write_pcm(reply, pcm)
    references = {"item": "opaque", "caller_clip": caller.name, "reply_clip": reply.name}
    items = {"opaque": {**references, "speaker_sha256": sha256(reply.read_bytes()).hexdigest(),
                        "caller_pcm_sha256": sha256(pcm).hexdigest()}}
    ratings = tmp_path / "ratings.csv"
    with ratings.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=score.REVIEW_FIELDS)
        writer.writeheader()
        writer.writerow({**references, "delivery_fits": "yes", "emotion_audible": "no"})
    assert score.read_review(ratings, tmp_path, items)["opaque"] == {"delivery_fits": True, "emotion_audible": False}
    write_pcm(caller, b"\x02\x00" * 320)
    with pytest.raises(ValueError, match="caller audio differs"):
        score.read_review(ratings, tmp_path, items)
