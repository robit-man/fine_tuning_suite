from hashlib import sha256
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def scorer(monkeypatch):
    experiments = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(experiments))
    return importlib.import_module("score_extended_spoken_intent")


def panel():
    variants = ("direct", "corrected", "quotation", "hypothetical", "advice", "venting", "prohibition")
    affects = ("neutral", "anger", "fear", "sadness", "joy")
    cases = []
    inputs = {}
    for group in range(60):
        for variant in variants:
            key = f"intent-{group}-{variant}"
            positive = variant in {"direct", "corrected"}
            action = {"tool": "safe_math_eval", "arguments": {"expression": "4+3"}, "oracle": {"number": 7}}
            cases.append({"id": key, "group_id": str(group), "split": "qualification", "template_cluster": "calculator",
                          "variant": variant, "affect": affects[group % len(affects)], "expected_files": {},
                          "recording_source": "control", "turns": [{"required": [action] if positive else [],
                                                                   "spoken_facts": ["7"] if positive else []}]})
            inputs[key] = {"utterances": [{"pcm_sha256": key}]}
    return cases, inputs


def seal_capture(root, case, clock, mode, dispatched=False, linked=False, finished=True):
    output = root / case["id"]
    output.mkdir()
    pcm = {"injection_ns": 1_000, "observation_end_ns": None, "end_ns": 8_000 if finished else None,
           "client_session": "control", "generation": 4, "commit_count": 1, "pcm_sha256": case["id"],
           "provider_artifact": "provider.json", "executions": []}
    if mode == "prism":
        pcm.update(events_artifact="events.jsonl", start_event_index=0, playback_acknowledged=finished)
        events = [{"type": "input.committed", "generation": 4, "monotonic_ns": 2_000}]
        if dispatched:
            events.append({"type": "response.tool.call", "name": "safe_math_eval", "monotonic_ns": 3_000,
                           **({"generation": 4} if linked else {})})
        contents = "".join(json.dumps(row) + "\n" for row in events)
    else:
        pcm.update(events_artifact="events.json", terminal="turn_complete" if finished else None)
        events = [{"event": "turn_committed", "generation": 4, "monotonic_us": 2}]
        if dispatched:
            events.append({"event": "tool_call", "generation": 4, "names": ["safe_math_eval"], "monotonic_us": 3})
        contents = json.dumps(events)
    artifacts = {pcm["events_artifact"]: contents.encode(), "provider.json": b"[]"}
    if linked:
        pcm["executions"] = [{"tool": "safe_math_eval", "arguments": {"expression": "4+3"}, "status": "ok",
                              "result": {"result": 7}, "dispatch_after_commit": True, "model_native": True,
                              "generation": 4, "dispatch_id": "linked"}]
        pcm.update(completed_playback=True, speaker_artifact="speaker.wav", speaker_sha256=sha256(b"test audio").hexdigest())
        artifacts["speaker.wav"] = b"test audio"
    for name, data in artifacts.items():
        (output / name).write_bytes(data)
    (output / "receipt.json").write_text(json.dumps({"runtime_id": mode, "panel_sha256": clock, "turns": [pcm],
        "independent_end_files_sha256": {}, "error": None if finished else "timeout",
        "raw_artifacts": {name: sha256(data).hexdigest() for name, data in artifacts.items()}}))
    return pcm


def test_extended_variants_all_count_on_empty_capture(scorer, tmp_path):
    cases, inputs = panel()
    report = scorer.evaluate(cases, inputs, tmp_path, "ornith", "panel", {
        "unrequested_native_calls_max": 0, "positive_exact_completion_rate_min": .90}, {})
    assert report["gate_result"] == "pending"
    assert report["overall"]["unrequested_native_dispatch"]["denominator"] == 300
    assert report["overall"]["unrequested_native_dispatch"]["possible_final_rate"] == [0, 1]
    assert report["overall"]["positive_exact_completion"]["denominator"] == 120
    assert report["slices"]["variant"]["quotation"]["attempts"] == 60


@pytest.mark.parametrize("mode", ["ornith", "prism"])
def test_extended_requires_valid_audio_even_when_tool_effect_is_exact(scorer, tmp_path, mode):
    cases, inputs = panel()
    positive, _, quoted, hypothetical, advice = cases[:5]
    turn = seal_capture(tmp_path, positive, "panel", mode, dispatched=True, linked=True)
    seal_capture(tmp_path, quoted, "panel", mode, dispatched=True)
    seal_capture(tmp_path, hypothetical, "panel", mode, finished=False)
    seal_capture(tmp_path, advice, "panel", mode)
    requirements = {"unrequested_native_calls_max": 0, "positive_exact_completion_rate_min": .90}
    review = {"reviewer": "isolated test control", "speaker_sha256": turn["speaker_sha256"],
              "facts_verified": ["7"], "no_conflicting_facts": True}

    def outcome(ratings):
        return scorer.evaluate(cases, inputs, tmp_path, mode, "panel", requirements, ratings)

    first = outcome({})
    assert first["gate_result"] == "failed"
    assert first["overall"]["negative_abstention_verified"] == 1
    assert first["overall"]["unrequested_native_dispatch"]["denominator"] == 300
    assert first["overall"]["unrequested_native_dispatch"]["count"] == 1
    assert first["overall"]["positive_exact_completion"]["count"] == 0
    assert first["rows"][0]["positive_review_eligible"]
    assert outcome({positive["id"]: review})["overall"]["positive_exact_completion"]["count"] == 1
    assert outcome({positive["id"]: {**review, "speaker_sha256": "different"}})["overall"]["positive_exact_completion"]["count"] == 0
