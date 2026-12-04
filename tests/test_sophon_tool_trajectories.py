from __future__ import annotations

import copy
import hashlib
import json
import wave

import pytest

from training_suite.datasets.sophon_tool_trajectories import (
    RECIPE_SCHEMA,
    RECORD_SCHEMA,
    convert,
    main,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    payload = json.dumps(value).encode()
    path.write_bytes(payload)
    return digest(payload)


@pytest.fixture
def conversion(tmp_path):
    media_root = tmp_path / "media"
    media_root.mkdir()
    wav_path = media_root / "request.wav"
    with wave.open(str(wav_path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0" * 320)
    fixture_hash = digest(wav_path.read_bytes())
    tools = [{"name": "get_weather", "type": "function", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}},
        "required": ["city"], "additionalProperties": False,
    }}]
    scenario = {
        "instructions": "Call the weather tool and report its result.",
        "tools": tools,
        "expected_name": "get_weather",
        "expected_arguments": {"city": "Melbourne"},
        "result": {"forecast": "light rain"},
    }
    fixture = {
        "scenario": scenario,
        "audio_sha256": fixture_hash,
        "audio_path": "request.wav",
        "split": "train",
        "tool_policy": "read_only",
        "source": "operator_synthetic",
        "source_revision": "a" * 40,
        "license": "CC0-1.0",
        "language": "en",
        "transcript": "Will it rain in Melbourne?",
        "casefold_arguments": ["city"],
        "approved_prefaces": ["Let me check."],
        "grounded_answers": ["There will be light rain in Melbourne."],
    }
    receipt = {
        "fixture_sha256": fixture_hash,
        "tool_definitions": copy.deepcopy(tools),
        "tool_result_fixture": dict(scenario["result"]),
        "input_complete_ms": 7,
        "first_pcm_ms": 8,
        "calls": [{"type": "tool_call", "call_id": "call_fixture", "name": "get_weather",
                   "arguments": {"city": "melbourne"}, "observed_ms": 10}],
        "result_accepted_ms": 12,
        "first_pcm_after_result_ms": 16,
        "events": [[2, "input_audio_buffer.speech_started"], [4, "input_audio_buffer.speech_stopped"],
                   [6, "response.created"], [11, "response.done"],
                   [13, "response.created"], [17, "response.output_audio.done"], [18, "response.done"]],
        "caption_events": [[7, "response.output_audio_transcript.delta", "Let me check."],
                           [14, "response.output_audio_transcript.delta", "There will be "],
                           [15, "response.output_audio_transcript.delta", "light rain in Melbourne."],
                           [16, "response.output_audio_transcript.delta", ""]],
    }
    name = "adventists-ai/Sophon-Realtime-32B-E2E"
    manifest = tmp_path / "sources.json"
    manifest_hash = write_json(manifest, {
        "schema": "robit.sophon-omni-sources.v1",
        "hub": {name: {"revision": "b" * 40, "license": "apache-2.0"}},
        "git": {"adventists-ai/sophon-realtime": "c" * 40},
    })
    recipe = {
        "schema": RECIPE_SCHEMA, "probe_revision": "d" * 40,
        "source_manifest_sha256": manifest_hash, "fixtures": {"melbourne": fixture},
        "receipts": [{"id": "e2e", "path": "source-receipt.json", "teacher": name, "fixture": "melbourne"}],
    }
    return tmp_path, media_root, manifest, recipe, receipt


def run(conversion, *, pin=True):
    root, media_root, manifest, recipe, receipt = conversion
    receipt_hash = write_json(root / "source-receipt.json", receipt)
    recipe["receipts"][0]["sha256"] = receipt_hash if pin else "0" * 64
    recipe_path = root / "recipe.json"
    write_json(recipe_path, recipe)
    return convert(recipe_path, manifest, media_root)


def test_verified_trajectory_uses_native_call_and_post_result_transcript(conversion):
    rows, report = run(conversion)
    row = rows[0]
    assert row["schema"] == RECORD_SCHEMA
    assert row["split"] == "train"
    assert row["group_id"] == row["media"][0]["sha256"]
    assert row["media"][0]["end_sample"] == 160
    assert [msg["role"] for msg in row["messages"]] == ["system", "user", "assistant", "tool", "assistant"]
    assert row["messages"][1]["content"] == ""
    call = row["messages"][2]["tool_calls"][0]
    assert call == {"id": "call_fixture", "name": "get_weather", "arguments": {"city": "melbourne"}}
    assert row["messages"][3]["tool_call_id"] == call["id"]
    assert json.loads(row["messages"][3]["content"]) == {"forecast": "light rain"}
    assert row["target"]["speech_text"] == "There will be light rain in Melbourne."
    assert row["provenance"]["teacher_revision"] == "b" * 40
    assert row["provenance"]["generation_parameters"] is None
    assert report["accepted"] == report["source_groups"] == 1


@pytest.mark.parametrize(("change", "reason"), [
    (lambda r: r.update(calls=[]), "missing_tool_call"),
    (lambda r: r["calls"].append(r["calls"][0]), "unexpected_call_count"),
    (lambda r: r["calls"][0]["arguments"].update(city="Melbourn"), "tool_call_mismatch"),
    (lambda r: r["calls"][0]["arguments"].update(city=123), "tool_call_mismatch"),
    (lambda r: r["calls"][0]["arguments"].update(extra="unexpected"), "tool_call_mismatch"),
    (lambda r: r.update(fixture_sha256="0" * 64), "fixture_hash_mismatch"),
    (lambda r: r["tool_result_fixture"].update(forecast="sunny"), "sandbox_mismatch"),
    (lambda r: r.update(result_accepted_ms=None), "result_not_accepted"),
    (lambda r: r.update(first_pcm_after_result_ms=19), "invalid_turn_evidence"),
    (lambda r: r["events"].pop(), "invalid_turn_evidence"),
    (lambda r: r["events"].insert(-1, [17.5, "response.cancelled"]), "invalid_turn_evidence"),
    (lambda r: r["caption_events"].insert(0, [3, "response.output_audio_transcript.delta", "Extra speech"]),
     "invalid_turn_evidence"),
    (lambda r: r["caption_events"][1].__setitem__(1, "response.output_text.delta"), "ungrounded_continuation"),
    (lambda r: r["caption_events"][2].__setitem__(2, "snow followed by light rain in Melbourne."),
     "ungrounded_continuation"),
])
def test_refuses_incomplete_unmatched_and_ungrounded_receipts(conversion, change, reason):
    change(conversion[-1])
    rows, report = run(conversion)
    assert rows == []
    assert report["rejected"] == 1
    assert report["receipts"][0]["reason"] == reason


def test_refuses_changed_receipt_and_evaluation_fixture(conversion):
    rows, report = run(conversion, pin=False)
    assert rows == [] and report["receipts"][0]["reason"] == "receipt_hash_mismatch"
    conversion[3]["fixtures"]["melbourne"]["split"] = "test"
    rows, report = run(conversion)
    assert rows == [] and report["receipts"][0]["reason"] == "evaluation_fixture"


def test_refuses_source_in_both_splits(conversion):
    fixtures = conversion[3]["fixtures"]
    fixtures["held-out-melbourne"] = {**fixtures["melbourne"], "split": "test"}
    with pytest.raises(ValueError, match="both training and evaluation"):
        run(conversion)


def test_refuses_audio_outside_dataset_root(conversion):
    root, media_root, _, recipe, _ = conversion
    (media_root / "request.wav").rename(root / "outside.wav")
    (media_root / "request.wav").symlink_to(root / "outside.wav")
    rows, report = run(conversion)
    assert rows == [] and report["receipts"][0]["reason"] == "invalid_source_audio"


def test_refuses_changed_audio_and_manifest(conversion):
    _, media_root, manifest, _, _ = conversion
    with (media_root / "request.wav").open("ab") as handle:
        handle.write(b"changed")
    rows, report = run(conversion)
    assert rows == [] and report["receipts"][0]["reason"] == "invalid_source_audio"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="source manifest hash"):
        run(conversion)


def test_cli_writes_private_deterministic_bundle(conversion):
    root, media_root, manifest, _, _ = conversion
    run(conversion)
    args = ["--recipe", str(root / "recipe.json"), "--source-manifest", str(manifest),
            "--media-root", str(media_root)]
    first = root / "first"
    second = root / "second"
    assert main([*args, "--out", str(first), "--plan-only"]) == 0
    assert not first.exists()
    assert main([*args, "--out", str(first)]) == 0
    assert main([*args, "--out", str(second)]) == 0
    assert first.stat().st_mode & 0o777 == 0o700
    for name in ("trajectories.jsonl", "conversion.json"):
        assert (first / name).stat().st_mode & 0o777 == 0o600
        assert (first / name).read_bytes() == (second / name).read_bytes()
    report = json.loads((first / "conversion.json").read_bytes())
    assert report["trajectories_sha256"] == digest((first / "trajectories.jsonl").read_bytes())
    assert main([*args, "--out", str(first)]) == 2
