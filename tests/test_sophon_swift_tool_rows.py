from __future__ import annotations

import json
import wave
from copy import deepcopy

import pytest

from training_suite.datasets import sophon_swift_tool_rows as exporter
from training_suite.datasets.sophon_tool_trajectories import RECORD_SCHEMA, json_bytes, jsonl, read_audio, sha256


@pytest.fixture
def reviewed(tmp_path, monkeypatch):
    audio = tmp_path / "request.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
        stream.writeframes(b"\x10\x00" * 480)
    audio_hash = sha256(audio.read_bytes())
    media = read_audio(tmp_path, {"audio_path": audio.name, "audio_sha256": audio_hash})
    monkeypatch.setattr(exporter, "MELBOURNE_AUDIO_SHA256", audio_hash)

    tools = [{
        "type": "function", "name": "get_weather", "description": "Look up a city forecast.",
        "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"],
            "additionalProperties": False,
        },
    }]
    instructions = "Use the weather tool before answering."
    result = {"city": "Melbourne", "forecast": "light rain"}
    scenario = {
        "instructions": instructions, "tools": tools, "expected_name": "get_weather",
        "expected_arguments": {"city": "Melbourne"}, "result": result,
    }
    scenario_hash = sha256(json_bytes(scenario))
    monkeypatch.setattr(exporter, "MELBOURNE_SCENARIO_SHA256", scenario_hash)

    call = {"id": "call_fixture", "name": "get_weather", "arguments": {"city": "melbourne"}}
    answer = "There will be light rain."
    record = {
        "schema": RECORD_SCHEMA, "id": "teacher-1", "group_id": audio_hash,
        "split": "train", "task": "audio_conditioned_tool_call",
        "media": [media], "tools": tools,
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": ""},
            {"role": "assistant", "content": "Let me check.", "tool_calls": [call]},
            {"role": "tool", "content": json_bytes(result).decode(), "tool_call_id": call["id"]},
            {"role": "assistant", "content": answer},
        ],
        "target": {"speech_text": answer, "tool_calls": [deepcopy(call)]},
        "supervision": {
            "requires_audio": True, "expected_tool_policy": "read_only",
            "assistant_message_indices": [2, 4], "transcript": "Will it rain in Melbourne?",
        },
        "provenance": {
            "judged": True, "current_visual_input": False, "source": exporter.MELBOURNE_SOURCE,
            "source_revision": exporter.MELBOURNE_REVISION, "license": "Apache-2.0",
            "teacher_model": "adventists-ai/Sophon-Realtime-32B-E2E",
            "teacher_revision": "a" * 40, "teacher_license": "apache-2.0", "receipt_sha256": "b" * 64,
            "scenario_sha256": scenario_hash, "prompt_sha256": sha256(json_bytes({
                "instructions": instructions, "tools": tools,
            })),
        },
    }
    return record, audio


def test_swift_export_preserves_audio_tool_roles_ids_and_loss_flags(reviewed, tmp_path):
    record, audio = reviewed
    second = deepcopy(record)
    second["id"] = "teacher-2"
    second["messages"][2]["tool_calls"][0]["id"] = "call_second"
    second["messages"][3]["tool_call_id"] = "call_second"
    second["target"]["tool_calls"][0]["id"] = "call_second"
    source = tmp_path / "reviewed.jsonl"
    source.write_bytes(jsonl([record, second]))
    out = tmp_path / "swift"
    assert exporter.main(["--source", str(source), "--media-root", str(tmp_path), "--out", str(out)]) == 0
    rows, report = exporter.convert(source, tmp_path)
    assert (out / "trajectories.jsonl").read_bytes() == jsonl(rows)
    assert json.loads((out / "conversion.json").read_text()) == report
    assert report["source_groups"] == 1
    assert report["trajectories_sha256"] == sha256(jsonl(rows))
    assert [entry["tool_call_id"] for entry in report["rows"]] == ["call_fixture", "call_second"]

    row = rows[0]
    messages = row["messages"]
    assert row["audios"] == [str(audio.resolve())]
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert [message["loss"] for message in messages] == [False, False, True, False, True]
    assert messages[1]["content"] == "<audio>" and record["supervision"]["transcript"].encode() not in jsonl(rows)
    call = messages[2]["tool_calls"][0]
    assert call["id"] == messages[3]["tool_call_id"] == "call_fixture"
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "melbourne"}
    assert messages[3]["content"] == record["messages"][3]["content"]
    assert row["tools"][0]["function"]["parameters"] == record["tools"][0]["parameters"]


@pytest.mark.parametrize(("path", "value", "reason"), [
    (("provenance", "source"), "full-duplex-bench/v1", "pinned Melbourne fixture"),
    (("provenance", "source"), "full-duplex-bench/v3", "pinned Melbourne fixture"),
    (("provenance", "source"), "seattle-acoustic-tool-v1.wav", "pinned Melbourne fixture"),
    (("split",), "test", "pinned Melbourne fixture"),
    (("messages", 1, "content"), "Will it rain in Melbourne?", "audio-only"),
    (("messages", 3, "role"), "assistant", "causal system, user, assistant, tool, assistant order"),
    (("messages", 3, "tool_call_id"), "call_wrong", "does not match the original assistant call"),
    (("messages", 3, "content"), '{"city":"Melbourne","forecast":"snow"}', "reviewed Melbourne scenario"),
    (("supervision", "assistant_message_indices"), [4], "both reviewed Melbourne assistant targets"),
    (("media", 0, "start_sample"), 1, "complete reviewed mono PCM16 WAV span"),
])
def test_swift_export_rejects_changes_to_reviewed_evidence(reviewed, tmp_path, path, value, reason):
    record, _ = reviewed
    current = record
    for field in path[:-1]:
        current = current[field]
    current[path[-1]] = value
    source = tmp_path / "reviewed.jsonl"
    source.write_bytes(jsonl([record]))
    with pytest.raises(ValueError, match=f"line 1: .*{reason}"):
        exporter.convert(source, tmp_path)
