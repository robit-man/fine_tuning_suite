from __future__ import annotations

import json
import wave
from copy import deepcopy

import pytest

from training_suite.datasets import sophon_swift_tool_rows as exporter
from training_suite.datasets.sophon_tool_trajectories import (
    RECIPE_SCHEMA,
    RECORD_SCHEMA,
    convert as verify_trajectories,
    json_bytes,
    jsonl,
    read_audio,
    sha256,
)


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


@pytest.fixture
def pinned_scenes(tmp_path):
    """Synthetic receipts exercise verification without standing in for live teacher labels."""
    teachers = ["adventists-ai/Sophon-Realtime-32B-E2E", "adventists-ai/Sophon-Realtime-32B-Flash"]
    manifest = tmp_path / "source-manifest.json"
    manifest.write_bytes(json_bytes({
        "schema": "robit.sophon-omni-sources.v1",
        "hub": {teacher: {"revision": str(index) * 40, "license": "apache-2.0"}
                for index, teacher in enumerate(teachers, 1)},
        "git": {"adventists-ai/sophon-realtime": "3" * 40},
    }))
    scenes = [
        ("weather", "get_weather", "city", "Oslo", {"forecast": "sunny"}, "It will be sunny."),
        ("library", "get_library_hours", "branch", "Fairview", {"status": "closed"}, "The library is closed."),
        ("holdout", "get_library_hours", "branch", "Avalon", {"status": "open"}, "The library is open."),
    ]
    tools = [
        {"type": "function", "name": name, "description": f"Read {argument} status.", "parameters": {
            "type": "object", "properties": {argument: {"type": "string"}},
            "required": [argument], "additionalProperties": False,
        }}
        for _, name, argument, *_ in scenes[:2]
    ]
    recipe = {"schema": RECIPE_SCHEMA, "probe_revision": "a" * 40,
              "source_manifest_sha256": sha256(manifest.read_bytes()), "fixtures": {}, "receipts": []}
    for index, (key, name, argument, value, result, answer) in enumerate(scenes, 1):
        args = {argument: value}
        scene_tools = tools[:1] if key == "weather" else tools
        wav = tmp_path / f"{key}.wav"
        with wave.open(str(wav), "wb") as stream:
            stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
            stream.writeframes(bytes((index, 0)) * 320)
        audio_hash = sha256(wav.read_bytes())
        recipe["fixtures"][key] = {
            "split": "test" if key == "holdout" else "train", "tool_policy": "read_only",
            "source": f"deterministic-test/{key}", "source_revision": "4" * 40, "license": "CC0-1.0",
            "language": "en", "transcript": f"Look up {value}.",
            "audio_sha256": audio_hash, "audio_path": wav.name,
            "casefold_arguments": [], "approved_prefaces": ["Checking."], "grounded_answers": [answer],
            "scenario": {"instructions": "Use the read-only tool.", "tools": scene_tools,
                         "expected_name": name, "expected_arguments": args, "result": result},
        }
        receipt = tmp_path / f"receipt-{key}.json"
        receipt.write_bytes(json_bytes({
            "fixture_sha256": audio_hash, "tool_definitions": scene_tools, "tool_result_fixture": result,
            "input_complete_ms": 3, "first_pcm_ms": 6, "result_accepted_ms": 10,
            "first_pcm_after_result_ms": 13,
            "calls": [{"type": "tool_call", "call_id": f"call_{key}", "name": name,
                      "arguments": args, "observed_ms": 8}],
            "events": [[2, "input_audio_buffer.speech_stopped"], [4, "response.created"],
                       [9, "response.done"], [11, "response.created"], [14, "response.output_audio.done"],
                       [15, "response.done"]],
            "caption_events": [[5, "response.output_audio_transcript.delta", "Checking."],
                               [12, "response.output_audio_transcript.delta", answer]],
        }))
        recipe["receipts"].append({
            "id": f"synthetic-test-{key}", "path": receipt.name, "sha256": sha256(receipt.read_bytes()),
            "teacher": teachers[(index - 1) % 2], "fixture": key,
        })
    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_bytes(json_bytes(recipe))
    records, report = verify_trajectories(recipe_path, manifest, tmp_path)
    assert [row["reason"] for row in report["receipts"]] == ["accepted", "accepted", "evaluation_fixture"]
    source = tmp_path / "converter-output.jsonl"
    source.write_bytes(jsonl(records))
    return source, records, {
        "recipe": recipe_path, "source_manifest": manifest, "recipe_sha256": report["recipe_sha256"],
    }


def test_swift_export_replays_pinned_recipe_and_preserves_each_scene(pinned_scenes, tmp_path):
    source, records, pins = pinned_scenes
    rows, report = exporter.convert(source, tmp_path, **pins)
    assert report["source_groups"] == 2
    assert report["recipe_sha256"] == pins["recipe_sha256"]
    for row, evidence, source_record in zip(rows, report["rows"], records, strict=True):
        call = row["messages"][2]["tool_calls"][0]
        reviewed_call = source_record["target"]["tool_calls"][0]
        assert call["function"]["name"] == reviewed_call["name"]
        assert json.loads(call["function"]["arguments"]) == reviewed_call["arguments"]
        assert call["id"] == row["messages"][3]["tool_call_id"]
        assert row["messages"][3]["content"] == source_record["messages"][3]["content"]
        assert row["tools"] == [
            {"type": "function", "function": {k: v for k, v in tool.items() if k != "type"}}
            for tool in source_record["tools"]
        ]
        assert evidence["source"] == source_record["provenance"]["source"]
        assert evidence["group_id"] == source_record["group_id"]
        assert evidence["audio_span"] == {"sample_rate_hz": 16_000, "start_sample": 0, "end_sample": 320}
        assert evidence["continuation_evidence"]["continuation_window_ms"] == [11, 15]


@pytest.mark.parametrize("field", ["receipt_sha256", "teacher_model", "teacher_revision", "source", "scenario_sha256"])
def test_swift_export_rejects_unpaired_recipe_provenance(pinned_scenes, tmp_path, field):
    source, records, pins = pinned_scenes
    records[1]["provenance"][field] = records[0]["provenance"][field] if field != "scenario_sha256" else "b" * 64
    source.write_bytes(jsonl(records))
    with pytest.raises(ValueError, match="differs from the pinned converter record"):
        exporter.convert(source, tmp_path, **pins)


def test_swift_export_requires_recipe_pins_and_refuses_holdouts(pinned_scenes, tmp_path):
    source, records, pins = pinned_scenes
    with pytest.raises(ValueError, match="recipe, recipe SHA-256, and source manifest"):
        exporter.convert(source, tmp_path, recipe=pins["recipe"])
    with pytest.raises(ValueError, match="recipe SHA-256 mismatch"):
        exporter.convert(source, tmp_path, **{**pins, "recipe_sha256": "0" * 64})
    records[1]["id"] = "synthetic-test-holdout"
    records[1]["split"] = "test"
    source.write_bytes(jsonl(records))
    with pytest.raises(ValueError, match="expected a training split"):
        exporter.convert(source, tmp_path, **pins)
    records[1]["split"] = "train"
    source.write_bytes(jsonl(records))
    with pytest.raises(ValueError, match="evaluation_fixture"):
        exporter.convert(source, tmp_path, **pins)


@pytest.mark.parametrize(("filename", "reason"), [
    ("receipt-library.json", "receipt_hash_mismatch"),
    ("library.wav", "invalid_source_audio"),
    ("source-manifest.json", "source manifest hash mismatch"),
])
def test_swift_export_revalidates_pinned_files(pinned_scenes, tmp_path, filename, reason):
    source, _, pins = pinned_scenes
    with (tmp_path / filename).open("ab") as file:
        file.write(b"changed")
    with pytest.raises(ValueError, match=reason):
        exporter.convert(source, tmp_path, **pins)
