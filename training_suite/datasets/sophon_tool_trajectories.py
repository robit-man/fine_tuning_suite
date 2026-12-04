"""Validate pinned Sophon probe receipts and build private single-round tool supervision.

The recipe pins the probe commit and source manifest digest, names deterministic
fixtures, and maps each receipt ID and digest to a fixture and manifest teacher.
Each fixture supplies the probe scenario, audio digest, reviewed prefaces and
grounded answers, split, and any case-insensitive argument fields. A training
fixture also supplies its path relative to the media root, tool policy, and
source provenance. Receipts lack embedded teacher identity and decode settings.

The converter reports a decision per receipt. The command exits with 0 if it
accepts a row, 1 if it accepts none, or 2 for a configuration or output error.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import tempfile
import wave
from pathlib import Path

from training_suite.models.audio import DEFAULT_MAX_AUDIO_BYTES

RECIPE_SCHEMA = "robit.sophon-tool-trajectory-recipe.v1"
RECORD_SCHEMA = "robit.acoustic-instruction.v2"
REPORT_SCHEMA = "robit.sophon-tool-trajectory-conversion.v1"
TEACHER_MODELS = {
    "adventists-ai/Sophon-Realtime-32B-E2E",
    "adventists-ai/Sophon-Realtime-32B-Flash",
    "adventists-ai/Sophon-Realtime-32B-Tag",
}
RUNTIME_REPO = "adventists-ai/sophon-realtime"
AUDIO_TRANSCRIPT = {"response.output_audio_transcript.delta", "response.audio_transcript.delta"}
AUDIO_DONE = {"response.output_audio.done", "response.audio.done"}


class RejectedReceipt(ValueError):
    """The exception message is a reason code safe to include in reports."""


def json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_object(data):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def reject_constant(_):
        raise ValueError("nonfinite JSON number")

    value = json.loads(data, object_pairs_hook=unique, parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def checked_hash(value, length=64):
    if not isinstance(value, str) or re.fullmatch(f"[0-9a-f]{{{length}}}", value) is None:
        raise ValueError(f"expected a {length}-character lowercase hex digest")
    return value


def normalize_speech(text):
    return " ".join(text.split()).casefold()


def fixture_definition(fixture):
    """Support the closed string-argument schemas captured by the stock probe."""
    scenario = fixture["scenario"]
    tools = scenario["tools"]
    names = [tool["name"] for tool in tools]
    expected_name = scenario["expected_name"]
    if len(names) != len(set(names)) or expected_name not in names:
        raise ValueError("expected one definition per tool and a declared target tool")
    tool = tools[names.index(expected_name)]
    schema = tool["parameters"]
    arguments = scenario["expected_arguments"]
    properties = schema["properties"]
    if (
        tool["type"] != "function" or schema["type"] != "object"
        or set(schema) != {"type", "properties", "required", "additionalProperties"}
        or schema["additionalProperties"] is not False
        or not set(schema["required"]) <= arguments.keys() <= properties.keys()
        or any(rule != {"type": "string"} for rule in properties.values())
        or any(not isinstance(value, str) for value in arguments.values())
        or not set(fixture["casefold_arguments"]) <= arguments.keys()
        or not isinstance(scenario["result"], dict)
    ):
        raise ValueError("unsupported sandbox fixture or invalid expected arguments")
    checked_hash(fixture["audio_sha256"])
    if fixture["split"] not in {"train", "validation", "test"}:
        raise ValueError("unrecognized fixture split")
    if fixture["split"] == "train":
        for key in ("audio_path", "source", "source_revision", "license", "language", "transcript"):
            if not isinstance(fixture[key], str) or not fixture[key].strip():
                raise ValueError(f"training fixture requires {key}")
        if fixture["tool_policy"] != "read_only":
            raise ValueError("training fixture requires a reviewed read-only tool policy")
    return scenario


def timestamp(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise RejectedReceipt("invalid_turn_evidence")
    return value


def timed_events(records, width):
    last = -1
    if not isinstance(records, list):
        raise RejectedReceipt("invalid_turn_evidence")
    for entry in records:
        if not isinstance(entry, list) or len(entry) != width or any(
            not isinstance(value, str) for value in entry[1:]
        ):
            raise RejectedReceipt("invalid_turn_evidence")
        current = timestamp(entry[0])
        if current < last:
            raise RejectedReceipt("invalid_turn_evidence")
        last = current
        yield entry


def read_turns(receipt, call):
    accepted = receipt["result_accepted_ms"]
    if accepted is None:
        raise RejectedReceipt("result_not_accepted")
    first_pcm = timestamp(receipt["first_pcm_ms"])
    result_pcm = timestamp(receipt["first_pcm_after_result_ms"])
    observed = timestamp(call["observed_ms"])
    accepted = timestamp(accepted)
    windows = []
    started = None
    stopped = None
    audio_done = []
    for time, kind in timed_events(receipt["events"], 2):
        if kind in {"error", "operation.error", "response.cancelled", "response.canceled",
                    "response.output_audio.cancelled", "response.output_audio.canceled"}:
            raise RejectedReceipt("invalid_turn_evidence")
        if kind == "input_audio_buffer.speech_stopped":
            stopped = time
        if kind == "response.created":
            if started is not None:
                raise RejectedReceipt("invalid_turn_evidence")
            started = time
        if kind in AUDIO_DONE:
            audio_done.append(time)
        if kind == "response.done":
            if started is None:
                raise RejectedReceipt("invalid_turn_evidence")
            windows.append((started, time))
            started = None
    if len(windows) != 2 or started is not None or stopped is None:
        raise RejectedReceipt("invalid_turn_evidence")
    before, after = windows
    if not (
        before[0] <= first_pcm < before[1] <= accepted < after[0] <= result_pcm < after[1]
        and stopped <= observed <= accepted
        and timestamp(receipt["input_complete_ms"]) <= accepted
        and any(result_pcm <= time <= after[1] for time in audio_done)
    ):
        raise RejectedReceipt("invalid_turn_evidence")
    captions = list(timed_events(receipt["caption_events"], 3))
    if any(
        kind in AUDIO_TRANSCRIPT and text.strip() and not any(start <= time <= end for start, end in windows)
        for time, kind, text in captions
    ):
        raise RejectedReceipt("invalid_turn_evidence")
    preface, answer = (
        "".join(text for time, kind, text in captions if start <= time <= end and kind in AUDIO_TRANSCRIPT).strip()
        for start, end in windows
    )
    return preface, answer, {
        "call_observed_ms": observed,
        "result_accepted_ms": accepted,
        "first_pcm_after_result_ms": result_pcm,
        "continuation_window_ms": after,
    }


def verify_receipt(receipt, fixture, scenario):
    if receipt["fixture_sha256"] != fixture["audio_sha256"]:
        raise RejectedReceipt("fixture_hash_mismatch")
    if (
        json_bytes(receipt["tool_definitions"]) != json_bytes(scenario["tools"])
        or json_bytes(receipt["tool_result_fixture"]) != json_bytes(scenario["result"])
    ):
        raise RejectedReceipt("sandbox_mismatch")
    calls = receipt["calls"]
    if not isinstance(calls, list):
        raise RejectedReceipt("malformed_receipt")
    if not calls:
        raise RejectedReceipt("missing_tool_call")
    if len(calls) != 1:
        raise RejectedReceipt("unexpected_call_count")
    call = calls[0]
    if not isinstance(call, dict):
        raise RejectedReceipt("malformed_receipt")
    call_id = call.get("call_id")
    arguments = call.get("arguments")
    expected = scenario["expected_arguments"]
    if (
        call.get("type") != "tool_call" or call.get("name") != scenario["expected_name"]
        or not isinstance(call_id, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,128}", call_id) is None
        or not isinstance(arguments, dict) or arguments.keys() != expected.keys()
        or any(not isinstance(value, str) for value in arguments.values())
    ):
        raise RejectedReceipt("tool_call_mismatch")
    caseless = set(fixture["casefold_arguments"])
    for key, value in arguments.items():
        matched = value == expected[key]
        if key in caseless:
            matched = value.strip().casefold() == expected[key].strip().casefold()
        if not matched:
            raise RejectedReceipt("tool_call_mismatch")
    preface, answer, evidence = read_turns(receipt, call)
    if normalize_speech(preface) not in {normalize_speech(text) for text in fixture["approved_prefaces"]}:
        raise RejectedReceipt("unreviewed_preface")
    if not answer or normalize_speech(answer) not in {normalize_speech(text) for text in fixture["grounded_answers"]}:
        raise RejectedReceipt("ungrounded_continuation")
    return {"id": call_id, "name": call["name"], "arguments": arguments}, preface, answer, evidence


def read_audio(root, fixture):
    relative = Path(fixture["audio_path"])
    path = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root) or path.suffix.lower() != ".wav":
        raise RejectedReceipt("invalid_source_audio")
    try:
        with path.open("rb") as handle:
            raw = handle.read(DEFAULT_MAX_AUDIO_BYTES + 1)
        if len(raw) > DEFAULT_MAX_AUDIO_BYTES or sha256(raw) != fixture["audio_sha256"]:
            raise RejectedReceipt("invalid_source_audio")
        with wave.open(io.BytesIO(raw), "rb") as wav:
            frames = wav.getnframes()
            width = wav.getsampwidth()
            channels = wav.getnchannels()
            rate = wav.getframerate()
            if not frames or not rate or len(wav.readframes(frames)) != frames * width * channels:
                raise RejectedReceipt("invalid_source_audio")
    except (OSError, wave.Error, EOFError) as exc:
        raise RejectedReceipt("invalid_source_audio") from exc
    return {
        "kind": "audio", "mime_type": "audio/wav", "path": relative.as_posix(),
        "sha256": fixture["audio_sha256"], "sample_rate_hz": rate, "channels": channels,
        "sample_width_bits": width * 8, "start_sample": 0, "end_sample": frames,
    }


def build_record(item, fixture, scenario, media_root, manifest, recipe, verified):
    if fixture["split"] != "train":
        raise RejectedReceipt("evaluation_fixture")
    teacher = item["teacher"]
    if teacher not in TEACHER_MODELS:
        raise RejectedReceipt("ineligible_teacher")
    media = read_audio(media_root, fixture)
    call, preface, answer, evidence = verified
    teacher_info = manifest["hub"][teacher]
    return {
        "schema": RECORD_SCHEMA,
        "id": item["id"],
        "group_id": media["sha256"],
        "split": "train",
        "task": "audio_conditioned_tool_call",
        "media": [media],
        "messages": [
            {"role": "system", "content": scenario["instructions"]},
            {"role": "user", "content": ""},
            {"role": "assistant", "content": preface, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": json_bytes(scenario["result"]).decode()},
            {"role": "assistant", "content": answer},
        ],
        "tools": scenario["tools"],
        "target": {"speech_text": answer, "tool_calls": [call]},
        "supervision": {
            "requires_audio": True, "language": fixture["language"], "transcript": fixture["transcript"],
            "expected_tool_policy": fixture["tool_policy"], "assistant_message_indices": [2, 4],
            "continuation_evidence": evidence, "speech_text_source": "runtime_audio_transcript",
        },
        "provenance": {
            "source": fixture["source"], "source_revision": fixture["source_revision"], "license": fixture["license"],
            "recipe_revision": recipe["probe_revision"], "parent_ids": [item["fixture"]],
            "current_visual_input": False, "teacher_model": teacher,
            "teacher_revision": checked_hash(teacher_info["revision"], 40),
            "teacher_license": teacher_info["license"],
            "runtime_revision": checked_hash(manifest["git"][RUNTIME_REPO], 40),
            "receipt_sha256": item["sha256"],
            "scenario_sha256": sha256(json_bytes(scenario)),
            "prompt_sha256": sha256(json_bytes({"instructions": scenario["instructions"], "tools": scenario["tools"]})),
            "generation_parameters": None, "seed": None, "judged": True,
        },
    }


def convert(recipe_path: Path, manifest_path: Path, media_root: Path, *, expected_recipe_sha256: str | None = None):
    """Return validated records and a digest-bound report for every input receipt."""
    recipe_data = recipe_path.read_bytes()
    recipe_hash = sha256(recipe_data)
    if expected_recipe_sha256 is not None and recipe_hash != checked_hash(expected_recipe_sha256):
        raise ValueError("converter recipe SHA-256 mismatch")
    recipe = load_object(recipe_data)
    if recipe["schema"] != RECIPE_SCHEMA:
        raise ValueError("unsupported converter recipe schema")
    checked_hash(recipe["probe_revision"], 40)
    manifest_data = manifest_path.read_bytes()
    manifest_hash = sha256(manifest_data)
    if manifest_hash != checked_hash(recipe["source_manifest_sha256"]):
        raise ValueError("source manifest hash mismatch")
    manifest = load_object(manifest_data)
    if manifest["schema"] != "robit.sophon-omni-sources.v1":
        raise ValueError("unsupported source manifest schema")
    media_root = media_root.resolve(strict=True)
    if not media_root.is_dir():
        raise ValueError("media root must be a directory")
    fixtures = recipe["fixtures"]
    scenarios = {key: fixture_definition(fixture) for key, fixture in fixtures.items()}
    train = {fixture["audio_sha256"] for fixture in fixtures.values() if fixture["split"] == "train"}
    held_out = {fixture["audio_sha256"] for fixture in fixtures.values() if fixture["split"] != "train"}
    if train & held_out:
        raise ValueError("audio source group occurs in both training and evaluation")
    items = recipe["receipts"]
    if not items or len({item["id"] for item in items}) != len(items) or len(
        {item["sha256"] for item in items}
    ) != len(items):
        raise ValueError("recipe must list uniquely identified, unique receipts")
    rows, receipt_reports = [], []
    for item in items:
        item_hash = checked_hash(item["sha256"])
        fixture = fixtures[item["fixture"]]
        scenario = scenarios[item["fixture"]]
        decision = {"id": item["id"], "teacher": item["teacher"],
                    "fixture": item["fixture"], "receipt_sha256": item_hash}
        receipt_path = recipe_path.parent / item["path"]
        try:
            raw = receipt_path.read_bytes()
            if sha256(raw) != item_hash:
                raise RejectedReceipt("receipt_hash_mismatch")
            receipt = load_object(raw)
            verified = verify_receipt(receipt, fixture, scenario)
        except RejectedReceipt as exc:
            decision["reason"] = str(exc)
        except OSError:
            decision["reason"] = "unreadable_receipt"
        except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
            decision["reason"] = "malformed_receipt"
        else:
            try:
                row = build_record(item, fixture, scenario, media_root, manifest, recipe, verified)
            except RejectedReceipt as exc:
                decision["reason"] = str(exc)
            else:
                rows.append(row)
                decision["reason"] = "accepted"
                decision["evidence"] = row["supervision"]["continuation_evidence"]
        receipt_reports.append(decision)
    return rows, {
        "schema": REPORT_SCHEMA, "recipe_sha256": recipe_hash, "source_manifest_sha256": manifest_hash,
        "trajectories_sha256": sha256(jsonl(rows)), "accepted": len(rows), "rejected": len(items) - len(rows),
        "source_groups": len({row["group_id"] for row in rows}), "receipts": receipt_reports,
    }


def jsonl(rows):
    return b"".join(json_bytes(row) + b"\n" for row in rows)


def write_bundle(path, rows, report):
    if path.exists():
        raise FileExistsError(f"output directory already exists: {path}")
    with tempfile.TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir(mode=0o700)
        for name, data in (("trajectories.jsonl", jsonl(rows)), ("conversion.json", json_bytes(report) + b"\n")):
            output = bundle / name
            output.touch(mode=0o600)
            output.write_bytes(data)
        bundle.rename(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, type=Path, help="Conversion recipe with pinned receipt SHA-256s")
    parser.add_argument("--source-manifest", required=True, type=Path, help="Pinned Sophon source manifest")
    parser.add_argument("--media-root", required=True, type=Path, help="Dataset root for source WAV paths")
    parser.add_argument("--out", required=True, type=Path, help="New output directory under an existing parent")
    parser.add_argument("--plan-only", action="store_true", help="Validate inputs and print the report")
    args = parser.parse_args(argv)
    try:
        rows, report = convert(args.recipe, args.source_manifest, args.media_root)
        if not args.plan_only:
            write_bundle(args.out, rows, report)
    except (KeyError, TypeError, OSError, ValueError) as exc:
        print(json.dumps({"status": "failed", "reason": str(exc)}))
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
