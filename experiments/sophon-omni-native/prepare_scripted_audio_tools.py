"""Generate disjoint synthetic speech and execute scripted read-only tool trajectories."""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import wave
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator

from prepare_sophon_audio_tool_holdout import SAMPLE_RATE, audio_fixture, speech_workers, tool, write_bytes, write_json
from training_suite.datasets.sophon_tool_trajectories import RECORD_SCHEMA, json_bytes, read_audio, sha256

TOOLS = [
    tool("find_branch", "Find the directory entry for the named library branch.", {"branch": "string"}),
    tool("read_branch_hours", "Read opening hours by the directory entry ID.", {"entry_id": "string"}),
    tool("find_route", "Look up current service status for a named transit line.", {"route": "string"}),
    tool("find_delivery", "Look up delivery status for the exact tracking reference.", {"reference": "string"}),
]
PROMPT = (
    "Use the directory for library hours. Look up the caller's stated branch first, then use the returned entry ID. "
    "Check delivery and transit when requested. Report the actual results. Retry a temporary lookup failure only once. "
    "Ask a short clarifying question if the caller leaves out the branch, route, or reference needed for a lookup."
)
BRANCHES = (
    ("Briar Hill", "nine in the morning"),
    ("Kingfisher", "ten in the morning"),
    ("Cypress Grove", "half past eight in the morning"),
    ("Magnolia Park", "eleven in the morning"),
    ("Pine Terrace", "noon"),
    ("Sycamore", "half past nine in the morning"),
)
PAIRINGS = (
    ("orange", "raven", "on schedule", "out for delivery"),
    ("teal", "aster", "running twenty minutes late", "ready for pickup"),
    ("gold", "ripple", "temporarily suspended", "delivered at noon"),
    ("indigo", "sparrow", "running five minutes late", "waiting for dispatch"),
    ("white", "oyster", "running normally", "still at the depot"),
    ("bronze", "fern", "running hourly", "on the way"),
)


def call(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


def source_cases():
    for index, (branch, opens) in enumerate(BRANCHES):
        entry = f"directory-{70 + index}"
        yield {
            "id": f"branch-hours-{index}", "behavior": "dependent_tools",
            "request": f"What time does the {branch} library open today?",
            "rounds": [[call("find_branch", branch=branch)], [call("read_branch_hours", entry_id=entry)]],
            "directory": {
                "find_branch": {branch: [{"branch": branch, "entry_id": entry}]},
                "read_branch_hours": {entry: [{"opens": opens}]},
            },
            "prefaces": ["I'll check the directory.", ""],
            "answer": f"The {branch} library opens at {opens}.",
        }
    for index, (route, code, transit, delivery) in enumerate(PAIRINGS):
        yield {
            "id": f"route-and-delivery-{index}", "behavior": "parallel_tools",
            "request": f"Is the {route} line running, and can you track my delivery with reference {code}?",
            "rounds": [[call("find_route", route=route), call("find_delivery", reference=code)]],
            "directory": {"find_route": {route: [{"status": transit}]}, "find_delivery": {code: [{"status": delivery}]}},
            "prefaces": ["I'll check both."],
            "answer": f"The {route} line is {transit}, and your package is {delivery}.",
        }
    for index, (route, status) in enumerate([("maroon", "running normally"), ("lavender", "running ten minutes late")]):
        request = call("find_route", route=route)
        yield {
            "id": f"route-retry-{index}", "behavior": "retryable_error",
            "request": f"Could you find out the current status of the {route} transit line?",
            "rounds": [[request], [request]],
            "directory": {"find_route": {route: [{"error": "temporarily unavailable", "retryable": True}, {"status": status}]}},
            "prefaces": ["I'll check.", "I'll try once more."],
            "answer": f"The {route} line is {status}.",
        }
    for index, (request, answer) in enumerate([
        ("What time does the library open?", "Which library branch should I check?"),
        ("Could you tell me where my delivery is?", "What is the tracking reference?"),
        ("Can you check whether my line is running?", "Which transit line should I check?"),
    ]):
        yield {"id": f"clarification-{index}", "behavior": "clarification", "request": request, "rounds": [],
               "directory": {}, "prefaces": [], "answer": answer}
    for index, (request, answer) in enumerate([
        ("What is the plural of child?", "The plural of child is children."),
        ("Please say good evening.", "Good evening."),
        ("How many sides does a hexagon have?", "A hexagon has six sides."),
    ]):
        yield {"id": f"conversation-{index}", "behavior": "no_tool", "request": request, "rounds": [],
               "directory": {}, "prefaces": [], "answer": answer}


def replay(case: dict) -> tuple[list[dict], list[int]]:
    schemas = {item["name"]: Draft202012Validator(item["parameters"]) for item in TOOLS}
    messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": ""}]
    targets, used = [], Counter()
    for actions, preface in zip(case["rounds"], case["prefaces"], strict=True):
        targets.append(len(messages))
        calls = [{**action, "id": f"fixture-call-{len(messages)}-{i}"} for i, action in enumerate(actions)]
        messages.append({"role": "assistant", "content": preface, "tool_calls": calls})
        for request in calls:
            name = request["name"]
            schemas[name].validate(request["arguments"])
            key, = request["arguments"].values()
            response = case["directory"][name][key][used[name, key]]
            used[name, key] += 1
            if name == "read_branch_hours" and not any(
                msg.get("role") == "tool" and json.loads(msg["content"]).get("entry_id") == key for msg in messages
            ):
                raise ValueError("dependent calls require the prior fixture result")
            messages.append({"role": "tool", "tool_call_id": request["id"], "content": json_bytes(response).decode()})
    if used != Counter({(name, key): len(results) for name, choices in case["directory"].items()
                       for key, results in choices.items()}):
        raise ValueError("scripted trajectory did not execute the complete fixture result sequence")
    targets.append(len(messages))
    messages.append({"role": "assistant", "content": case["answer"]})
    return messages, targets


def transcript_key(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def prepare(out: Path, excluded: list[Path], workers: dict) -> dict:
    excluded_hashes, excluded_text = set(), set()
    manifests = {}
    for path in excluded:
        raw = path.read_bytes()
        source = json.loads(raw)
        schema = source["schema"]
        if schema == "robit.sophon-audio-tool-holdout.v1":
            rows, audio_key, text_key = source["rows"], "audio_sha256", "spoken_request"
        elif schema == "robit.sophon-native-tool-holdout.v1":
            rows, audio_key, text_key = source["cases"], "wav_sha256", "utterance"
        else:
            raise ValueError("a pinned held-out audio tool manifest is required")
        if schema in manifests:
            raise ValueError("a held-out audio benchmark was supplied more than once")
        manifests[schema] = sha256(raw)
        excluded_hashes.update(row[audio_key] for row in rows)
        excluded_text.update(transcript_key(row[text_key]) for row in rows if row.get(text_key))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    cases = list(source_cases())
    records = []
    groups = Counter()
    for case in cases:
        if transcript_key(case["request"]) in excluded_text:
            raise ValueError("scripted request matches a held-out transcript")
        messages, targets = replay(case)
        groups[case["behavior"]] += 1
        for voice in ("en-us", "en-gb"):
            round_id = case["id"] + "-" + voice
            pcm = audio_fixture(round_id, case["request"], voice, workers=workers)
            samples = io.BytesIO()
            with wave.open(samples, "wb") as wav:
                wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
                wav.writeframes(pcm)
            filename = round_id + ".wav"
            digest = write_bytes(out / filename, samples.getvalue())
            if digest in excluded_hashes:
                raise ValueError("duplicate or held-out speech recording")
            excluded_hashes.add(digest)
            media = read_audio(out.resolve(), {"audio_path": filename, "audio_sha256": digest})
            records.append({
                "schema": RECORD_SCHEMA, "id": round_id, "group_id": case["id"], "split": "train",
                "task": "audio_conditioned_tool_call", "tools": TOOLS, "messages": messages, "media": [media],
                "supervision": {"assistant_message_indices": targets, "requires_audio": True,
                                "expected_tool_policy": "read_only", "transcript": case["request"]},
                "provenance": {"judged": True, "source_kind": "scripted_sandbox", "behavior": case["behavior"],
                               "speech_worker": workers[voice].url, "scenario_sha256": sha256(json_bytes(case))},
            })
    rows = b"".join(json_bytes(row) + b"\n" for row in records)
    report = {
        "schema": "robit.sophon-scripted-audio-tools.v1",
        "trajectory_sha256": write_bytes(out / "trajectories.jsonl", rows),
        "heldout_manifest_sha256": manifests, "groups_by_behavior": dict(groups), "recordings": len(records),
        "assistant_targets": sum(len(row["supervision"]["assistant_message_indices"]) for row in records),
        "speech_engine": "Sophon Talker",
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
    }
    write_json(out / "report.json", report)
    return report


def screen(trajectories: Path, review: Path, expected_review_sha256: str, out: Path) -> dict:
    """Select complete audible requests and keep the same rows for both matched training arms."""
    evidence = review.read_bytes()
    if sha256(evidence) != expected_review_sha256:
        raise ValueError("the independent ASR review does not match its digest")
    source = trajectories.read_bytes()
    judgments = json.loads(evidence)["rows"]
    accepted = []
    rejected = []
    per_behavior = Counter()
    seen = set()
    for line in source.splitlines(keepends=True):
        record = json.loads(line)
        identity = record["id"]
        receipt = judgments[identity]
        if identity in seen or receipt["audio_sha256"] != record["media"][0]["sha256"]:
            raise ValueError("ASR review does not match the synthetic waveform")
        seen.add(identity)
        if receipt["expected_spoken_values"]:
            retain = receipt["small_all_values"] and receipt["turbo_all_values"]
            reject_reason = "typed_values_differ_across_recognizers"
        else:
            retain = any(transcript_key(receipt[model]) == transcript_key(receipt["transcript"]) for model in ("small", "turbo"))
            reject_reason = "neither_recognizer_recovered_the_request"
        if retain:
            accepted.append(line)
            per_behavior[record["provenance"]["behavior"]] += 1
        else:
            rejected.append({"id": identity, "reason": reject_reason})
    if not accepted or seen != judgments.keys():
        raise ValueError("ASR review must cover the complete scripted corpus")
    records = [json.loads(line) for line in accepted]
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {
        "accepted_sha256": write_bytes(out / "trajectories.jsonl", b"".join(accepted)),
        "asr_review_sha256": expected_review_sha256, "source_manifest_sha256": sha256(source),
        "recordings": len(records), "groups": len({row["group_id"] for row in records}),
        "targets": sum(len(row["supervision"]["assistant_message_indices"]) for row in records),
        "recordings_by_behavior": dict(per_behavior), "rejected": rejected,
    }
    write_bytes(out / "selection.json", (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heldout-manifest", type=Path, action="append")
    parser.add_argument("--screen-trajectories", type=Path)
    parser.add_argument("--input-asr-review", type=Path)
    parser.add_argument("--input-asr-review-sha256")
    parser.add_argument("--speech-worker-url")
    parser.add_argument("--alternate-speech-worker-url")
    args = parser.parse_args()
    screening = (args.screen_trajectories, args.input_asr_review, args.input_asr_review_sha256)
    if all(screening) and not args.heldout_manifest:
        result = screen(*screening, args.out)
    elif args.heldout_manifest and args.speech_worker_url and not any(screening):
        workers = speech_workers(args.speech_worker_url, args.alternate_speech_worker_url)
        result = prepare(args.out, args.heldout_manifest, workers)
    else:
        parser.error("generation requires held-out manifests and a Sophon worker; ASR screening requires all three review inputs")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
