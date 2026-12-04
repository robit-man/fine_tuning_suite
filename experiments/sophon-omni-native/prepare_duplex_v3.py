"""Freeze the released Full-Duplex-Bench v3 recordings and local tool fixtures."""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import re
import runpy
import sys
import tempfile
import wave
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator


SOURCE_HASHES = {
    "benchmark_data_v2.json": "816bc3cb6266c0110ae55dfaca3676f0e894b5c2dca89210e5dc7f85338b4663",
    "lk_agent_tool.py": "7928c110f2cb982b85ff3d77b6c81a4e826c381c20b35898404c0f5b53a2489c",
    "mock_apis.py": "475cc7e896f0c7d88fdf07f400de0f527c06f70ab452527eb82cf5a25c17292d",
    "latency_injector.py": "7dd4ee424998c5dc2eda8b883498a45d3fab2d73f70d48c1552fd212237aef30",
}
ARCHIVE_SHA256 = "37545bd896f81718136598cf5be25d42ea9aa22efcd91f58370938d05d7d672f"
TYPES = {"str": "string", "int": "integer", "float": "number"}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tool_definitions(source: Path) -> list[dict]:
    """Read the upstream LiveKit signatures without importing its live agent."""
    tree = ast.parse(source.read_text())
    context = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AssistantFnc")
    tools = []
    for method in context.body:
        if not isinstance(method, ast.AsyncFunctionDef):
            continue
        decorator = next(node for node in method.decorator_list if isinstance(node, ast.Call))
        if not isinstance(decorator.func, ast.Name) or decorator.func.id != "ai_callable_decorator":
            raise ValueError(f"unexpected tool decorator on {method.name}")
        description = ast.literal_eval(next(kw.value for kw in decorator.keywords if kw.arg == "description"))
        parameters = method.args.args[1:]
        required_count = len(parameters) - len(method.args.defaults)
        defaults = dict(zip([arg.arg for arg in parameters[required_count:]], map(ast.literal_eval, method.args.defaults), strict=True))
        properties = {}
        for arg in parameters:
            kind = TYPES[ast.unparse(arg.annotation)]
            schema = {"type": kind}
            if arg.arg in defaults:
                schema["default"] = defaults[arg.arg]
                if defaults[arg.arg] is None:
                    schema["type"] = [kind, "null"]
            properties[arg.arg] = schema
        parameters_schema = {
            "type": "object", "properties": properties, "additionalProperties": False,
            "required": [arg.arg for arg in parameters[:required_count]],
        }
        tools.append({"type": "function", "name": method.name, "description": description, "parameters": parameters_schema})
    return tools


def load_upstream(source: Path) -> tuple[dict, list[dict], dict]:
    for name, expected in SOURCE_HASHES.items():
        if digest(source / name) != expected:
            raise ValueError(f"Full-Duplex-Bench v3 source hash changed for {name}")
    tools = tool_definitions(source / "lk_agent_tool.py")
    scenarios = json.loads((source / "benchmark_data_v2.json").read_text())["scenarios"]
    indexed = {scenario["id"]: scenario for scenario in scenarios}
    if len(indexed) != len(scenarios) or len(indexed) != 100:
        raise ValueError("invalid canonical scenario inventory")
    sys.path.insert(0, str(source))
    try:
        mocks = runpy.run_path(str(source / "mock_apis.py"))["MockAPIRegistry"].FUNCTIONS
    finally:
        sys.path.pop(0)
    if len(tools) != 12 or {tool["name"] for tool in tools} != mocks.keys():
        raise ValueError("upstream public tools and local mocks disagree")
    return indexed, tools, mocks


def resolve_reference(value, results: list):
    if not isinstance(value, str) or not value.startswith("$RESULT_"):
        return value
    ref = re.fullmatch(r"\$RESULT_(\d+)((?:\.[A-Za-z_]\w*|\[\d+\])+)", value)
    if ref is None:
        raise ValueError(f"unsupported result reference syntax: {value}")
    target = results[int(ref[1])]
    for field, index in re.findall(r"\.([A-Za-z_]\w*)|\[(\d+)\]", ref[2]):
        target = target[field] if field else target[int(index)]
    return target


def audit_calls(calls: list[dict], validators: dict, mocks: dict) -> tuple[list, list]:
    """Test the official expected calls against their public schema and mock payloads."""
    gaps = []
    results = []
    for index, call in enumerate(calls):
        name, supplied = call["function"], call["args"]
        args = {}
        missing = []
        for key, value in supplied.items():
            try:
                args[key] = resolve_reference(value, results)
            except (KeyError, IndexError, TypeError):
                missing.append(value)
        if missing:
            gaps.append({"call_index": index, "tool": name, "unresolved_result_references": missing})
            results.append(None)
            continue
        errors = [f"{'.'.join(map(str, issue.path))}: {issue.message}" for issue in validators[name].iter_errors(args)]
        if errors:
            gaps.append({"call_index": index, "tool": name, "schema_errors": errors})
        try:
            inspect.signature(mocks[name]).bind(**args)
        except TypeError as error:
            gaps.append({"call_index": index, "tool": name, "mock_signature_error": str(error)})
            results.append(None)
            continue
        results.append(mocks[name](**args))
    return results, gaps


def prepare(source: Path, release: Path) -> dict:
    archive = json.loads((release / "SOURCE_RECEIPT.json").read_text())
    if archive["archive_sha256"] != ARCHIVE_SHA256 or archive["examples"] != 100:
        raise ValueError("unexpected release archive receipt")
    scenarios, tools, mocks = load_upstream(source)
    validators = {tool["name"]: Draft202012Validator(tool["parameters"]) for tool in tools}
    rows = []
    audio_formats = Counter()
    for audio in sorted((release / "fdb_v3_data_released").glob("*/input.wav")):
        match = re.fullmatch(r"([a-z]+_\d{2})_([0-9a-f]{24})", audio.parent.name)
        if match is None:
            raise ValueError(f"unexpected release directory {audio.parent.name}")
        scenario_id, _ = match.groups()
        expected = scenarios[scenario_id]
        metadata = audio.with_name("metadata.json")
        recorded = json.loads(metadata.read_text())
        keys = expected.keys() | recorded.keys()
        if any(expected.get(key) != recorded.get(key) for key in keys - {"dialogue"}):
            raise ValueError(f"recording annotations changed for {scenario_id}")
        calls = expected["expected_tool_calls"]
        if expected["num_expected_calls"] != len(calls):
            raise ValueError(f"tool count mismatch for {scenario_id}")
        results, gaps = audit_calls(calls, validators, mocks)
        with wave.open(str(audio)) as wav:
            frames, rate = wav.getnframes(), wav.getframerate()
            if not frames or not rate:
                raise ValueError(f"empty recording for {scenario_id}")
            audio_formats[f"{rate}Hz/{wav.getnchannels()}ch/{wav.getsampwidth() * 8}bit"] += 1
        rows.append({
            "recording_id": audio.parent.name, "scenario_id": scenario_id,
            "input": audio.relative_to(release).as_posix(), "input_sha256": digest(audio),
            "metadata_sha256": digest(metadata), "duration_s": frames / rate,
            "domain": expected["domain"], "latency_profile": expected["latency_profile"],
            "state_rollback_test": expected["state_rollback_test"],
            "expected_calls": calls, "expected_mock_results": results, "upstream_fixture_gaps": gaps,
            "canonical_dialogue_differs": expected["dialogue"] != recorded["dialogue"],
        })
    if len(rows) != archive["examples"]:
        raise ValueError("released recording count differs from the archive receipt")
    report = {
        "recordings": len(rows), "unique_scenarios": len({row["scenario_id"] for row in rows}),
        "tool_count": len(tools), "calls_by_recording": dict(sorted(Counter(len(row["expected_calls"]) for row in rows).items())),
        "domains": dict(sorted(Counter(row["domain"] for row in rows).items())),
        "audio_formats": dict(sorted(audio_formats.items())),
        "rollback_recordings": sum(row["state_rollback_test"] for row in rows),
        "different_dialogue_recordings": sum(row["canonical_dialogue_differs"] for row in rows),
        "schema_gap_recordings": sum(any("schema_errors" in gap for gap in row["upstream_fixture_gaps"]) for row in rows),
        "mock_signature_gap_recordings": sum(any("mock_signature_error" in gap for gap in row["upstream_fixture_gaps"]) for row in rows),
        "reference_gap_recordings": sum(any("unresolved_result_references" in gap for gap in row["upstream_fixture_gaps"]) for row in rows),
    }
    return {
        "schema": "robit.full-duplex-bench-v3-intake.v1", "archive_sha256": ARCHIVE_SHA256,
        "source_sha256": SOURCE_HASHES, "tool_definitions": tools, "summary": report, "recordings": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pinned upstream v3 code directory")
    parser.add_argument("--release", type=Path, required=True, help="Local release directory carrying SOURCE_RECEIPT.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = prepare(args.source.resolve(strict=True), args.release.resolve(strict=True))
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.out.parent) as staging:
        json.dump(report, staging, indent=2)
        staging.write("\n")
        staging.flush()
        args.out.hardlink_to(staging.name)
    print(json.dumps({"summary": report["summary"], "sha256": digest(args.out)}))


if __name__ == "__main__":
    main()
