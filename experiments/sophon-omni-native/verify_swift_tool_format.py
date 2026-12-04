"""Run the stock Swift CPU renderer on Melbourne and a deterministic format-only scene."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from itertools import groupby
from pathlib import Path

from training_suite.datasets.sophon_swift_tool_rows import _render_swift_row
from training_suite.datasets.sophon_tool_trajectories import json_bytes, jsonl, load_object, read_audio, sha256


def fairview_fixture(manifest: Path, expected_digest: str) -> tuple[dict, dict]:
    raw = manifest.read_bytes()
    if sha256(raw) != expected_digest:
        raise ValueError("synthetic request manifest digest mismatch")
    requests = load_object(raw)
    if requests["schema"] != "robit.sophon-synthetic-teacher-requests.v1":
        raise ValueError("expected the staged synthetic request manifest")
    fixture, = [item for item in requests["rows"] if item["id"] == "fairview_library"]
    if (
        fixture["split"] != "train" or fixture["tool_policy"] != "read_only"
        or fixture["status"] != "awaiting_verified_live_teacher_capture"
        or fixture["scenario_path"] != "fairview_library.json"
    ):
        raise ValueError("Fairview must be a staged synthetic training request awaiting a live label")
    root = manifest.parent.resolve()
    scenario_data = (root / fixture["scenario_path"]).read_bytes()
    if sha256(scenario_data) != fixture["scenario_sha256"]:
        raise ValueError("Fairview scenario digest mismatch")
    scenario = load_object(scenario_data)
    media = read_audio(root, fixture)
    if (scenario["expected_name"], scenario["expected_arguments"], scenario["result"]) != (
        "get_library_hours", {"branch": "Fairview"}, {"status": "closed for maintenance"},
    ):
        raise ValueError("Fairview result differs from the deterministic smoke case")
    call_id = "deterministic_fairview_format_fixture"
    messages = [
        {"role": "system", "content": scenario["instructions"]},
        {"role": "user", "content": ""},
        {"role": "assistant", "content": "Let me check.", "tool_calls": [{
            "id": call_id, "name": scenario["expected_name"], "arguments": scenario["expected_arguments"],
        }]},
        {"role": "tool", "content": json_bytes(scenario["result"]).decode(), "tool_call_id": call_id},
        {"role": "assistant", "content": "The Fairview library is closed for maintenance."},
    ]
    return _render_swift_row(messages, scenario["tools"], root / media["path"]), {
        "label_origin": "deterministic_format_fixture", "fixture_id": fixture["id"],
        "audio_sha256": media["sha256"], "scenario_sha256": fixture["scenario_sha256"],
    }


def _decoded_tools(text: str) -> list[dict]:
    tools = []
    decoder = json.JSONDecoder()
    remaining = text.split("<tools>")[-1].split("</tools>", 1)[0].strip()
    while remaining:
        tool, end = decoder.raw_decode(remaining)
        tools.append(tool)
        remaining = remaining[end:].strip()
    return tools


def smoke(legacy: Path, manifest: Path, manifest_sha256: str, swift_preflight: Path, out: Path) -> dict:
    import torch

    if torch.version.cuda is not None or torch.cuda.is_available():
        raise RuntimeError("run this fixture with the CPU-only Swift environment")
    from sophon_swift import swift_register
    from swift.dataset import load_dataset
    from swift.model import get_model_processor
    from swift.template import get_template

    legacy_data = legacy.read_bytes()
    fairview, fairview_metadata = fairview_fixture(manifest, manifest_sha256)
    format_data = jsonl([load_object(legacy_data.splitlines()[0]), fairview])
    raw_rows = [load_object(line) for line in format_data.splitlines()]
    out.mkdir(mode=0o700)
    format_inputs = out / "format-only-input.jsonl"
    format_inputs.write_bytes(format_data)
    rows, validation = load_dataset(
        [str(format_inputs)], strict=True, num_proc=1, shuffle=False, load_from_cache_file=False,
    )
    assert len(rows) == 2 and validation is None
    model, processor = get_model_processor(
        str(swift_preflight / "DuplexJev-4B-Para"), model_type=swift_register.MODEL_TYPE,
        load_model=False, download_model=False, device_map="cpu",
    )
    assert model is None
    template = get_template(processor, template_type=swift_register.TEMPLATE_TYPE, max_length=4096)
    template.set_mode("train")
    observed = []
    encoded_rows = []
    for row, raw in zip(rows, raw_rows, strict=True):
        encoded = template.encode(row)
        encoded_rows.append(encoded)
        direct = template.encode(raw)
        tokens, labels = encoded["input_ids"], encoded["labels"]
        assert (direct["input_ids"], direct["labels"]) == (tokens, labels)
        assert all(label == -100 or label == token for label, token in zip(labels, tokens, strict=True))
        audio = [i for i, token in enumerate(tokens) if token == swift_register.AUDIO_TOKEN_INDEX]
        assert 0 < len(audio) == encoded["audio_token_len"].sum().item()
        assert all(labels[i] == -100 for i in audio) and encoded["audio_values"].device.type == "cpu"
        rendered = processor.decode(tokens, skip_special_tokens=False)
        request, result, continuation = raw["messages"][2:]
        call, = request["tool_calls"]
        assert call["id"] == result["tool_call_id"]
        function = call["function"]
        target = {"name": function["name"], "arguments": json.loads(function["arguments"])}
        native_call = "<tool_call>\n" + json.dumps(target, ensure_ascii=False) + "\n</tool_call>"
        native_result = "<tool_response>\n" + result["content"] + "\n</tool_response>"
        spans = [processor.decode(list(run), skip_special_tokens=False)
                 for active, run in groupby(labels, key=lambda label: label != -100) if active]
        assert spans == [request["content"] + native_call + "<|im_end|>", continuation["content"] + "<|im_end|>"]
        assert rendered.index(native_call) < rendered.index(native_result) < rendered.index(continuation["content"])
        assert rendered.count(native_result) == 1 and call["id"] not in rendered
        assert _decoded_tools(rendered) == raw["tools"]
        observed.append({"tool": target["name"], "advertised_functions": len(raw["tools"]),
                         "audio_positions": len(audio), "masked_tool_result": True,
                         "assistant_only_labels": True, "dataset_and_direct_render_equal": True})
    batch = template.data_collator(encoded_rows)
    assert batch["audio_values"].device.type == "cpu" and batch["audio_values"].shape[0] == 2
    return {
        "schema": "robit.sophon-swift-multigroup-format-smoke.v1", "passed": True,
        "purpose": "cpu_format_only", "legacy_export_sha256": sha256(legacy_data),
        "fixture_manifest_sha256": manifest_sha256, "tool_group_count": 2,
        "rows": [{"label_origin": "existing_verified_melbourne", **observed[0]},
                 {**fairview_metadata, **observed[1]}],
        "batched_audio_shape": list(batch["audio_values"].shape), "model_weights_loaded": False,
        "cuda_available": False, "training_performed": False,
        "environment": {name: version(name) for name in ("ms-swift", "torch", "transformers")},
        "swift_lock_sha256": sha256((swift_preflight / "uv.lock").read_bytes()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--fixture-manifest", type=Path, required=True)
    parser.add_argument("--fixture-manifest-sha256", required=True)
    parser.add_argument("--swift-preflight", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = smoke(args.legacy, args.fixture_manifest, args.fixture_manifest_sha256, args.swift_preflight, args.out)
    (args.out / "format-smoke.json").write_bytes(json_bytes(result) + b"\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
