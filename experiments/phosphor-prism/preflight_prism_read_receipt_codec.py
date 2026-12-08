"""Pin the observed Phosphor tool context and check the Qwen4 supervision codec."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from sophon_harness import tools
from sophon_harness.tools import PortalTools, active_tools

from fit_prism_receipt_adapter import read_receipt_serving_prompt, sha
from training_suite.models.qwen4_audio_backplane import verified_qwen4_codec
from training_suite.sophon_harness_session import phosphor_live_prompt
from training_suite.sophon_native_server import _speech_prompt


def serving_catalog(raw_catalog):
    if hasattr(tools, "adapter_catalog"):
        return tools.published_tool_definitions(tools.adapter_catalog(raw_catalog["tools"]))

    # Archived harness revisions materialize extensions only in the live portal client.
    def request(req):
        if (req.method, req.url.path) != ("GET", "/api/tools"):
            raise ValueError("catalog replay only admits the recorded discovery response")
        return httpx.Response(200, json=raw_catalog)

    with TemporaryDirectory(prefix="prism-receipt-catalog-") as directory:
        token = Path(directory) / "offline.token"
        token.touch(mode=0o600)
        token.write_text("offline-catalog-fixture-with-a-placeholder-token\n")
        with PortalTools("http://127.0.0.1:1", token, transport=httpx.MockTransport(request)) as portal:
            return portal.definitions


def target_tokens(encoder, history, tools, target, options):
    prefix = encoder.render_tokens(history, tools, add_generation_prompt=True, **options)
    ids, labels = encoder.render_tokens_and_labels([*history, target], tools, **options)
    if (ids[:len(prefix)] != prefix or len(ids) != len(labels) or len(ids) <= len(prefix)
            or labels[len(prefix)] == -100):
        raise ValueError("read-receipt target does not preserve the native serving prefix")
    suffix = ids[len(prefix):]
    supervised = [label for label in labels[len(prefix):] if label != -100]
    return prefix, suffix, supervised


def verify_target(row, kind, system, catalog, initial, encoder, tokenizer, codec, options):
    target = row[kind][-1]
    spoken = [system, *row[kind][:-1]]
    real_prompt, tools = read_receipt_serving_prompt(spoken, catalog)
    intended = [entry["function"] for entry in target.get("tool_calls", ())]
    visible = {entry["function"]["name"] for entry in tools}
    if any(call["name"] not in visible for call in intended):
        raise ValueError(f"the target calls a tool outside the native serving catalog: {row['id']}")
    prefix, suffix, labels = target_tokens(encoder, real_prompt, tools, target, options)
    audio = [real_prompt[0], {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": ""}]},
             *real_prompt[2:]]
    audio_prefix, audio_suffix, audio_labels = target_tokens(encoder, audio, tools, target, options)
    if (suffix, labels) != (audio_suffix, audio_labels):
        raise ValueError(f"read-receipt audio changed the target tokens: {row['id']}")
    marker, = tokenizer.tokenize_segment("<|audio_pad|>", allow_special=True)
    if audio_prefix.count(marker) != 1 or marker in prefix:
        raise ValueError(f"read-receipt audio marker drifted: {row['id']}")
    think, = tokenizer.tokenize_segment("<think>", allow_special=True)
    stop_thinking, = tokenizer.tokenize_segment("</think>", allow_special=True)
    thinking = options["enable_thinking"]
    boundary = [think] if thinking else [think, stop_thinking]
    if prefix[-len(boundary):] != boundary or audio_prefix[-len(boundary):] != boundary:
        raise ValueError("expected the configured native assistant prefill in both modalities")
    if not thinking and {think, stop_thinking}.intersection(suffix):
        raise ValueError(f"direct target emits a reasoning delimiter: {row['id']}")
    generation = [think, *suffix] if thinking else suffix
    parsed = codec.parse_assistant_response_ids(generation, tokenizer)
    got = [{field: item[field] for field in ("name", "arguments")} for item in parsed["tool_calls"]]
    if (parsed["content"] or "").strip() != target["content"].strip() or intended != got:
        raise ValueError(f"read-receipt target does not round-trip through the native parser: {row['id']}")
    return {"id": row["id"], "split": row["split"], "target": kind, "typed_prefix_tokens": len(prefix),
            "audio_prefix_tokens_before_projection": len(audio_prefix), "supervised_tokens": len(labels),
            "workflow_prompt_applied": real_prompt != spoken, "visible_schemas_changed": tools != initial}


def run(args):
    profile = json.loads(args.profile.read_text())
    fixture = json.loads(args.fixtures.read_text())
    if sha(args.raw_catalog) != fixture["catalog_sha256"]:
        raise ValueError("the fixtures were authored for a different tool catalog")
    catalog = serving_catalog(json.loads(args.raw_catalog.read_text()))
    initial = active_tools(catalog, [{"role": "user", "content": ""}], 0)
    observed = json.loads(args.ready.read_text())["phosphor_harness"]
    profile_prompt = phosphor_live_prompt(profile["system_prompt"])
    if (len(catalog) != observed["tool_count"]
            or sorted(item["function"]["name"] for item in catalog) != observed["tool_names"]
            or hashlib.sha256(profile_prompt.encode()).hexdigest() != observed["prompt_sha256"]
            or initial != json.loads(args.rehearsal.read_text())["expression_tool_definitions"]):
        raise ValueError("offline context does not reproduce the observed deployed root")

    settings = profile["qwen4"]
    tokenizer, codec = verified_qwen4_codec(Path(profile["model"]), tokenizer_sha256=settings["tokenizer_sha256"],
                                           encoder_sha256=settings["encoder_sha256"])
    encoder = codec.Qwen4ChatEncoder(tokenizer)
    effort = settings["reasoning_effort"]
    options = {"enable_thinking": effort != "off", "reasoning_effort": effort}
    system = {"role": "system", "content": _speech_prompt(profile_prompt, profile.get("speech_expression"))}
    rows = [verify_target(row, kind, system, catalog, initial, encoder, tokenizer, codec, options)
            for row in fixture["rows"] for kind in ("first", "action", "close", "conversation") if kind in row]
    summary = {"conditioned_targets": len(rows), "by_target": dict(Counter(row["target"] for row in rows)),
               "workflow_prompt_cases": sum(row["workflow_prompt_applied"] for row in rows),
               "rounds_with_expanded_schema": sum(row["visible_schemas_changed"] for row in rows)}
    report = {"schema": "robit.prism-read-receipt-native-context.v1", "profile_sha256": sha(args.profile),
              "fixture_sha256": sha(args.fixtures), "raw_catalog_sha256": sha(args.raw_catalog),
              "observed_harness_sha256": sha(args.ready), "native_codec_pins": {
                  key: settings[key] for key in ("tokenizer_sha256", "encoder_sha256")},
              "reasoning_effort": effort, "initial_tools": initial, "serving_catalog": catalog,
              "summary": summary, "targets": rows}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("profile", "fixtures", "raw-catalog", "ready", "rehearsal", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    run(parser.parse_args())
