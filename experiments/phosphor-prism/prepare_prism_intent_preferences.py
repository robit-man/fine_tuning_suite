"""Pack native Qwen4 intent preferences with frozen serving schemas and low thinking."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from sophon_harness.tools import active_tools

from preflight_prism_read_receipt_codec import serving_catalog
from prepare_expression_qualification import normalized, prior_prompts
from prepare_ornith_speech_acts import contrast_rows
from tool_horizon_recording import file_sha, write_json
from training_suite.models.qwen4_audio_backplane import verified_qwen4_codec
from training_suite.sophon_harness_session import phosphor_live_prompt, phosphor_round_prompt
from training_suite.sophon_native_server import _speech_prompt


def native_ids(encoder, tokenizer, codec, options, history, tools, target, prefix):
    think, = tokenizer.tokenize_segment("<think>", allow_special=True)
    close, = tokenizer.tokenize_segment("</think>", allow_special=True)
    end, = tokenizer.tokenize_segment("<|im_end|>", allow_special=True)
    full, labels = encoder.render_tokens_and_labels([*history, target], tools, **options)
    if (prefix[-1] != think or full[:len(prefix)] != prefix or len(full) != len(labels) or len(full) <= len(prefix)
            or any(label != -100 and label != token for label, token in zip(labels, full, strict=True))):
        raise ValueError("the preference target changes the native Qwen4 draft prefix")
    suffix = full[len(prefix):]
    if suffix[0] != close or end not in suffix or think in suffix:
        raise ValueError("expected an empty native reasoning block followed by a public target and end token")
    public_labels = [-100, *labels[len(prefix) + 1:]]
    if end not in public_labels or all(label in (-100, end) for label in public_labels):
        raise ValueError("the preference target lacks supervised public content and a turn terminator")
    intended = [call["function"] for call in target.get("tool_calls", [])]
    parsed = codec.parse_assistant_response_ids([think, *suffix], tokenizer)
    actual = [{"name": call["name"], "arguments": call["arguments"]} for call in parsed["tool_calls"]]
    if (actual != intended or (parsed["content"] or "").strip() != target["content"].strip()
            or (parsed["reasoning_content"] or "").strip()):
        raise ValueError("public target does not round-trip through Qwen4's deployment codec")
    return {"suffix_ids": suffix, "public_labels": public_labels}


def packed_preferences(encoder, tokenizer, codec, options, rows, catalog, held_out):
    grouped = {}
    for row in rows:
        alternatives = grouped.setdefault(row["group"], {})
        if row["kind"] in alternatives:
            raise ValueError(f"repeated intent in {row['group']}")
        alternatives[row["kind"]] = row
    seen = set()
    marker, = tokenizer.tokenize_segment("<|audio_pad|>", allow_special=True)
    for group, arms in grouped.items():
        action, conversation = arms["action"], arms["non_action"]
        if (action["messages"][:-2], action["split"]) != (conversation["messages"][:-2], conversation["split"]):
            raise ValueError(f"the contrast must share its history and split: {group}")
        for preferred, alternative in ((action, conversation), (conversation, action)):
            history = preferred["messages"][:-1]
            caller = normalized(history[-1]["content"])
            if not caller or caller in seen or caller in held_out:
                raise ValueError(f"empty, duplicate or held-out caller prompt: {preferred['id']}")
            seen.add(caller)
            index = len(history) - 1
            visible = active_tools(catalog, history, index)
            visible_names = {item["function"]["name"] for item in visible}
            target = (preferred["messages"][-1], alternative["messages"][-1])
            if any(call["function"]["name"] not in visible_names for item in target for call in item.get("tool_calls", ())):
                raise ValueError(f"a contrast tool is absent from the native decision catalog: {group}")

            spoken = [*history[:-1], {"role": "user", "content": ""}]
            if active_tools(catalog, spoken, index) != visible:
                raise ValueError(f"typed and acoustic prompts expose different tools: {preferred['id']}")
            typed_history = phosphor_round_prompt(history, visible, index)
            spoken_history = phosphor_round_prompt(spoken, visible, index)
            spoken_history[-1] = {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": ""}]}
            typed = encoder.render_tokens(typed_history, visible, add_generation_prompt=True, **options)
            acoustic = encoder.render_tokens(spoken_history, visible, add_generation_prompt=True, **options)
            if acoustic.count(marker) != 1 or marker in typed:
                raise ValueError(f"unexpected current-turn Qwen4 media marker: {preferred['id']}")
            outputs = [native_ids(encoder, tokenizer, codec, options, typed_history, visible, item, typed) for item in target]
            if outputs[0] == outputs[1] or outputs != [
                native_ids(encoder, tokenizer, codec, options, spoken_history, visible, item, acoustic) for item in target
            ]:
                raise ValueError(f"the public contrast changed between typed and acoustic contexts: {preferred['id']}")
            yield {"id": preferred["id"], "group": group, "split": preferred["split"],
                   "preferred_intent": preferred["kind"], "synthetic_prior_history": preferred["has_synthetic_history"],
                   "visible_tools": sorted(visible_names), "typed_prefix_ids": typed, "acoustic_prefix_ids": acoustic,
                   "acoustic_placeholder_index": acoustic.index(marker), "caller_request": history[-1]["content"],
                   "acoustic_history": spoken_history[:-1] + [{"role": "user", "content": ""}],
                   "tools": visible, "chosen": {**outputs[0], "message": target[0]},
                   "rejected": {**outputs[1], "message": target[1]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "catalog", "ready", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--contrasts", type=Path, action="append", required=True)
    parser.add_argument("--holdout", type=Path, action="append", required=True)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text())
    ready = json.loads(args.ready.read_text())
    settings = profile["qwen4"]
    effort = settings["reasoning_effort"]
    if effort != "low" or ready["native_reasoning_effort"] != effort or ready["status"] != "ready":
        raise ValueError("the preference pack requires the deployed native low-thinking profile")
    options = {"enable_thinking": True, "reasoning_effort": effort}
    prompt = phosphor_live_prompt(profile["system_prompt"])
    catalog = serving_catalog(json.loads(args.catalog.read_text()))
    deployed = ready["phosphor_harness"]
    if (len(catalog) != deployed["tool_count"] or sorted(entry["function"]["name"] for entry in catalog) != deployed["tool_names"]
            or sha256(prompt.encode()).hexdigest() != deployed["prompt_sha256"]):
        raise ValueError("offline system prompt or schema catalog differs from deployed Prism readiness")
    first_schema = active_tools(catalog, [{"role": "user", "content": ""}], 0)
    plan_catalog = [{**item, "shown_initially": True} for item in first_schema]
    groups = [row for path in args.contrasts for row in json.loads(path.read_text())]
    held_out = {normalized(text) for path in args.holdout for text in prior_prompts(json.loads(path.read_text()))}
    tokenizer, codec = verified_qwen4_codec(Path(profile["model"]), tokenizer_sha256=settings["tokenizer_sha256"],
                                           encoder_sha256=settings["encoder_sha256"])
    encoder = codec.Qwen4ChatEncoder(tokenizer)
    system = _speech_prompt(prompt, profile.get("speech_expression"))
    pairs = list(packed_preferences(encoder, tokenizer, codec, options, contrast_rows(groups, plan_catalog, system),
                                    catalog, held_out))
    args.out.mkdir(mode=0o700)
    packed = args.out / "preference-targets.jsonl"
    with packed.open("x", encoding="utf-8") as stream:
        for pair in pairs:
            stream.write(json.dumps(pair, separators=(",", ":")) + "\n")
    callers = args.out / "caller-prompts.json"
    write_json(callers, [{"id": pair["id"], "turns": [pair["caller_request"]]} for pair in pairs])
    screen = args.out / "caller-screen-cases.json"
    write_json(screen, [{"id": pair["id"], "turns": [{"prompt": pair["caller_request"]}]} for pair in pairs])
    sources = (args.profile, args.catalog, args.ready, *args.contrasts, *args.holdout)
    write_json(args.out / "manifest.json", {
        "scope": "Authored development preferences with typed and acoustic-placeholder Qwen4 prefixes and public labels",
        "sources_sha256": {str(path.resolve()): file_sha(path) for path in sources},
        "codec_sha256": {key: settings[key] for key in ("tokenizer_sha256", "encoder_sha256")},
        "native_thinking": options, "held_out_prompts_checked": len(held_out), "visible_schema_count": len(first_schema),
        "pairs_by_split": Counter(pair["split"] for pair in pairs),
        "groups_by_split": {split: len({pair["group"] for pair in pairs if pair["split"] == split})
                            for split in ("train", "validation")},
        "choice_counts": Counter(pair["preferred_intent"] for pair in pairs),
        "synthetic_history_pairs": sum(pair["synthetic_prior_history"] for pair in pairs), "packed_sha256": file_sha(packed),
        "caller_prompts_sha256": file_sha(callers), "caller_screen_cases_sha256": file_sha(screen),
    })


if __name__ == "__main__":
    main()
