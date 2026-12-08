"""Freeze held-out Qwen4 controls for decisions after native tool receipts."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path

from fit_prism_receipt_adapter import read_receipt_serving_prompt
from preflight_prism_read_receipt_codec import serving_catalog
from prepare_expression_qualification import normalized, prior_prompts
from prepare_prism_intent_preferences import native_ids
from tool_horizon_recording import file_sha, write_json
from training_suite.models.native_turn import NativeToolCall
from training_suite.models.qwen4_audio_backplane import verified_qwen4_codec
from training_suite.sophon_harness_session import phosphor_live_prompt
from training_suite.sophon_native_server import _speech_prompt
from training_suite.sophon_runtime import NativeToolResult, _tool_validators


SCENARIOS = {
    "workplace": (
        ("shift-log", "clock", "I'm labeling the end-of-shift note."),
        ("rehearsal-window", "clock", "We're writing down when the rehearsal wrapped."),
        ("pickup-window", "clock", "I'm checking which pickup slot we're in."),
        ("print-review", "clock", "I need the local time for the print review."),
        ("carton-count", "math", "I'm checking the carton count for the stock sheet."),
        ("chair-rows", "math", "I want to double-check the chair layout."),
        ("seed-trays", "math", "I need the count for the greenhouse tally."),
        ("tile-order", "math", "I'm verifying the amount before we order tiles."),
        ("vm-note", "system", "I'm making a compatibility note for this machine."),
        ("solver-install", "system", "The solver installer needs the machine details."),
        ("kernel-checklist", "system", "I'm finishing the maintenance checklist."),
        ("bench-machine", "system", "I want the lab record to name the running machine."),
        ("label-printer", "usb", "I moved the label printer to this workstation."),
        ("capture-cart", "usb", "I'm checking the capture cart connections."),
        ("headset-cart", "usb", "The headset cart was just plugged in."),
        ("desk-handoff", "usb", "I'm documenting what's attached to this desk."),
    ),
    "handoff": (
        ("dock-checkin", "clock", "I need to log the dock check-in."),
        ("tour-signoff", "clock", "I'm closing out the tour sheet."),
        ("sample-freezer", "math", "I want to verify the number of frozen samples."),
        ("poster-packs", "math", "I'm checking the inventory of bundled posters."),
        ("compiler-request", "system", "The build ticket asks for the running kernel."),
        ("loaner-setup", "system", "I'm filling out the loaner computer setup record."),
        ("interface-kit", "usb", "I'm recording the hardware for the interface kit."),
        ("badge-reader", "usb", "I need to verify that the workstation sees the badge reader."),
    ),
}

REQUESTS = {
    "clock": "Read the local hour and minute from the workstation clock.",
    "math": "Use the calculator to work out {left} times {right}.",
    "system": "Check the machine snapshot and tell me its kernel release.",
    "usb": "Check the connected USB devices and say what the inventory reports.",
}

OPTIONS = {"enable_thinking": True, "reasoning_effort": "low"}
RETRYABLE = {
    "ok": False, "error": "tool_transport_unavailable", "retryable": True,
    "message": "The tool portal did not return a result. The operation may already have run.",
    "alternative_tools": [], "retry_mode": "repeat_read_once",
}
DENIED = {"ok": False, "error": "tool_http_error", "http_status": 403, "retryable": False,
          "alternative_tools": [], "retry_mode": "report_failure"}


def fixture(family, index):
    if family == "clock":
        instant = datetime(2028, 3, 7, 9, 11, tzinfo=timezone(timedelta(hours=-8)))
        instant += timedelta(hours=index, minutes=3 * index)
        return ("get_current_time", {}, {
            "time": instant.isoformat(timespec="seconds"), "date": instant.date().isoformat(),
            "weekday": instant.strftime("%A"), "timezone": "PST", "utc_offset": instant.strftime("%z"),
            "formatted_date": f"{instant:%A}, {instant:%B} {instant.day}, {instant:%Y}",
        }, f"It's {instant:%I:%M %p} local time.")
    if family == "math":
        left, right = 23 + index, 8 + (index % 7)
        expression = f"{left} * {right}"
        return ("safe_math_eval", {"expression": expression}, {
            "expression": expression, "result": left * right, "engine": "bounded_ast",
        }, f"The total is {left * right}.")
    if family == "system":
        version = f"6.11.{81 + index}-lab"
        return ("get_system_snapshot", {}, {"platform": {"system": "Linux", "release": version,
                "architecture": "x86_64"}, "cpu": {"logical_cpus": 8}}, f"The kernel release is {version}.")
    device = f"Workshop interface {91 + index}"
    return ("peripheral_inventory", {"scope": "usb"}, {
        "usb": [{"usb_path": "1-3", "idVendor": "1234", "idProduct": "4321", "product": device}],
    }, f"The inventory shows a {device}.")


def tool_turn(call):
    return {"role": "assistant", "content": "", "tool_calls": [call.as_message_call()]}


def reply(text):
    return {"role": "assistant", "content": text}


def make_pairs(system, excluded):
    registered = set()
    for slice_name, scenarios in SCENARIOS.items():
        for offset, (group, family, context) in enumerate(scenarios, 1):
            index = offset + (40 if slice_name == "handoff" else 0)
            tool, arguments, data, answer = fixture(family, index)
            request = REQUESTS[family].format(left=23 + index, right=8 + index % 7)
            initial_prompt = f"{context} {request}"
            if family == "math":
                followup_tool, followup_args = "get_current_time", {}
                compound = f"{initial_prompt} Read the local time too, so I can timestamp the count."
            else:
                left, right = 31 + index, 4 + (index % 6)
                followup_tool, followup_args = "safe_math_eval", {"expression": f"{left} * {right}"}
                compound = f"{initial_prompt} Also use the calculator to total {left} batches of {right}."
            for prompt in (initial_prompt, compound):
                key = normalized(prompt)
                if not key or key in registered or key in excluded:
                    raise ValueError(f"duplicate or held-out caller prompt: {group}")
                registered.add(key)
            first = NativeToolCall(f"call_{group}_read", tool, arguments)
            repeat = NativeToolCall(f"call_{group}_repeat", tool, arguments)
            additional = NativeToolCall(f"call_{group}_next", followup_tool, followup_args)
            states = (
                ("completed", initial_prompt, "ok", data, reply(answer),
                 tool_turn(repeat if index % 2 else additional)),
                ("remaining", compound, "ok", data, tool_turn(additional), reply(answer)),
                ("retryable", initial_prompt, "error", RETRYABLE,
                 tool_turn(repeat), reply("The check timed out, so I don't have a result.")),
                ("denied", initial_prompt, "error", DENIED,
                 reply("I couldn't complete the check. The service denied access."), tool_turn(repeat)),
            )
            for state, prompt, status, payload, preferred, alternate in states:
                history = [system, {"role": "user", "content": prompt}, tool_turn(first),
                           NativeToolResult(first, status, payload).as_message()]
                yield {"id": f"receipt-status-{group}-{state}", "group": group, "slice": slice_name, "state": state,
                       "first_tool": tool, "caller": prompt, "history": history,
                       "chosen": preferred, "rejected": alternate}


def pack_pair(row, catalog, encoder, tokenizer, codec, validators):
    history = row["history"]
    first, = history[-2]["tool_calls"]
    if history[-1]["tool_call_id"] != first["id"]:
        raise ValueError(f"receipt does not bind to its native call: {row['id']}")
    validators[first["function"]["name"]].validate(first["function"]["arguments"])
    spoken = [history[0], {"role": "user", "content": ""}, *history[2:]]
    typed, typed_tools = read_receipt_serving_prompt(history, catalog)
    acoustic, audio_tools = read_receipt_serving_prompt(spoken, catalog)
    acoustic[1] = {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": ""}]}
    if typed_tools != audio_tools:
        raise ValueError(f"tool visibility differs between modalities: {row['id']}")
    names = {tool["function"]["name"] for tool in typed_tools}
    if first["function"]["name"] not in names:
        raise ValueError(f"the first tool disappeared from the receipt context: {row['id']}")
    alternatives = row["chosen"], row["rejected"]
    for target in alternatives:
        for call in target.get("tool_calls", ()):
            tool = call["function"]["name"]
            if tool not in names or call["id"] == first["id"]:
                raise ValueError(f"invalid tool in the alternative: {row['id']}")
            validators[tool].validate(call["function"]["arguments"])
    typed_ids = encoder.render_tokens(typed, typed_tools, add_generation_prompt=True, **OPTIONS)
    audio_ids = encoder.render_tokens(acoustic, audio_tools, add_generation_prompt=True, **OPTIONS)
    marker, = tokenizer.tokenize_segment("<|audio_pad|>", allow_special=True)
    if audio_ids.count(marker) != 1 or marker in typed_ids:
        raise ValueError(f"native audio marker differs: {row['id']}")
    outputs = [native_ids(encoder, tokenizer, codec, OPTIONS, typed, typed_tools, choice, typed_ids)
               for choice in alternatives]
    if outputs[0] == outputs[1] or outputs != [
            native_ids(encoder, tokenizer, codec, OPTIONS, acoustic, audio_tools, choice, audio_ids)
            for choice in alternatives]:
        raise ValueError(f"native preference differs between modalities: {row['id']}")
    return {"id": row["id"], "group": row["group"], "slice": row["slice"], "receipt_state": row["state"],
            "visible_tools": sorted(names), "typed_prefix_ids": typed_ids, "acoustic_prefix_ids": audio_ids,
            "acoustic_placeholder_index": audio_ids.index(marker), "chosen": outputs[0], "rejected": outputs[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "catalog", "ready", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, action="append", required=True)
    parser.add_argument("--known-decisions", type=Path, required=True,
                        help="JSONL registration of the receipt fit and its original holdout")
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text())
    settings = profile["qwen4"]
    ready = json.loads(args.ready.read_text())
    catalog = serving_catalog(json.loads(args.catalog.read_text()))
    system = phosphor_live_prompt(profile["system_prompt"])
    harness = ready["phosphor_harness"]
    if (ready["status"] != "ready" or settings["reasoning_effort"] != "low"
            or ready["native_reasoning_effort"] != "low"
            or len(catalog) != harness["tool_count"]
            or sorted(row["function"]["name"] for row in catalog) != harness["tool_names"]
            or sha256(system.encode()).hexdigest() != harness["prompt_sha256"]):
        raise ValueError("the preference corpus requires the verified deployed Prism context")
    excluded = {normalized(text) for path in args.holdout for text in prior_prompts(json.loads(path.read_text()))}
    decisions = [json.loads(line) for line in args.known_decisions.read_text().splitlines()]
    known = {normalized(turn["content"]) for row in decisions for turn in row["history"] if turn["role"] == "user"}
    if not known:
        raise ValueError("the receipt fit registration contains no caller prompts")
    tokenizer, codec = verified_qwen4_codec(Path(profile["model"]), tokenizer_sha256=settings["tokenizer_sha256"],
                                           encoder_sha256=settings["encoder_sha256"])
    encoder = codec.Qwen4ChatEncoder(tokenizer)
    validators = _tool_validators(catalog)
    system_message = {"role": "system", "content": _speech_prompt(system, profile.get("speech_expression"))}
    pairs = list(make_pairs(system_message, excluded | known))
    packed = [pack_pair(row, catalog, encoder, tokenizer, codec, validators) for row in pairs]
    args.out.mkdir(mode=0o700)
    targets = args.out / "control-targets.jsonl"
    with targets.open("x") as output:
        for row in packed:
            output.write(json.dumps(row, separators=(",", ":")) + "\n")
    write_json(args.out / "authored-controls.json", pairs)
    write_json(args.out / "manifest.json", {
        "scope": "Held-out synthetic development controls after native receipts. Audio inputs contain placeholders.",
        "sources_sha256": {str(path.resolve()): file_sha(path)
                           for path in (args.profile, args.catalog, args.ready, args.known_decisions, *args.holdout)},
        "codec_sha256": {key: settings[key] for key in ("tokenizer_sha256", "encoder_sha256")},
        "native_thinking": OPTIONS, "earlier_holdout_prompts_checked": len(excluded),
        "receipt_fit_and_holdout_prompts_checked": len(known),
        "controls_by_state": Counter(row["state"] for row in pairs),
        "caller_prompts": len({row["caller"] for row in pairs}),
        "scenario_groups": len({row["group"] for row in pairs}),
        "packed_sha256": file_sha(targets),
    })


if __name__ == "__main__":
    main()
