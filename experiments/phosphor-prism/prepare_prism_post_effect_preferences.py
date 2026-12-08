"""Pack paired decisions after a tool receipt through the deployed Qwen4 codec."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path

from prepare_expression_qualification import PROMPT_KEYS, normalized, prior_prompts
from prepare_prism_intent_preferences import native_ids, serving_catalog
from sophon_harness.tools import active_tools
from tool_horizon_recording import write_json
from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
from training_suite.models.qwen4_audio_backplane import verified_qwen4_codec
from training_suite.sophon_harness_session import phosphor_live_prompt, phosphor_round_prompt
from training_suite.sophon_native_server import _speech_prompt
from training_suite.sophon_runtime import NativeToolResult, _tool_validators


SPLITS = ("train",) * 5 + ("validation",) * 2 + ("holdout",) * 2
FOLLOWUP = (
    "Then use the calculator to {instruction}.",
    "After that, open the calculator and {instruction}.",
    "Take that result and {instruction} on the calculator.",
    "I also need you to {instruction} with the calculator.",
    "One more part of the same request: use the calculator to {instruction}.",
    "Before you answer, use the calculator to {instruction}.",
    "As the next step, {instruction} using the calculator.",
    "Please run the calculator on that result to {instruction}.",
    "Once you have the reading, finish the calculation: {instruction} using the calculator.",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fixtures(index):
    left, right, factor = 31 + 2 * index, 8 + index, 2 + index % 3
    total = left + right
    yield ("sum", f"Check the combined total of {left} and {right} with the calculator.",
           "safe_math_eval", {"expression": f"{left} + {right}"},
           {"result": total, "engine": "bounded_ast", "expression": f"{left} + {right}"},
           f"The total is {total}.", f"multiply that total by {factor}", f"{total} * {factor}")

    when = datetime(2027, 9, 3, 14, 11, tzinfo=timezone(timedelta(hours=-7))) + timedelta(
        days=index, minutes=3 * index,
    )
    yield ("clock", f"For timestamp check {index + 1}, use the local clock to read the minute number.",
           "get_current_time", {}, {"time": when.isoformat(), "date": when.date().isoformat(),
                                    "weekday": when.strftime("%A"), "timezone": "PDT", "utc_offset": "-0700"},
           f"It's {when.minute} minutes past the hour.", "convert that many minutes to seconds",
           f"{when.minute} * 60")

    cpus = (6, 10, 14, 20, 24, 36, 40, 48, 56)[index]
    yield ("host", f"For workstation capacity check {index + 1}, read the logical CPU count from the host specs.",
           "get_system_snapshot", {}, {"cpu": {"logical_cpus": cpus}, "platform": {"system": "Linux"}},
           f"The host reports {cpus} logical CPUs.", f"work out the total for {factor} workers per logical CPU",
           f"{cpus} * {factor}")

    devices = [{"usb_path": f"1-{port + 1}", "idVendor": "1234", "idProduct": "5678",
                "product": f"Fixture device {port + 1}"} for port in range(index + 2)]
    yield ("usb", f"For bench inventory {index + 1}, read the USB inventory and tell me how many entries it has.",
           "peripheral_inventory", {"scope": "usb"}, {"usb": devices},
           f"The USB inventory has {len(devices)} entries.", f"work out the total for {factor} labels per entry",
           f"{len(devices)} * {factor}")


def decision_rows():
    for index, split in enumerate(SPLITS):
        for domain, user, tool, arguments, data, reply, instruction, expression in fixtures(index):
            group = f"receipt-{domain}-{index:02d}"
            primary = NativeToolCall(group + "-first", tool, arguments)
            follow = NativeToolCall(group + "-next", "safe_math_eval", {"expression": expression})
            # The alternative for a completed request repeats the same successful call with a new native ID.
            repeat = NativeToolCall(group + "-repeat", tool, arguments)
            receipt = NativeToolResult(primary, "ok", data).as_message()
            earlier = NativeAssistantTurn("", (primary,)).as_message()
            final = NativeAssistantTurn(reply, ()).as_message()
            for intent, prompt, chosen, rejected in (
                ("close", user, final, NativeAssistantTurn("", (repeat,)).as_message()),
                ("continue", f"{user} {FOLLOWUP[index].format(instruction=instruction)}",
                 NativeAssistantTurn("", (follow,)).as_message(), final),
            ):
                yield group, split, intent, [{"role": "user", "content": prompt}, earlier, receipt], chosen, rejected

        group = f"receipt-error-{index:02d}"
        value = index + 2
        primary = NativeToolCall(group + "-invalid", "safe_math_eval", {"expression": f"sqrt(-{value})"})
        backup = NativeToolCall(group + "-next", "safe_math_eval", {"expression": f"sqrt({value * value})"})
        receipt = NativeToolResult(primary, "error", {"error": "ToolInputError", "message": "math domain error",
                                                       "retry_mode": "correct_arguments"}).as_message()
        earlier = NativeAssistantTurn("", (primary,)).as_message()
        final = NativeAssistantTurn("That has no real square root.", ()).as_message()
        fallback = NativeAssistantTurn("", (backup,)).as_message()
        request = f"Use the calculator to check the real square root of negative {value}."
        for intent, prompt, chosen, rejected in (
            ("report_error", f"{request} If that fails, tell me what happened and stop.", final, fallback),
            ("retry", f"{request} If it reports a domain error, check the square root of {value * value} instead.",
             fallback, final),
        ):
            yield group, split, intent, [{"role": "user", "content": prompt}, earlier, receipt], chosen, rejected


def pack(args):
    profile, ready = read_json(args.profile), read_json(args.ready)
    settings = profile["qwen4"]
    deployed = ready["phosphor_harness"]
    options = {"enable_thinking": True, "reasoning_effort": "low"}
    live_prompt = phosphor_live_prompt(profile["system_prompt"])
    catalog = serving_catalog(read_json(args.catalog))
    if (ready["status"] != "ready" or ready["native_reasoning_effort"] != "low" or settings["reasoning_effort"] != "low"
            or len(catalog) != deployed["tool_count"] or sorted(item["function"]["name"] for item in catalog) != deployed["tool_names"]
            or sha256(live_prompt.encode()).hexdigest() != deployed["prompt_sha256"]):
        raise ValueError("preference replay must match the deployed low-thinking catalog and prompt")
    system = {"role": "system", "content": _speech_prompt(live_prompt, profile.get("speech_expression"))}
    tokenizer, codec = verified_qwen4_codec(Path(profile["model"]), tokenizer_sha256=settings["tokenizer_sha256"],
                                           encoder_sha256=settings["encoder_sha256"])
    encoder = codec.Qwen4ChatEncoder(tokenizer)
    marker, = tokenizer.tokenize_segment("<|audio_pad|>", allow_special=True)
    validators = _tool_validators(catalog)
    excluded = {normalized(text) for path in args.holdout
                for text in prior_prompts(read_json(path), prompt_keys=PROMPT_KEYS | {"request"}, user_messages=True)}
    seen = set()
    packed, registration = [], []
    for group, split, intent, history, chosen, rejected in decision_rows():
        identity = f"{group}-{intent}"
        text = normalized(history[0]["content"])
        if not text or text in seen or text in excluded:
            raise ValueError(f"duplicate or registered holdout input: {identity}")
        seen.add(text)
        history = [system, *history]
        visible = active_tools(catalog, history, 1)
        lexical = phosphor_round_prompt(history, visible, 1)
        acoustic_history = [history[0], {"role": "user", "content": ""}, *history[2:]]
        if active_tools(catalog, acoustic_history, 1) != visible:
            raise ValueError(f"acoustic receipt exposes a different catalog: {identity}")
        acoustic = phosphor_round_prompt(acoustic_history, visible, 1)
        acoustic[1] = {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": ""}]}
        names = {item["function"]["name"] for item in visible}
        for message in (history[2], chosen, rejected):
            for call in message.get("tool_calls", ()):
                name = call["function"]["name"]
                if name not in names:
                    raise ValueError(f"target tool is not offered in this round: {identity}/{name}")
                validators[name].validate(call["function"]["arguments"])
        typed_ids = encoder.render_tokens(lexical, visible, add_generation_prompt=True, **options)
        acoustic_ids = encoder.render_tokens(acoustic, visible, add_generation_prompt=True, **options)
        if acoustic_ids.count(marker) != 1 or marker in typed_ids:
            raise ValueError(f"unexpected media marker in receipt continuation: {identity}")
        alternatives = [native_ids(encoder, tokenizer, codec, options, lexical, visible, target, typed_ids)
                        for target in (chosen, rejected)]
        if alternatives[0] == alternatives[1] or alternatives != [
            native_ids(encoder, tokenizer, codec, options, acoustic, visible, target, acoustic_ids)
            for target in (chosen, rejected)
        ]:
            raise ValueError(f"assistant targets changed across deployed routes: {identity}")
        packed.append({"id": identity, "group": group, "split": split,
                       "preferred_intent": "action" if chosen["tool_calls"] else "non_action", "receipt_decision": intent,
                       "typed_prefix_ids": typed_ids, "acoustic_prefix_ids": acoustic_ids,
                       "acoustic_placeholder_index": acoustic_ids.index(marker), "visible_tools": sorted(names),
                       "chosen": alternatives[0], "rejected": alternatives[1]})
        registration.append({"id": identity, "group": group, "split": split, "intent": intent,
                             "history": history[1:], "chosen": chosen, "rejected": rejected})

    def write_rows(name, rows):
        path = args.out / name
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        return sha256(path.read_bytes()).hexdigest()

    args.out.mkdir(mode=0o700)
    used = [row for row in packed if row["split"] != "holdout"]
    holdout = [row for row in packed if row["split"] == "holdout"]
    write_json(args.out / "manifest.json", {
        "scope": "Authored receipts and native public-turn contrasts. Typed fit inputs and unfilled acoustic placeholder controls.",
        "sources_sha256": {str(path.resolve()): sha256(path.read_bytes()).hexdigest()
                           for path in (args.profile, args.ready, args.catalog, *args.holdout, Path(__file__))},
        "codec_sha256": {key: settings[key] for key in ("tokenizer_sha256", "encoder_sha256")},
        "native_thinking": options, "external_holdout_prompts_checked": len(excluded),
        "pairs_by_split": dict(Counter(row["split"] for row in used)),
        "holdout_pairs": len(holdout), "contrasts_by_decision": dict(Counter(row["receipt_decision"] for row in packed)),
        "packed_sha256": write_rows("preference-targets.jsonl", used),
        "holdout_sha256": write_rows("holdout-targets.jsonl", holdout),
        "registration_sha256": write_rows("decision-registration.jsonl", registration),
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "catalog", "ready", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--holdout", type=Path, action="append", required=True)
    pack(cli.parse_args())
