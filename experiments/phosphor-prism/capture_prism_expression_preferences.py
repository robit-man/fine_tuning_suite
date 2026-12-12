"""Capture Prism first turns for review on the exact expression training schedule."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import file_digest, sha256
import json
from pathlib import Path
from threading import Event

from prism_expression_fit_data import load_examples, media_for
from training_suite.models.native_turn import NativeAssistantTurn, _tool_call, validate_visible_turn
from training_suite.sophon_native_server import load_acoustic_stack, read_profile


SCHEMA = "robit.prism-expression-preference-observations.v1"
REVIEW_SCHEMA = "robit.prism-expression-preference-review.v1"
REVIEW_REASONS = ("echoed_request", "public_planning", "unrequested_tool", "wrong_role", "wrong_words_or_cue")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def load_reviewed_preferences(review_path, review_sha256, train, recipe):
    """Return reviewed first-turn alternatives bound to the current training inputs."""
    if digest(review_path) != review_sha256:
        raise ValueError("expression preference review digest changed")
    review = json.loads(review_path.read_text())
    if review["schema"] != REVIEW_SCHEMA or not review["selected"]:
        raise ValueError("expected a nonempty expression preference review")
    capture_pin = review["capture"]
    capture_path = (review_path.parent / capture_pin["path"]).resolve(strict=True)
    if digest(capture_path) != capture_pin["sha256"]:
        raise ValueError("expression preference observations changed")
    capture = json.loads(capture_path.read_text())
    if capture["schema"] != SCHEMA or capture["split"] != "train":
        raise ValueError("expression preference observations must belong to training")
    for identity in ("profile_sha256", "expression_render_sha256", "expression_screen_sha256"):
        if capture["pins"][identity] != recipe[identity]:
            raise ValueError(f"expression preference context changed: {identity}")
    if capture["schema_definitions"] != recipe.get("expression_tool_definitions"):
        raise ValueError("expression preference tool schemas differ from the current fit")

    samples = {(row.name, row.level, row.input_sha256): row for row in train if row.split == "train"}
    alternatives = {}
    for decision in review["selected"]:
        index = decision["observation"]
        reason = decision["reason"]
        if (type(index) is not int or not 0 <= index < len(capture["observations"]) or reason not in REVIEW_REASONS):
            raise ValueError("invalid expression preference review selection")
        observed = capture["observations"][index]
        key = observed["id"], observed["delivery_level"], observed["recording_sha256"]
        sample = samples.get(key)
        with_tools = observed["with_tools"]
        if (sample is None or observed["task"] != sample.task or observed["style"] != sample.style
                or observed["target"] != sample.response or observed["request"] != sample.request
                or type(with_tools) is not bool or
                (with_tools and sample.task != "conversational_reply" and not recipe.get("expression_tool_reading"))):
            raise ValueError("reviewed expression preference differs from a screened training example")
        if observed["status"] != "ok" or observed["terminated"] is not True:
            raise ValueError("only a completed native first turn can supply a preference")
        text = observed["public_text"]
        calls = observed["proposed_calls"]
        if (not isinstance(text, str) or not isinstance(calls, list) or (not text and not calls)
                or (text == sample.response and not calls)
                or (reason == "unrequested_tool" and not calls)):
            raise ValueError("reviewed first turn has no distinct evidence for this preference")
        rejected = validate_visible_turn(NativeAssistantTurn(
            text, tuple(replace(_tool_call(row, "arguments"), id=f"review-{index}-{position}")
                        for position, row in enumerate(calls)),
        )).as_message()
        if (*key, with_tools) in alternatives:
            raise ValueError("a training example can have only one reviewed alternative per tool context")
        alternatives[(*key, with_tools)] = rejected
    return alternatives, capture_pin["sha256"]


def scheduled_acoustic_examples(train, schedule, *, tool_reading=False):
    """Index only screened native acoustic training slots, with their original tool context."""
    examples = {(case.name, case.level, case.input_sha256): case for case in train}
    if any(case.split != "train" for case in train) or len(examples) != len(train):
        raise ValueError("preference collection requires distinct screened training examples")
    entries = {}
    consumed = set()
    for row in schedule["expression_slots"]:
        step = row["step"]
        lane = row["bucket"].partition("/")[0]
        key = (*row["case"], row["recording_sha256"])
        sample = examples.get(key)
        if (type(step) is not int or not 0 < step <= schedule["updates"] or step in consumed
                or sample is None or lane not in ("expression", "expression_tools", "expression_text")):
            raise ValueError("expression step differs from a distinct screened training slot")
        consumed.add(step)
        if lane == "expression_text":
            continue
        if lane == "expression_tools" and sample.task != "conversational_reply":
            raise ValueError("only expression dialogue can use the schema-visible replay lane")
        with_tools = lane == "expression_tools" or (tool_reading and sample.task == "fixed_reading")
        entries.setdefault((key, lane), (sample, with_tools, []))[2].append(step)
    if not entries:
        raise ValueError("the pinned schedule contains no acoustic expression slots")
    return list(entries.values())


def capture(backplane, profile, sample, media, tools):
    messages = sample.messages(profile["system_prompt"])
    packed = backplane.pack(messages, media, tools=tools)
    budget = profile["max_new_tokens"]
    cancelled = Event()
    generation = backplane.generate_token_ids(packed, max_new_tokens=budget, cancelled=cancelled)
    if generation is None:
        raise RuntimeError("preference observation unexpectedly cancelled")
    ids, finished = generation
    evidence = {
        "native_tokens": len(ids),
        "token_ids_sha256": sha256(json.dumps(ids).encode()).hexdigest(),
        "terminated": finished,
    }
    if not finished:
        return {**evidence, "status": "budget_exhausted"}
    try:
        decoded = backplane.parse_assistant_ids(ids, backplane.tokenizer)
    except ValueError:
        return {**evidence, "status": "native_parse_error"}
    # Preserve the semantic public turn independently of any native reasoning.
    try:
        turn = validate_visible_turn(NativeAssistantTurn(
            (decoded["content"] or "").strip(), tuple(_tool_call(row, "arguments") for row in decoded["tool_calls"]),
        ))
        calls = [{"name": call.name, "arguments": call.arguments} for call in turn.calls]
        json.dumps(calls, allow_nan=False)
    except ValueError:
        return {**evidence, "status": "invalid_public_turn"}
    return {**evidence, "status": "ok", "public_text": turn.text, "proposed_calls": calls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "recipe", "renders", "screen", "schedule", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int)
    args = parser.parse_args()
    profile = read_profile(args.profile)
    settings = profile["qwen4"]
    if "adapter" in settings or settings.get("reasoning_effort", "off") != "off":
        raise ValueError("collect against the recipe's frozen no-adapter, native off-mode reference")
    recipe = json.loads(args.recipe.read_text())
    schedule = json.loads(args.schedule.read_text())
    pins = {
        "profile_sha256": digest(args.profile), "expression_render_sha256": digest(args.renders),
        "expression_screen_sha256": digest(args.screen), "recipe_sha256": digest(args.recipe),
        "expression_schedule_sha256": digest(args.schedule),
    }
    for name in ("profile_sha256", "expression_render_sha256", "expression_screen_sha256"):
        if recipe[name] != pins[name]:
            raise ValueError(f"preference source differs from the frozen recipe: {name}")
    if schedule["recipe_sha256"] != pins["recipe_sha256"] or recipe["updates"] != schedule["updates"]:
        raise ValueError("expression schedule belongs to a different recipe")
    selected = scheduled_acoustic_examples(load_examples(args.renders, args.screen)["train"], schedule,
                                           tool_reading=recipe.get("expression_tool_reading", False))
    args.out.mkdir(mode=0o700)
    cases = [
        {"id": case.name, "style": case.style, "task": case.task, "delivery_level": case.level,
         "recording_sha256": case.input_sha256, "with_tools": tools, "optimizer_steps": steps,
         "request": case.request, "target": case.response}
        for case, tools, steps in selected
    ]
    report = {"schema": SCHEMA, "split": "train", "pins": pins, "observations": cases,
              "scope": "pinned training inputs, first native turn, schema-only tools, no synthesis or dispatch"}
    write(args.out / "preflight.json", report)
    if args.cuda_memory_limit_mib is None:
        return

    backplane, embed, placement = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    media = media_for((case for case, _, _ in selected), embed)
    report["runtime"] = placement
    report["schema_definitions"] = recipe["expression_tool_definitions"]
    write(args.out / "ready.json", placement)
    evidence = []
    for index, (sample, with_tools, _) in enumerate(selected):
        definitions = report["schema_definitions"] if with_tools else None
        result = capture(backplane, profile, sample, media[sample.input_sha256], definitions)
        observed = {**cases[index], **result}
        evidence.append(observed)
        write(args.out / f"case-{index:03}.json", observed)
        print(json.dumps({"id": sample.name, "with_tools": with_tools, "status": observed["status"]}), flush=True)
    write(args.out / "observations.json", {**report, "observations": evidence,
                                          "statuses": dict(Counter(row["status"] for row in evidence))})


if __name__ == "__main__":
    main()
