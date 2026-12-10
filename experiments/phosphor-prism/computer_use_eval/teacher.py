"""The scripted teacher's next assistant round, in the model's native text format.

next_raw(case, messages) follows teacher_solutions.solution(case) from the rounds already in the messages and
returns the next raw assistant text, or None when the case has no solution or a screen read failed (the model
then decodes as usual and the episode is simply not a demonstration).
"""

from __future__ import annotations

import json
import os

from teacher_solutions import solution


def _call(name: str, args: dict, think: str = "") -> str:
    params = "".join(
        f"<parameter={key}>\n{value if isinstance(value, str) else json.dumps(value)}\n</parameter>\n"
        for key, value in args.items()
    )
    return f"<think>{think}</think><tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


def _rounds_since_user(messages: list[dict]) -> tuple[int, list[dict]]:
    last_user = max(i for i, message in enumerate(messages) if message["role"] == "user")
    tail = messages[last_user + 1:]
    return sum(1 for message in tail if message["role"] == "assistant"), [m for m in tail if m["role"] == "tool"]


def _data(tool_message: dict) -> dict:
    try:
        envelope = json.loads(tool_message["content"])
    except (TypeError, ValueError):
        return {}
    return envelope.get("data") or {} if isinstance(envelope, dict) else {}


def _workspace_root(results: list[dict]) -> str | None:
    for message in reversed(results):
        if message.get("name") == "workspace_file":
            data = _data(message)
            for key in ("path", "root", "resolved_path", "workspace"):
                value = data.get(key)
                if isinstance(value, str) and value.startswith("/"):
                    return value
    return None


def next_raw(case: dict, messages: list[dict]) -> str | None:
    steps = solution(case)
    if not steps:
        return None
    done, results = _rounds_since_user(messages)
    position = 0
    for step in steps:
        width = 2 if "click_text" in step else 1
        if done < position + width:
            offset = done - position
            break
        position += width
    else:
        return None
    if "say" in step:
        return f"<think></think>{step['say']}"
    if "call" in step:
        return _call(step["call"], step["args"], step.get("think", ""))
    if "shell" in step:
        root = _workspace_root(results)
        if root is None:
            return None
        return _call("shell", {**step["shell"], "cwd": root}, step.get("think", ""))
    if offset == 0:
        return _call("computer", {"action": "find_text", "text": step["click_text"]}, step.get("think", ""))
    matches = _data(results[-1]).get("matches") if results else None
    if not matches:
        return None
    first = matches[-1] if step.get("pick") == "last" else matches[0]  # last: e.g. a button below a same-named title
    x = first["x"]
    if step.get("offset_x"):  # a point beside the found text, e.g. the box left of its button
        x = (first.get("box") or [first["x"]])[0] + step["offset_x"]
    args = {"action": "left_click", "x": max(1, x), "y": first["y"]}
    if step["then"]:
        args["steps"] = step["then"]
    return _call("computer", args)


def active_case() -> dict | None:
    """The case the collector is demonstrating now, if any (the file exists only during a teacher episode)."""
    path = os.environ.get("PHOSPHOR_TEACHER_CASE")
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None
