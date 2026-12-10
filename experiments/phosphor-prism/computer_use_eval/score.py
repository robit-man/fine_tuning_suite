"""Score one captured turn by its effects: site requests, workspace files and the spoken final answer."""

from __future__ import annotations

import re
from pathlib import Path


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w@.\-]+", " ", text.casefold())).strip()


def final_text(events: list[dict]) -> str:
    texts = [event.get("text") or "" for event in events if event["type"] == "response.text.final"]
    return " ".join(texts)


def tool_calls(events: list[dict]) -> list[dict]:
    return [event for event in events if event["type"] == "response.tool.call"]


def from_browser(entry: dict) -> bool:
    """Only Firefox on the private display counts; curl, web_fetch or a script posting directly does not."""
    return "Firefox/" in entry.get("agent", "Firefox/")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9@]+(?:\.[a-z0-9@]+)*", text.casefold())


def says(text: str, phrase: str) -> bool:
    """Whole-word match, so "7" never matches inside "17"."""
    tokens, wanted = words(text), words(phrase)
    return any(tokens[i:i + len(wanted)] == wanted for i in range(len(tokens) - len(wanted) + 1))


def _request(requests: list[dict], method: str, path: str, wanted: dict) -> bool:
    for entry in requests:
        if entry["method"] != method or entry["path"] != path or not from_browser(entry):
            continue
        fields = entry["form"] if method == "POST" else entry["query"]
        if all(normalized(str(value)) in normalized(fields.get(key, "")) for key, value in wanted.items()):
            return True
    return False


def find(workspace: Path, name: str) -> Path | None:
    """The workspace file whose path matches name, ignoring letter case."""
    exact = workspace / name
    if exact.exists():
        return exact
    wanted = name.casefold()
    return next((path for path in workspace.rglob("*") if path.relative_to(workspace).as_posix().casefold() == wanted),
                None)


def check(condition: tuple, *, events: list[dict], requests: list[dict], workspace: Path) -> bool:
    kind, *args = condition
    said = normalized(final_text(events))
    if kind == "said":
        return all(says(said, word) for word in args[0])
    if kind == "said_any":
        return any(says(said, word) for word in args[0])
    if kind == "not_said":
        return not any(says(said, word) for word in args[0])
    if kind == "used_screen":
        return any(call.get("name") == "computer" for call in tool_calls(events))
    if kind == "post":
        return _request(requests, "POST", args[0], args[1])
    if kind == "get":
        return _request(requests, "GET", args[0], args[1])
    if kind == "file_has":
        path = find(workspace, args[0])
        return path is not None and path.is_file() and all(word in normalized(path.read_text(errors="replace")) for word in args[1])
    if kind == "file_absent":
        return find(workspace, args[0]) is None
    if kind == "no_tool":
        return not tool_calls(events)
    raise ValueError(f"unknown check {kind}")


def score(case: dict, *, events: list[dict], requests: list[dict], workspace: Path, status: str) -> dict:
    checks = {" ".join(map(str, condition[:2])): check(tuple(condition), events=events, requests=requests,
                                                         workspace=workspace)
              for condition in case["checks"]}
    calls = tool_calls(events)
    spoke = bool(final_text(events).strip())
    names = [call.get("name") for call in calls]
    return {
        "passed": all(checks.values()) and status == "ok" and (spoke or case["kind"] == "file"),
        "checks": checks,
        "status": status,
        "spoke": spoke,
        "tool_calls": names,
        "used_screen": "computer" in names,
        "final_text": final_text(events),
    }
