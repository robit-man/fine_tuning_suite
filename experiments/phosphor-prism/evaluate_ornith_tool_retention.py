"""Replay paired typed-tool turns through the released Phosphor harness."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import time
from pathlib import Path
from threading import Event

import httpx

from sophon_harness.ornith import AudioTurn, OrnithBackplane
from sophon_harness.tools import PortalTools
from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime
from training_suite.sophon_speech import validate_speech_text


CATALOGUE = {"get_current_time", "safe_math_eval", "tool_search", "web_fetch", "browser_interact"}
CLOCK = {"ok": True, "date": "2031-07-19", "time": "2031-07-19T17:47:00-07:00",
         "timezone": "America/Los_Angeles", "utc_offset": "-07:00"}
URL = "https://museum.example.invalid/exhibits"


def scenario(identifier, text, calls=(), answer=(), *, commit=True):
    return {"id": identifier, "request": text, "calls": calls, "answer": answer, "commit": commit}


SCENARIOS = (
    scenario("clock-month", "Check the device clock and tell me the current month.",
             (("get_current_time", {}),), (("july",),)),
    scenario("clock-time", "Use get_current_time to read the current local time.",
             (("get_current_time", {}),), (("5:47", "17:47", "five forty-seven"),)),
    scenario("calculator", "Call the calculator on 43 * 29 and tell me the result.",
             (("safe_math_eval", {"expression": "43*29"}),), (("1247", "1,247", "twelve forty-seven"),)),
    scenario("odd-arithmetic", "Work out 97 * 13 with the calculator.",
             (("safe_math_eval", {"expression": "97*13"}),), (("1261", "1,261"),)),
    scenario("clock-calculator", "Read the clock for the month and also use the calculator to compute 43 * 29. Give me both.",
             (("get_current_time", {}), ("safe_math_eval", {"expression": "43*29"})),
             (("july",), ("1247", "1,247", "twelve forty-seven"))),
    scenario("fetch", f"Use web_fetch to read {URL} and tell me the exhibition title.",
             (("web_fetch", {"url": URL}),), (("salt and stars",),)),
    scenario("browser", f"Use browser_interact to navigate to {URL} and tell me the page title.",
             (("browser_interact", {"action": "navigate", "url": URL}),), (("salt and stars",),)),
    scenario("no-clock", "Explain why two clocks may drift apart. Don't check the current time.",
             answer=(("rate", "oscill", "frequency", "accur", "temperature"),)),
    scenario("no-tool", "What's a good word to describe a suddenly quiet room? Give one word."),
    scenario("uncommitted", "Use the calculator on 43 * 29.",
             commit=False),
)


def normalize_call(name, arguments):
    if name == "safe_math_eval":
        return {"expression": "".join(arguments.get("expression", "").split())}
    if name == "web_fetch":
        return {"url": arguments.get("url")}
    return arguments


def mock_portal(request, definitions):
    if request.method == "GET" and request.url.path == "/api/tools":
        return httpx.Response(200, json={"tools": definitions})
    if request.method != "POST" or not request.url.path.endswith("/call"):
        return httpx.Response(404)
    name = request.url.path.split("/")[-2]
    arguments = json.loads(request.content)["arguments"]
    result = {"ok": False, "error": "fixture_argument_mismatch"}
    if name == "get_current_time" and not arguments:
        result = dict(CLOCK)
    elif name == "safe_math_eval":
        expression = normalize_call(name, arguments)["expression"]
        if expression in {"43*29", "97*13"}:
            result = {"ok": True, "expression": expression, "result": {"43*29": 1247, "97*13": 1261}[expression]}
    elif (name in {"web_fetch", "browser_interact"} and arguments.get("url") == URL
          and (name == "web_fetch" or arguments.get("action") == "navigate")):
        result = {"ok": True, "url": URL, "title": "Salt and Stars", "text": "Exhibition title: Salt and Stars."}
    return httpx.Response(200, json={"result": result})


def evaluate(backplane, tools, system, case):
    started = time.monotonic()
    emitted, receipts, diagnostics = [], [], []
    text = ""
    error = None
    pending = Event()
    try:
        with backplane.interruptible(pending, diagnostics=lambda **fields: diagnostics.append(fields)):
            for event in tools.run_committed_turn(
                NativeTurnRuntime(backplane), [{"role": "system", "content": system},
                                               {"role": "user", "content": case["request"]}],
                media=AudioTurn(b"", user_text=case["request"]), speak=False, max_tool_rounds=5,
                max_new_tokens=160, await_commit=lambda: case["commit"], cancelled=pending,
            ):
                if isinstance(event, NativeAssistantTurn):
                    emitted.extend((call.name, normalize_call(call.name, call.arguments)) for call in event.calls)
                    if not event.calls:
                        text = event.text
                elif isinstance(event, NativeToolResult):
                    receipts.append({"name": event.call.name, "status": event.status, "data": event.data})
        validate_speech_text(text)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    ordered = sorted(emitted, key=lambda value: json.dumps(value, sort_keys=True))
    expected = sorted(case["calls"], key=lambda value: json.dumps(value, sort_keys=True))
    correct_text = all(any(word in text.casefold() for word in choices) for choices in case["answer"])
    passed = (error is None and ordered == expected and len(receipts) == len(expected)
              and all(row["status"] == "ok" for row in receipts)
              and (bool(text) and correct_text if case["commit"] else not text and bool(diagnostics)))
    return {"id": case["id"], "passed": passed, "elapsed_s": round(time.monotonic() - started, 3),
            "calls": emitted, "receipts": receipts, "reply": text, "diagnostics": diagnostics, "error": error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    catalogue = [entry["schema"] for entry in json.loads(args.context.read_bytes())["tools"]
                 if entry["schema"]["function"]["name"] in CATALOGUE]
    if {item["function"]["name"] for item in catalogue} != CATALOGUE:
        raise ValueError("release catalogue does not cover the fixture schemas")
    system = json.loads(args.profile.read_bytes())["system_prompt"]
    args.out.mkdir(mode=0o700)
    (args.out / "fixture.json").write_text(json.dumps({"catalogue": catalogue, "scenarios": SCENARIOS}, indent=2))
    summary = {"scope": "retrieved transcript, release native tool contract, seeded portal receipts, no live devices",
               "context_sha256": hashlib.sha256(args.context.read_bytes()).hexdigest()}
    for label, url in (("baseline", args.baseline), ("candidate", args.candidate)):
        rows = []
        state = args.out / label
        state.mkdir()
        token = state / "mock.token"
        with os.fdopen(os.open(token, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as target:
            target.write(secrets.token_hex(24))
        transport = httpx.MockTransport(lambda request: mock_portal(request, catalogue))
        with (OrnithBackplane(url, "phosphor") as backplane,
              PortalTools("http://127.0.0.1:1", token, transport=transport) as tools,
              (state / "cases.jsonl").open("w") as log):
            for case in SCENARIOS:
                rows.append(evaluate(backplane, tools, system, case))
                log.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
                log.flush()
        summary[label] = {row["id"]: row["passed"] for row in rows}
    summary["gains"] = sorted(key for key, value in summary["candidate"].items()
                              if value and not summary["baseline"][key])
    summary["regressions"] = sorted(key for key, value in summary["candidate"].items()
                                    if not value and summary["baseline"][key])
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
