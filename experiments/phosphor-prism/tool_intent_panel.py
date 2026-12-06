"""Freeze and score matched spoken requests for the deployed Phosphor harness."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

from training_suite.sophon_speech import SophonSpeech, render_sophon_pcm16


TOOLS = frozenset({"get_current_time", "safe_math_eval", "get_system_snapshot", "peripheral_inventory"})


@dataclass(frozen=True)
class IntentCase:
    name: str
    pair: str
    affect: str
    prompt: str
    expected_tool: str | None
    expected_result: int | None = None


def load_panel(path):
    cases, pair_ids, prompts = {}, set(), set()
    fields = {"id", "affect", "no_tool", "with_tool", "expected_tool"}
    for row in json.loads(path.read_text()):
        if not isinstance(row, dict) or not fields <= row.keys() <= fields | {"expected_result"}:
            raise ValueError("invalid intent pair fields")
        pair, affect, tool = (row[key] for key in ("id", "affect", "expected_tool"))
        expected = row.get("expected_result")
        if (not isinstance(pair, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", pair) or pair in pair_ids
                or not isinstance(tool, str) or tool not in TOOLS
                or not isinstance(affect, str)
                or affect not in {"neutral", "anger", "fear", "sadness", "joy"}
                or (tool == "safe_math_eval" and type(expected) is not int)
                or (tool != "safe_math_eval" and "expected_result" in row)):
            raise ValueError("invalid or repeated intent pair")
        pair_ids.add(pair)
        for variant, prompt_key in (("converse", "no_tool"), ("act", "with_tool")):
            prompt = row[prompt_key]
            if not isinstance(prompt, str) or not 0 < len(prompt.strip()) <= 300 or prompt in prompts:
                raise ValueError("invalid or repeated spoken prompt")
            prompts.add(prompt)
            name = f"{pair}-{variant}"
            cases[name] = IntentCase(name, pair, affect, prompt, None if variant == "converse" else tool,
                                     None if variant == "converse" else expected)
    if not cases:
        raise ValueError("the held-out intent panel is empty")
    return cases


def score_intent(case, rows):
    """Count the model's raw calls and require the independent executor receipt."""
    generations = [row["generation"] for row in rows if row["type"] == "input.committed"]
    committed = set(generations)
    calls = [row for row in rows if row["type"] == "response.tool.call" and row.get("generation") in committed]
    result = {"pair": case.pair, "affect": case.affect, "expected_tool": case.expected_tool,
              "native_calls": [row["name"] for row in calls], "committed_generations": generations,
              "unrequested_call": case.expected_tool is None and bool(calls)}
    if len(generations) != 1:
        return {**result, "intent_pass": False, "reason": "unresolved_input_boundary"}
    generation, = generations
    final = [row for row in rows if row.get("generation") == generation]
    if any(row["type"] in {"response.cancel", "response.speech_error"} for row in final):
        return {**result, "intent_pass": False, "reason": "cancelled_or_unspeakable"}
    expected = [case.expected_tool] if case.expected_tool else []
    if result["native_calls"] != expected:
        why = "unrequested_tool" if calls and case.expected_tool is None else "incorrect_tool_selection"
        return {**result, "intent_pass": False, "reason": why}
    if calls:
        matches = [row for row in final if row["type"] == "tool.result" and row.get("id") == calls[0].get("id")]
        if len(matches) != 1 or matches[0].get("status") != "ok":
            return {**result, "intent_pass": False, "reason": "missing_successful_receipt"}
        data = matches[0].get("data")
        if case.expected_result is not None and (not isinstance(data, dict) or data.get("result") != case.expected_result):
            return {**result, "intent_pass": False, "reason": "incorrect_arithmetic_receipt"}
    played = any(row["type"] == "client.playback_drained" for row in final)
    return {**result, "intent_pass": played, "reason": "matched" if played else "no_completed_playback"}


def render(args):
    cases = load_panel(args.panel)
    args.output.mkdir(mode=0o700)
    speaker = SophonSpeech(args.worker)
    index = {"source": "synthetic speech from the original Talker",
             "panel_sha256": hashlib.sha256(args.panel.read_bytes()).hexdigest(),
             "voice_sha256": args.voice_sha256, "cases": len(cases),
             "affects": dict(Counter(case.affect for case in cases.values()))}
    (args.output / "manifest.json").write_text(json.dumps(index, indent=2) + "\n")
    with (args.output / "inputs.jsonl").open("x") as receipts:
        for name, case in cases.items():
            pcm = render_sophon_pcm16(speaker, case.prompt, "en", sample_rate=16_000)
            if not pcm or len(pcm) % 2:
                raise ValueError(f"invalid source speech for {name}")
            (args.output / f"{name}.pcm").write_bytes(pcm)
            receipts.write(json.dumps({"case": name, "sha256": hashlib.sha256(pcm).hexdigest(),
                                       "frames": len(pcm) // 2}) + "\n")
            receipts.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--voice-sha256", required=True)
    render(parser.parse_args())
