"""Verify grouped naturalness caller audio before either deployed replay."""

import argparse
import json
from pathlib import Path

from score_naturalness_qualification import panel_inputs
from tool_horizon_recording import file_sha, write_json


def verify(cases, registration, gates, manifest, ledger, voice):
    panel, _, inventory = panel_inputs(cases, registration, manifest, gates)
    registered = json.loads(registration.read_text())
    rendered = json.loads(manifest.read_text())
    voice_sha = file_sha(voice)
    if rendered["voice_sha256"] != voice_sha or rendered["sample_rate_hz"] != 16_000:
        raise ValueError("the rendered caller voice or sample rate differs from the registered replay")

    if [row["id"] for row in rendered["turns"]] != [row["id"] for row in panel]:
        raise ValueError("rendered conversations must follow the registered order")
    turns = [turn for case in panel for turn in inventory[case["id"]]["utterances"]]
    by_prompt = {turn["prompt_sha256"]: turn for turn in turns}
    if len(turns) != registered["pairs"] or len(by_prompt) != len(turns):
        raise ValueError("the rendered turns must cover each registered caller prompt once")
    ledger_rows = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
    if len(ledger_rows) != len(turns) or any(by_prompt.get(row["prompt_sha256"]) != row for row in ledger_rows):
        raise ValueError("the render ledger differs from the registered PCM inventory")
    if len({row["prompt_sha256"] for row in ledger_rows}) != len(turns):
        raise ValueError("the render ledger repeats a caller prompt")
    for turn in turns:
        path = manifest.parent / f"{turn['prompt_sha256']}.pcm"
        if turn["error"] is not None or not turn["pcm_sha256"] or turn["samples"] <= 0:
            raise ValueError(f"the original Talker did not render {turn['prompt_sha256']}")
        if path.stat().st_size != 2 * turn["samples"]:
            raise ValueError(f"the rendered PCM has the wrong sample count: {path}")

    return {
        "conversations": len(panel), "caller_turns": len(turns),
        "registration_sha256": file_sha(registration), "manifest_sha256": file_sha(manifest),
        "render_ledger_sha256": file_sha(ledger), "voice_sha256": voice_sha, "sample_rate_hz": 16_000,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "registration", "gates", "manifest", "ledger", "voice", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, verify(args.cases, args.registration, args.gates, args.manifest, args.ledger, args.voice))


if __name__ == "__main__":
    main()
