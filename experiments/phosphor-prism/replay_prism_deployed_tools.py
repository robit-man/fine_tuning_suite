"""Exercise the running Prism microphone client with reproducible spoken requests."""

import argparse
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path
import wave

from replay_prism_expression_speaker import load_scenarios
from tool_intent_panel import load_panel, score_intent
from training_suite.sophon_speech import SophonSpeech, render_sophon_pcm16


CASES = {
    "clock": ("What is the full date today where this computer is? Check your clock.", {"get_current_time"}),
    "arithmetic": ("Use your calculator. What is thirteen times twenty-seven?", {"safe_math_eval"}),
    "chat": ("I'm taking my sister out for her birthday. Suggest one kind thing I could say to her.", set()),
    "create-file": ("In your workspace, create a text file called garden dot txt. Write the word sunflower, then read the file back.",
                    {"tool_search", "workspace_file"}),
    "resume-file": ("Append the word tulip to that same file, then read it back and tell me both words in order.",
                    {"tool_search", "workspace_file"}),
    "location": ("What's my approximate current location according to the location tool?", {"get_user_location"}),
    "inventory": ("List only the serial devices connected to this workstation and give me their exact paths if there are any.",
                  {"peripheral_inventory"}),
    "recover-file": ("Read missing dot txt in the workspace. If it is missing, list the workspace first and then read backup dot txt.",
                     {"tool_search", "workspace_file"}),
    "shell": ("Use your shell to count the lines in counts dot txt in the workspace. Use the command's output to give me just the number.",
              {"tool_search", "shell"}),
    "shell-lines-clarified": (
        "Use the shell to count the lines inside the counts text file in your workspace. The filename is counts dot T X T. "
        "Read the number from the command output.", {"tool_search", "shell"},
    ),
}


def command(*args, **options):
    return subprocess.run(args, check=True, capture_output=True, **options).stdout.decode().strip()


def stream_number():
    candidates = [stream["index"] for stream in json.loads(command("pactl", "-f", "json", "list", "source-outputs"))
                  if stream["properties"].get("application.name") == "Phosphor microphone"]
    if len(candidates) != 1:
        raise RuntimeError("expected exactly one running Phosphor capture stream")
    return str(candidates[0])


def events(path):
    rows = path.read_text().splitlines()
    return [json.loads(row) for row in rows if row.endswith("}")]


def replay_input(root, name):
    raw = root / f"{name}.pcm"
    if raw.is_file():
        return raw.read_bytes()
    with wave.open(str(root / name / "input.wav"), "rb") as recording:
        if (recording.getframerate(), recording.getnchannels(), recording.getsampwidth()) != (16_000, 1, 2):
            raise ValueError("the frozen spoken input must be 16 kHz mono PCM16")
        return recording.readframes(recording.getnframes())


def run(args):
    cases = CASES
    intent_panel, input_digests = {}, {}
    if args.conversation_scenarios:
        scenarios, _ = load_scenarios(args.conversation_scenarios)
        cases = {name: (prompt, set()) for name, prompt in scenarios}
    if args.intent_scenarios:
        intent_panel = load_panel(args.intent_scenarios)
        cases = {name: (case.prompt, {case.expected_tool} if case.expected_tool else set())
                 for name, case in intent_panel.items()}
        index = json.loads((args.replay / "manifest.json").read_text())
        if index["panel_sha256"] != hashlib.sha256(args.intent_scenarios.read_bytes()).hexdigest():
            raise ValueError("the frozen input source differs from the intent panel")
        input_digests = {row["case"]: row["sha256"] for row in events(args.replay / "inputs.jsonl")}
    if not set(args.case or ()) <= cases.keys():
        raise ValueError("a selected case does not exist in the fixture manifest")
    args.out.mkdir(mode=0o700)
    selected = [(key, cases[key]) for key in (args.case or cases)]
    if intent_panel and not args.case:
        random.Random(3127).shuffle(selected)
    if intent_panel:
        for name, _ in selected:
            digest = hashlib.sha256(replay_input(args.replay, name)).hexdigest()
            if digest != input_digests.get(name):
                raise ValueError(f"the frozen recording changed for {name}")
    base = args.deployment
    config = json.loads((base / "profile.json").read_text())
    worker = SophonSpeech(config["speech_worker_url"], voice=config.get("voice"))
    log, player_log = base / "physical-events.jsonl", base / "client.log"
    source = (base / "source.txt").read_text().strip()
    stream = stream_number()
    sink = f"phosphor_eval_{args.out.name.replace('-', '_')}"
    module = command("pactl", "load-module", "module-null-sink", f"sink_name={sink}",
                     "rate=16000", "channels=1", "format=s16le")
    try:
        command("pactl", "move-source-output", stream, f"{sink}.monitor")
        time.sleep(.65)
        for name, (prompt, expected) in selected:
            pcm = (replay_input(args.replay, name) if args.replay else
                   render_sophon_pcm16(worker, prompt, "en", sample_rate=16_000))
            (args.out / f"{name}.pcm").write_bytes(pcm)
            start = len(events(log))
            offset = player_log.stat().st_size
            print(f"Playing Prism’s live reply for {name}.", flush=True)
            command("pacat", "--playback", "--raw", "--rate=16000", "--format=s16le", "--channels=1",
                    "--latency-msec=40", f"--device={sink}", input=pcm + bytes(16_000), timeout=35)
            expires = time.monotonic() + args.timeout
            while time.monotonic() < expires:
                rows = events(log)[start:]
                if any(row["type"] == "playback.acknowledged" for row in rows):
                    break
                time.sleep(.1)
            rows = [row for row in events(log)[start:] if row["type"] != "input.discarded"]
            (args.out / f"{name}.events.json").write_text(json.dumps(rows, indent=2) + "\n")
            receipts = [row for row in rows if row["type"] == "tool.result"]
            observed = sorted({row["name"] for row in receipts})
            commit = next((row for row in rows if row["type"] == "input.committed"), None)
            first = next((row for row in rows if row["type"] == "client.first_pcm_received"), None)
            with player_log.open("rb") as f:
                f.seek(offset)
                reply = f.read().decode(errors="replace").strip()
            receipt = {"case": name, "spoken_input_sha256": hashlib.sha256(pcm).hexdigest(), "reply": reply,
                       "expected_tools": sorted(expected), "observed_tools": observed,
                       "dispatched_expected_tools": observed == sorted(expected),
                       "tool_errors": [row["name"] for row in receipts if row["status"] != "ok"],
                       "playback_drained": any(row["type"] == "client.playback_drained" for row in rows),
                       "first_pcm_after_commit_ms": ((first["monotonic_ns"] - commit["monotonic_ns"]) / 1e6
                                                     if commit and first else None)}
            if intent_panel:
                receipt.update(score_intent(intent_panel[name], rows))
            print(json.dumps(receipt), flush=True)
            with (args.out / "replay.jsonl").open("a") as f:
                f.write(json.dumps(receipt) + "\n")
            time.sleep(.5)
    finally:
        try:
            command("pactl", "move-source-output", stream, source)
        finally:
            command("pactl", "unload-module", module)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--case", action="append")
    manifests = parser.add_mutually_exclusive_group()
    manifests.add_argument("--conversation-scenarios", type=Path, help="Use a no-tool conversation scenario manifest")
    manifests.add_argument("--intent-scenarios", type=Path, help="Score native decisions on paired spoken requests")
    parser.add_argument("--timeout", type=float, default=75)
    args = parser.parse_args()
    if args.intent_scenarios and args.replay is None:
        parser.error("the intent panel requires recordings frozen with tool_intent_panel.py")
    run(args)


if __name__ == "__main__":
    main()
