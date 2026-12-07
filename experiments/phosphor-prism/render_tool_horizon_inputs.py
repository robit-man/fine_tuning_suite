"""Freeze played caller audio for the tool horizon panel using the original Talker."""

import argparse
from collections import OrderedDict
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
from pathlib import Path

from training_suite.sophon_speech import SophonSpeech, SophonSpeechError, render_sophon_pcm16


def digest(content):
    return sha256(content).hexdigest()


def render(prompts_path, output, worker_url, voice_file):
    source = prompts_path.read_bytes()
    cases = json.loads(source)
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("duplicate caller task IDs")
    prompts = OrderedDict((digest(prompt.encode()), prompt) for case in cases for prompt in case["turns"])
    if not prompts or any(not prompt.strip() for prompt in prompts.values()):
        raise ValueError("each frozen caller turn must contain text")
    identity = {"source_sha256": digest(source), "voice_sha256": digest(voice_file.read_bytes()), "sample_rate_hz": 16000}
    output.mkdir(mode=0o700, exist_ok=True)
    worker = SophonSpeech(worker_url)
    with (output / "render.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        identity_file = output / "identity.json"
        if identity_file.is_file() and json.loads(identity_file.read_text()) != identity:
            raise ValueError("the frozen caller source or voice changed")
        identity_file.write_text(json.dumps(identity, indent=2) + "\n")
        ledger = output / "prompts.jsonl"
        completed = {}
        if ledger.is_file():
            for line in ledger.read_text().splitlines():
                entry = json.loads(line)
                key = entry["prompt_sha256"]
                if key in completed or key not in prompts:
                    raise ValueError("unexpected repeated or foreign caller recording")
                if entry["pcm_sha256"] is not None and digest((output / f"{key}.pcm").read_bytes()) != entry["pcm_sha256"]:
                    raise ValueError("the frozen caller recording changed")
                completed[key] = entry
        with ledger.open("a", buffering=1) as log:
            for key, prompt in prompts.items():
                if key in completed:
                    continue
                try:
                    pcm = render_sophon_pcm16(worker, prompt, "en", sample_rate=16000)
                    if not pcm or len(pcm) % 2:
                        raise SophonSpeechError("invalid or empty caller PCM")
                    pending = output / f"{key}.tmp"
                    pending.write_bytes(pcm)
                    pending.replace(output / f"{key}.pcm")
                    row = {"prompt_sha256": key, "pcm_sha256": digest(pcm), "samples": len(pcm) // 2, "error": None}
                except SophonSpeechError as exc:
                    row = {"prompt_sha256": key, "pcm_sha256": None, "samples": 0, "error": str(exc)}
                completed[key] = row
                print(json.dumps(row), file=log)
                print(json.dumps({"unique_attempted": len(completed), "unique_planned": len(prompts), **row}), flush=True)

        report = dict(identity)
        report["turns"] = [{"id": case["id"], "utterances": [completed[digest(text.encode())] for text in case["turns"]]}
                           for case in cases]
        manifest = output / "manifest.tmp"
        manifest.write_text(json.dumps(report, indent=2) + "\n")
        manifest.replace(output / "manifest.json")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--caller-prompts", type=Path, required=True)
    cli.add_argument("--voice-file", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--worker", required=True)
    args = cli.parse_args()
    render(args.caller_prompts, args.out, args.worker, args.voice_file)


if __name__ == "__main__":
    main()
