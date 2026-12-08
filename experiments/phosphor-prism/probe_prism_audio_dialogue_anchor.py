"""Compare native audio generation with one explicit dialogue anchor and a transcript control."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Event
from time import monotonic

from probe_native_acoustic_websocket import read_pcm_fixture
from replay_prism_expression_speaker import load_scenarios
from training_suite.sophon_native_server import _speech_prompt, load_acoustic_stack, read_profile


ANCHOR = "Respond to my audio message above."


def run(args):
    scenarios, scenario_digest = load_scenarios(args.scenarios)
    frozen = json.loads((args.fixtures / "summary.json").read_text())
    if frozen["scenario_manifest_sha256"] != scenario_digest:
        raise ValueError("the dialogue fixtures use a different scenario manifest")
    cases = {case["id"]: case for case in frozen["cases"]}
    if cases.keys() != {name for name, _ in scenarios} or len(cases) != len(frozen["cases"]):
        raise ValueError("the frozen dialogue fixture list changed")
    waveforms = {}
    for name, prompt in scenarios:
        case = cases[name]
        path = args.fixtures / name / "input.wav"
        if sha256(path.read_bytes()).hexdigest() != case["input_sha256"] or prompt != case["prompt"]:
            raise ValueError(f"the frozen dialogue waveform or script changed: {name}")
        waveforms[name] = read_pcm_fixture(path)

    profile = read_profile(args.profile)
    if "donor_safetensors" not in profile or "adapter" in profile["qwen4"] or "mcp" in profile:
        raise ValueError("the probe uses the frozen native audio dialogue profile with tools disconnected")
    backplane, embed_pcm, runtime = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    prompt = _speech_prompt(profile["system_prompt"], profile.get("speech_expression"))
    args.out.mkdir(mode=0o700)
    receipt = {"gpu": os.environ["CUDA_VISIBLE_DEVICES"], "runtime": runtime,
               "profile_sha256": sha256(args.profile.read_bytes()).hexdigest(),
               "scenario_manifest_sha256": scenario_digest, "anchor": ANCHOR}
    (args.out / "ready.json").write_text(json.dumps(receipt, indent=2) + "\n")
    results = []
    for name, transcript in scenarios:
        audio = waveforms[name]
        result = {"id": name, "authored_transcript": transcript, **audio.receipt, "conditions": {}}
        encoded = embed_pcm(audio.pcm, Event())
        if encoded is None:
            raise RuntimeError(f"native audio produced no features for {name}")
        for condition, content, media in (("frozen_audio", "", encoded), ("anchored_audio", ANCHOR, encoded),
                                           ("authored_transcript", transcript, None)):
            history = [{"role": "system", "content": prompt}, {"role": "user", "content": content}]
            started = monotonic()
            try:
                turn = backplane.complete_turn(history, media=media, tools=None,
                                               max_new_tokens=profile["max_new_tokens"], cancelled=Event())
            except RuntimeError as error:
                if str(error) != "Qwen4 exhausted the token budget before finishing the turn":
                    raise
                outcome = {"status": "error", "error": str(error)}
            except ValueError as error:
                outcome = {"status": "error", "error": str(error)}
            else:
                if turn is None:
                    raise RuntimeError("native decode returned no completion")
                outcome = {"status": "ok", "reply": turn.text,
                           "tool_calls": [call.as_message_call() for call in turn.calls]}
            result["conditions"][condition] = {**outcome, "elapsed_ms": (monotonic() - started) * 1000}
        results.append(result)
        (args.out / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    (args.out / "summary.json").write_text(json.dumps({
        **receipt, "scope": "fixed native-model input, synthetic WAV and authored transcript, no speaker or tool execution",
        "cases": results,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "fixtures", "scenarios", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
