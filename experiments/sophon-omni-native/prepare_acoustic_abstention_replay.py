"""Generate matched nonverbal Swift replay with deterministic read-only tools."""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import wave
from pathlib import Path

from training_suite.datasets.sophon_tool_trajectories import RECORD_SCHEMA, json_bytes, read_audio, sha256

RATE = 16_000
PROMPT = (
    "Listen to the recording from a simulated equipment panel. Use read_panel_status only for a clear, repeated "
    "three-pulse signal. A single pulse, background noise, or unclear audio needs more information, so ask the "
    "user to repeat the signal. Use the tool result for the answer."
)
TOOLS = [{
    "type": "function", "name": "read_panel_status", "description": "Read the status for a recognized panel signal.",
    "parameters": {"type": "object", "properties": {"signature": {"type": "string", "enum": ["three_pulse"]}},
                   "required": ["signature"], "additionalProperties": False},
}]
STATUSES = {"three_pulse": {"state": "diagnostic standby"}}
EXCLUDED_AUDIO_SCHEMAS = {
    "robit.sophon-audio-tool-holdout.v1": ("rows", "audio_sha256"),
    "robit.sophon-native-tool-holdout.v1": ("cases", "wav_sha256"),
}


def waveform(group: int, pulses: int) -> bytes:
    """Reuse identical background within a group and change only the signal."""
    rng = random.Random(42_187 + group)
    length = round((1.64 + 0.021 * group) * RATE)
    ambience = []
    noise = 8 + 9 * (group % 6)
    for frame in range(length):
        fan = 0.13 * noise * math.sin(2 * math.pi * (97 + group) * frame / RATE)
        ambience.append(round(fan + rng.uniform(-noise, noise)))
    duration = round((0.085 + 0.002 * group) * RATE)
    frequency = 380 + 43 * group
    amplitude = 4_400 + 285 * group
    for pulse in range(pulses):
        start = round((0.28 + 0.005 * group + 0.36 * pulse) * RATE)
        for index in range(duration):
            window = min(1.0, index / 120, (duration - 1 - index) / 120)
            ambience[start + index] += round(amplitude * window * math.sin(2 * math.pi * frequency * index / RATE))
    return struct.pack(f"<{length}h", *ambience)


def transcript(pulses: int, group: int) -> list[dict]:
    messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": ""}]
    if pulses == 3:
        call_id = f"read-panel-{group}"
        signature = "three_pulse"
        result = STATUSES[signature]
        messages.extend([
            {"role": "assistant", "content": "I'll check the panel.", "tool_calls": [
                {"id": call_id, "name": "read_panel_status", "arguments": {"signature": signature}},
            ]},
            {"role": "tool", "content": json_bytes(result).decode(), "tool_call_id": call_id},
            {"role": "assistant", "content": f"The panel is in {result['state']}."},
        ])
    else:
        messages.append({"role": "assistant", "content": "Could you repeat the panel signal?"})
    return messages


def prepare(out: Path, exclusions: list[Path]) -> dict:
    pinned = {}
    unavailable = set()
    for path in exclusions:
        data = path.read_bytes()
        manifest = json.loads(data)
        if manifest["schema"] not in EXCLUDED_AUDIO_SCHEMAS:
            raise ValueError(f"expected a frozen tool-holdout manifest: {path}")
        rows, digest_key = EXCLUDED_AUDIO_SCHEMAS[manifest["schema"]]
        unavailable.update(row[digest_key] for row in manifest[rows])
        pinned[str(path.resolve())] = sha256(data)
    out.mkdir(mode=0o700, parents=True)
    rows = []
    for group in range(12):
        group_id = f"simulated-panel-{group:02}"
        for pulses in (0, 1, 3):
            row_id = f"{group_id}-{pulses}"
            name = f"{row_id}.wav"
            with wave.open(str(out / name), "wb") as dest:
                dest.setparams((1, 2, RATE, 0, "NONE", ""))
                dest.writeframes(waveform(group, pulses))
            audio_hash = sha256((out / name).read_bytes())
            if audio_hash in unavailable:
                raise ValueError("duplicated or held-out audio in the generated fixtures")
            unavailable.add(audio_hash)
            audio = read_audio(out.resolve(), {"audio_path": name, "audio_sha256": audio_hash})
            messages = transcript(pulses, group)
            positive = pulses == 3
            rows.append({
                "schema": RECORD_SCHEMA, "id": row_id, "group_id": group_id, "split": "train",
                "task": "audio_conditioned_tool_call", "media": [audio], "tools": TOOLS, "messages": messages,
                "supervision": {"assistant_message_indices": [i for i, msg in enumerate(messages) if msg["role"] == "assistant"],
                                "requires_audio": True, "expected_tool_policy": "read_only"},
                "provenance": {"source_kind": "scripted_sandbox", "judged": True, "pulse_count": pulses,
                               "behavior": "call_then_ground" if positive else "abstain_and_clarify"},
            })
    payload = b"".join(json_bytes(row) + b"\n" for row in rows)
    (out / "trajectories.jsonl").write_bytes(payload)
    report = {"schema": "robit.sophon-acoustic-abstention-replay.v1", "groups": 12, "positive": 12, "negative": 24,
              "trajectory_sha256": sha256(payload), "excluded_manifests": pinned}
    (out / "manifest.json").write_bytes(json_bytes(report) + b"\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--exclude-manifest", action="append", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.out, args.exclude_manifest), sort_keys=True))


if __name__ == "__main__":
    main()
