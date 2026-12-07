"""Capture frozen Full-Duplex-Bench v1 CANDOR audio through the deployed Ornith client."""

import argparse
import json
from pathlib import Path
import secrets
from statistics import median
import subprocess
import wave

from compare_prism_candor import digest
from probe_prism_candor_boundaries import SUBSETS
from replay_ornith_duplex_v3 import collect_voice, local_port
from run_prism_intent_replay import isolated_replay_sinks
from tool_horizon_portal import horizon_portal_listener
from tool_horizon_recording import next_attempt, publish_receipt, recording_directory, write_json


TRAILING_SECONDS = 5
OUTPUT_RATE = 24_000
FRAME_NS = 20_000_000


def load_cohort(path, expected_hash):
    if digest(path) != expected_hash:
        raise ValueError("the frozen CANDOR cohort changed")
    cohort = json.loads(path.read_text())
    expected = {(subset, number) for subset, (_, _, count) in SUBSETS.items() for number in range(1, count + 1)}
    actual = [(row["subset"], row["case"]) for row in cohort["cases"]]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("CANDOR replay needs the full, unique 335-recording inventory")
    return cohort


def load_recording(folder, row):
    annotation, marker, _ = SUBSETS[row["subset"]]
    audio = folder / "input.wav"
    labels = folder / annotation
    if digest(audio) != row["input_sha256"] or digest(labels) != row["annotation_sha256"]:
        raise ValueError(f"the frozen CANDOR input changed for {folder}")
    pcm = subprocess.check_output([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(audio),
        "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
    ])
    annotations = json.loads(labels.read_text())
    if (not pcm or len(pcm) % 2 or not annotations
            or (marker == "[TURN-TAKING]" and len(annotations) != 1)):
        raise ValueError(f"invalid CANDOR recording or annotation count for {folder}")
    for label in annotations:
        start, end = label["timestamp"]
        if label["text"] != marker or not 0 <= start <= end <= len(pcm) / 32_000 + .02:
            raise ValueError(f"invalid CANDOR annotation for {folder}")
    return audio, pcm, annotations


def read_monitor(raw, blocks, sample_rate):
    with wave.open(str(raw), "rb") as source:
        if source.getparams()[:3] != (1, 2, sample_rate):
            raise ValueError("the independent monitor audio format changed")
        pcm = source.readframes(source.getnframes())
    if sum(block["pcm_bytes"] for block in blocks) != len(pcm):
        raise ValueError("monitor timestamps do not cover the recorded audio")
    return pcm


def monitor_origin_ns(blocks):
    return round(median(block["read_ns"] - (index + 1) * FRAME_NS for index, block in enumerate(blocks)))


def align_monitor(raw, output, blocks, input_ns, duration_s):
    """Put the contiguous monitor track on the input clock using block receipt timestamps."""
    pcm = read_monitor(raw, blocks, OUTPUT_RATE)
    size = round(duration_s * OUTPUT_RATE) * 2
    offset_ns = None
    audible = False
    if input_ns is not None and blocks:
        offset_ns = monitor_origin_ns(blocks) - input_ns
        offset_bytes = round(offset_ns * OUTPUT_RATE / 1e9) * 2
        aligned = (bytes(min(offset_bytes, size)) + pcm if offset_bytes >= 0 else pcm[-offset_bytes:])[:size]
        audible = any(block["peak"] >= 200 and input_ns <= block["read_ns"] < input_ns + duration_s * 1e9
                      for block in blocks)
    else:
        aligned = b""
    with wave.open(str(output), "wb") as stream:
        stream.setparams((1, 2, OUTPUT_RATE, 0, "NONE", "not compressed"))
        stream.writeframes(aligned.ljust(size, b"\0"))
    return offset_ns, audible


def capture_case(args, row, directory, portal, token, sinks, ports):
    source = args.dataset / row["subset"] / str(row["case"])
    audio, pcm, labels = load_recording(source, row)
    directory.mkdir(mode=0o700)
    token_path = directory / "portal-auth"
    token_path.touch(mode=0o600, exist_ok=False)
    token_path.write_text(token + "\n")
    raw = directory / "speaker-monitor.wav"
    try:
        events, blocks, input_ns, error = collect_voice(
            args, directory, pcm, args.profile, ports, sinks, portal, token_path,
            output_name=raw.name, trailing_seconds=TRAILING_SECONDS, followup_seconds=0,
        )
    finally:
        token_path.unlink(missing_ok=True)
    duration_s = len(pcm) / 32_000 + TRAILING_SECONDS
    output = directory / "output.wav"
    offset_ns, audible = align_monitor(raw, output, blocks, input_ns, duration_s)
    (directory / "input.wav").write_bytes(audio.read_bytes())
    write_json(directory / "events.json", events)
    write_json(directory / "speaker-monitor.json", blocks)
    write_json(directory / "annotations.json", labels)
    commits = []
    if input_ns is not None:
        commits = [(event["monotonic_us"] * 1000 - input_ns) / 1e9 for event in events
                   if event["event"] == "turn_committed"]
        commits = [stamp for stamp in commits if 0 <= stamp < duration_s]
    record = {**row, "runtime_id": args.runtime_id, "panel_sha256": args.manifest_sha256,
              "trailing_seconds": TRAILING_SECONDS, "sample_rate": OUTPUT_RATE,
              "input_start_monotonic_ns": input_ns, "monitor_receipt_offset_ns": offset_ns,
              "monitor_clock": "PipeWire monitor block receipt with sample-clock alignment",
              "tool_catalog": "deployed schemas with effect dispatch disabled for CANDOR",
              "commits_s": commits, "audible_playback": audible, "capture_error": error,
              "output_sha256": digest(output),
              "raw_artifacts": {name: digest(directory / name) for name in (
                  "input.wav", "output.wav", raw.name, "events.json", "client.log",
                  "speaker-monitor.json", "annotations.json",
              )}}
    publish_receipt(directory, record)
    print(json.dumps({"subset": row["subset"], "case": row["case"], "commits_s": commits,
                      "audible_playback": audible, "capture_error": error}), flush=True)


def run_cohort(args, cohort, identity, capture):
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with isolated_replay_sinks() as sinks:
        for subset in (args.subset,) if args.subset else SUBSETS:
            root = args.output / subset
            with recording_directory(root, identity, resume=True):
                for row in cohort["cases"]:
                    if row["subset"] != subset or args.case and row["case"] not in args.case:
                        continue
                    case = str(row["case"])
                    if next_attempt(root, case, args.runtime_id, args.manifest_sha256):
                        capture(row, root / case, sinks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "manifest", "output", "harness", "suite", "client-python", "profile", "catalog", "vad"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).absolute())
    for name in ("manifest-sha256", "client-revision", "runtime-id", "decoder"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--client-dep", action="append", type=Path, default=[])
    parser.add_argument("--subset", choices=SUBSETS)
    parser.add_argument("--case", type=int, action="append")
    args = parser.parse_args()
    if args.case and (args.subset is None or not all(1 <= case <= SUBSETS[args.subset][2] for case in args.case)):
        parser.error("a case subset requires a registered CANDOR group and recording numbers")
    profile = json.loads(args.profile.read_text())
    ports = local_port(profile["speech_worker_url"], speech=True), local_port(args.decoder)
    if (not profile.get("duplex") or not profile.get("live_validation_audio") or not profile.get("log_voice_diagnostics")
            or subprocess.check_output(["git", "-C", str(args.harness), "rev-parse", "HEAD"], text=True).strip()
            != args.client_revision):
        raise ValueError("CANDOR requires the pinned deployed Ornith duplex client with capture diagnostics")
    subprocess.run(["git", "-C", str(args.harness), "diff", "--quiet", "HEAD", "--", "sophon_harness"], check=True)
    cohort = load_cohort(args.manifest, args.manifest_sha256)
    identity = {"runtime_id": args.runtime_id, "client_revision": args.client_revision,
                "panel_sha256": args.manifest_sha256, "dataset_revision": cohort["dataset_revision"],
                "profile_sha256": digest(args.profile), "catalog_sha256": digest(args.catalog),
                "vad_sha256": digest(args.vad), "decoder": args.decoder, "trailing_seconds": TRAILING_SECONDS,
                "code_sha256": {name: digest(Path(__file__).with_name(name)) for name in (
                    Path(__file__).name, "replay_ornith_duplex_v3.py", "replay_egg_production_voice.py",
                    "replay_egg_duplex_barge.py", "tool_horizon_portal.py",
                )}}
    catalog = json.loads(args.catalog.read_text())
    token = secrets.token_hex()
    with horizon_portal_listener(catalog, token) as (portal, _):
        run_cohort(args, cohort, identity, lambda row, directory, sinks:
                   capture_case(args, row, directory, portal, token, sinks, ports))


if __name__ == "__main__":
    main()
