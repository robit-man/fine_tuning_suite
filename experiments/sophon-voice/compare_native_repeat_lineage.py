"""Attribute original Talker repeat variation to frames and acoustic scheduling."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import torch
from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json


def load(path):
    return read_pinned(path, digest(path))


@lru_cache(maxsize=128)
def frames(path, pin):
    if digest(path) != pin:
        raise ValueError(f"Native frame digest changed: {path}")
    return load_file(path)["frames"]


def same_tensor(first, second):
    return first.shape == second.shape and first.dtype == second.dtype and torch.equal(first, second)


def compare(out):
    registered = load(out / "registration.json")
    captures = out / "capture"
    rows, groups = [], defaultdict(Counter)
    for case in registered["rows"]:
        origin = Path(registered["archives"][case["archive"]]["root"]) / "capture"
        name = case["source_id"]
        baseline, repeat = load(origin / f"{name}.json"), load(captures / f'{case["id"]}.json')
        if (baseline["waveform_sha256"] != case["source_sha256"] or not repeat["native_replay_exact"]
                or not baseline["native_replay_exact"] or baseline["tagged_text"] != repeat["tagged_text"]):
            raise ValueError("Native repeat lineage changed")
        first = frames(origin / f"{name}.safetensors", baseline["latent_sha256"])
        second = frames(captures / f'{case["id"]}.safetensors', repeat["latent_sha256"])
        if digest(origin / f"{name}.wav") != baseline["waveform_sha256"] or digest(captures / f'{case["id"]}.wav') != repeat["waveform_sha256"]:
            raise ValueError("Repeat audio digest changed")
        row = {"id": case["id"], "partition": case["partition"], "repeat": case["repeat"],
               "source_id": name, "source_sha256": baseline["waveform_sha256"], "repeat_sha256": repeat["waveform_sha256"],
               "pcm_exact": baseline["waveform_sha256"] == repeat["waveform_sha256"],
               "frames_exact": same_tensor(first, second), "text_clock_exact": baseline["text_alignment"] == repeat["text_alignment"],
               "adapter_schedule_exact": baseline["native_adapter_plans"] == repeat["native_adapter_plans"],
               "decoder_schedule_exact": baseline["native_decoder_batches"] == repeat["native_decoder_batches"],
               "duration_samples_delta": repeat["replay_samples"] - baseline["replay_samples"]}
        row["schedule_exact"] = row["adapter_schedule_exact"] and row["decoder_schedule_exact"]
        rows.append(row)
        group = groups[row["partition"]]
        group["attempts"] += 1
        for key in ("pcm_exact", "frames_exact", "text_clock_exact", "adapter_schedule_exact", "decoder_schedule_exact", "schedule_exact"):
            group[key] += int(row[key])
        if not row["pcm_exact"]:
            if not row["frames_exact"]:
                group["different_pcm_and_native_frames"] += 1
            elif not row["schedule_exact"]:
                group["different_pcm_same_frames_changed_schedule"] += 1
            else:
                group["different_pcm_same_frames_same_schedule"] += 1
    write_json(out / "repeat-lineage.json", {"scope": "Compare every registered original-level repeat with its archived native frames and acoustic schedules. Observational attribution, without inferring causation from schedule alone.",
               "registration_sha256": digest(out / "registration.json"),
               "capture_evidence_sha256": digest(out / "capture-evidence.sha256"),
               "summary": {key: dict(value) for key, value in groups.items()}, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    compare(parser.parse_args().out)
