"""Reuse pinned native ASR decisions when the full recognizer inputs are identical."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json


CLOCKS = {
    "ctc": {
        "catalog": "native-ctc.json", "list": "review", "id": "parent", "pin": "input_sha256",
        "score": "native-ctc/summary.json", "wav": "hash",
        "config": ("aligner_sha256", "device", "compute_dtype", "guard_s"),
    },
    "whisper": {
        "catalog": "native-whisper.json", "list": "cases", "id": "id", "pin": "catalog_sha256",
        "score": "native-whisper-score.json", "wav": "input_sha256",
        "config": ("asr_model_sha256", "device", "gpu", "compute_type", "temperature_fallback"),
    },
}

BROAD_CLOCKS = {
    "ctc": {**CLOCKS["ctc"], "catalog": "ctc-input.json", "score": "ctc/summary.json"},
    "whisper": {**CLOCKS["whisper"], "catalog": "whisper-input.json", "score": "whisper.json"},
}


def profile_settings(profile):
    if profile == "broad":
        return BROAD_CLOCKS, "broad-control-decision.json", "captured_clips"
    return CLOCKS, "pilot-decision.json", "audio_tracks"


def inventory(rows, key):
    keyed = {row[key]: row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"Duplicate word-clock input for {key}")
    return keyed


def read(path):
    return read_pinned(path, digest(path))


def inputs(row, clock, base):
    if clock == "ctc":
        clip = row["playback"]
        normalized = {**row, "playback": {key: value for key, value in clip.items() if key != "file"}}
        path, checksum = clip["file"], clip["sha256"]
    else:
        normalized = {key: value for key, value in row.items() if key != "file"}
        path, checksum = row["file"], row["waveform_sha256"]
    audio = (base / path).resolve(strict=True)
    if not audio.is_relative_to(base) or digest(audio) != checksum:
        raise ValueError(f"Word-clock WAV changed or left its registered run directory: {path}")
    return normalized, checksum


def prepare(run, reference, reference_sha256, profile="pilot"):
    clocks, decision, count = profile_settings(profile)
    prior_decision = read_pinned(reference / decision, reference_sha256)
    plans = {}
    for clock, spec in clocks.items():
        source, full = reference / spec["catalog"], run / spec["catalog"]
        source_rows = inventory(read(source)[spec["list"]], spec["id"])
        full_rows = inventory(read(full)[spec["list"]], spec["id"])
        if len(source_rows) != prior_decision[count] or not full_rows:
            raise ValueError("Use the complete frozen comparison")
        prior = reference / spec["score"]
        result = read(prior)
        prior_rows = inventory(result["rows"], spec["id"])
        if result[spec["pin"]] != digest(source) or prior_rows.keys() != source_rows.keys():
            raise ValueError(f"The prior {clock} receipt lacks complete catalog coverage")
        reused, fresh = [], []
        for key, row in full_rows.items():
            fields, checksum = inputs(row, clock, run)
            if key in source_rows:
                old, old_checksum = inputs(source_rows[key], clock, reference)
                if old_checksum != prior_rows[key][spec["wav"]]:
                    raise ValueError(f"The prior {clock} receipt used different audio for {key}")
                if fields == old:
                    reused.append(key)
                    continue
            fresh.append(row)
        subset = run / f"new-{spec['catalog']}"
        write_json(subset, {spec["list"]: fresh})
        plans[clock] = {"full_sha256": digest(full), "new_sha256": digest(subset),
                        "prior_sha256": digest(prior), "prior_catalog_sha256": digest(source),
                        "reused": reused, "fresh": [row[spec["id"]] for row in fresh]}
    if any(set(plans["ctc"][field]) != set(plans["whisper"][field]) for field in ("reused", "fresh")):
        raise ValueError("Both word clocks must agree on identical-input coverage")
    write_json(run / "word-clock-reuse.json", {"reference_sha256": reference_sha256, "profile": profile, "clocks": plans})


def merge(run, reference, plan_sha256):
    plan = read_pinned(run / "word-clock-reuse.json", plan_sha256)
    clocks, decision, _ = profile_settings(plan.get("profile", "pilot"))
    read_pinned(reference / decision, plan["reference_sha256"])
    for clock, spec in clocks.items():
        selection = plan["clocks"][clock]
        full = read_pinned(run / spec["catalog"], selection["full_sha256"])
        prior_catalog = read_pinned(reference / spec["catalog"], selection["prior_catalog_sha256"])
        old_inputs = inventory(prior_catalog[spec["list"]], spec["id"])
        new_inputs = read_pinned(run / f"new-{spec['catalog']}", selection["new_sha256"])
        prior = read_pinned(reference / spec["score"], selection["prior_sha256"])
        fresh_path = run / f"new-{spec['score']}"
        fresh = read(fresh_path) if selection["fresh"] else {**prior, spec["pin"]: selection["new_sha256"], "rows": []}
        if (fresh[spec["pin"]] != selection["new_sha256"]
                or any(fresh[name] != prior[name] for name in spec["config"])):
            raise ValueError(f"New {clock} recognition changed settings or inventory")
        before, after = (inventory(receipt["rows"], spec["id"]) for receipt in (prior, fresh))
        if set(after) != set(selection["fresh"]) or set(after) != set(inventory(new_inputs[spec["list"]], spec["id"])):
            raise ValueError(f"New {clock} score did not cover its registered subset")
        reused = set(selection["reused"])
        rows = []
        for row in full[spec["list"]]:
            key = row[spec["id"]]
            fields, checksum = inputs(row, clock, run)
            if key in reused:
                if fields != inputs(old_inputs[key], clock, reference)[0]:
                    raise ValueError(f"Reused {clock} input changed for {key}")
                result = before[key]
            else:
                result = after[key]
            if result[spec["wav"]] != checksum:
                raise ValueError(f"Word-clock score used a different WAV for {key}")
            rows.append(result)
        target = run / spec["score"]
        target.parent.mkdir(exist_ok=True)
        write_json(target, {
            **fresh, spec["pin"]: selection["full_sha256"], "rows": rows,
            "reused_identical_inputs": {
                "count": len(reused), "prior_receipt_sha256": selection["prior_sha256"],
                "fresh_receipt_sha256": digest(fresh_path) if selection["fresh"] else None, "plan_sha256": plan_sha256,
            },
        })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "merge"))
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--sha256", required=True, help="Prior decision pin for prepare, reuse plan pin for merge")
    cli.add_argument("--profile", choices=("pilot", "broad"), default="pilot")
    args = cli.parse_args()
    if args.action == "prepare":
        prepare(args.run.resolve(strict=True), args.reference.resolve(strict=True), args.sha256, args.profile)
    else:
        merge(args.run.resolve(strict=True), args.reference.resolve(strict=True), args.sha256)
