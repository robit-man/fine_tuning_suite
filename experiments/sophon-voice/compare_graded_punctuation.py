"""Compare the published punctuation component with original graded fitting PCM."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_chunk_seams import pcm16
from audit_graded_punctuation import final_activity
from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import read_clocks, word_catalog
from training_suite.evals.transcription import word_error_counts


def snapshot(root, cohort):
    directory = root / cohort / "fitting"
    summary = directory / "summary.json"
    source = directory / "source.json"
    data = read_pinned(summary, digest(summary))
    identity = read_pinned(source, digest(source))
    rows = {row["id"]: row for row in data["rows"]}
    if (identity["graded_split"] != "train" or len(rows) != len(data["rows"])
            or not all(row["native_replay_exact"] for row in rows.values())):
        raise ValueError("Use complete, exact fitting-only captures")
    return directory, rows, identity, {"summary": digest(summary), "source": digest(source)}


def compare_snapshots(before, after, cohort, guard_pin):
    old_dir, old, a, old_pins = snapshot(before, cohort)
    new_dir, new, b, new_pins = snapshot(after, cohort)
    fields = ("voice_sha256", "upstream_commit", "script_registration_sha256", "grading_fit_sha256",
              "delivery_panel_sha256", "overlay_sha256", "waveform_seed")
    if (old.keys() != new.keys() or any(a[key] != b[key] for key in fields)
            or a.get("punctuation_fit_sha256") or b.get("punctuation_fit_sha256") != guard_pin
            or b["punctuation_strength"] != 1.):
        raise ValueError("A replay changed an input other than the punctuation component")
    return old_dir, old, new_dir, new, {"original": old_pins, "guarded": new_pins}


def stage(args):
    read_pinned(args.guard, args.guard_sha256)
    source = read_pinned(args.reference_plan, args.reference_plan_sha256)
    rows, reviews, catalog, pins = [], [], [], {}
    audio = args.out / "changed-audio"
    audio.mkdir()
    for cohort, expected in (("original", 164), ("additional", 112)):
        old_dir, old, new_dir, new, pins[cohort] = compare_snapshots(args.before, args.after, cohort, args.guard_sha256)
        if len(old) != expected:
            raise ValueError("Use every registered fitting take")
        for key, a in old.items():
            b = new[key]
            if a["tagged_text"] != b["tagged_text"]:
                raise ValueError(f"Replayed text changed for {key}")
            for directory, row in ((old_dir, a), (new_dir, b)):
                if digest(directory / f"{key}.wav") != row["waveform_sha256"]:
                    raise ValueError(f"Replayed PCM changed for {key}")
            identifier = f"{cohort}-{key}"
            changed = a["waveform_sha256"] != b["waveform_sha256"]
            rows.append({"cohort": cohort, "id": key, "score_id": identifier, "changed": changed,
                         "original_sha256": a["waveform_sha256"], "guarded_sha256": b["waveform_sha256"]})
            if not changed:
                continue
            path = audio / f"{identifier}.wav"
            path.hardlink_to(new_dir / f"{key}.wav")
            relative, text = str(path.relative_to(args.out)), b["tagged_text"]
            reviews.append({"parent": identifier, "speaker": "default-clone", "review_stratum": "train",
                            "annotation": text, "playback": {"file": relative, "sha256": b["waveform_sha256"]}})
            catalog.append({"id": identifier, "file": relative, "text": text, "language": "en",
                            "waveform_sha256": b["waveform_sha256"], "samples": b["replay_samples"],
                            "sample_rate_hz": 24000, "max_arrival_gap_ms": None})
    write_json(args.out / "ctc-input.json", {"review": reviews})
    write_json(args.out / "whisper-input.json", {"cases": catalog})
    write_json(args.out / "parakeet-plan.json", {
        "engines": {"parakeet": source["engines"]["parakeet"]},
        "sources": {"changed": {"path": str(args.out / "ctc-input.json"),
                                "sha256": digest(args.out / "ctc-input.json"), "recordings": len(reviews)}},
    })
    write_json(args.out / "paired-input.json", {
        "guard_sha256": args.guard_sha256, "reference_plan_sha256": args.reference_plan_sha256,
        "parakeet_plan_sha256": digest(args.out / "parakeet-plan.json"), "captures": pins, "rows": rows,
        "ctc_input_sha256": digest(args.out / "ctc-input.json"),
        "whisper_input_sha256": digest(args.out / "whisper-input.json"), "changed": len(reviews),
    })


def measure(path, checksum, text, ctc, whisper, third):
    if not checksum == ctc["hash"] == whisper["input_sha256"] == third["sha256"]:
        raise ValueError("Each recognizer must reference the exact original-scale PCM")
    samples = pcm16(path, checksum)
    hypotheses = {"ctc": ctc["decoded"], "whisper": whisper["transcript"], "parakeet": third["transcript"]}
    return samples, {
        "duration_s": len(samples) / 24000, "tail": final_activity(samples, text, ctc, whisper, third),
        "edits": {clock: word_error_counts(text, value)[0] for clock, value in hypotheses.items()},
        "transcripts": hypotheses,
    }


def score(args):
    plan = read_pinned(args.out / "paired-input.json", args.paired_input_sha256)
    original_third = read_pinned(args.reference_parakeet, args.reference_parakeet_sha256)
    if original_third["plan_sha256"] != plan["reference_plan_sha256"] or original_third["engine"] != "parakeet":
        raise ValueError("The prior independent clock must match the fitting registration")
    original = {(row["cohort"], row["parent"]): row for row in original_third["rows"]}
    all_scores = {}
    if plan["changed"]:
        new_plan = read_pinned(args.out / "parakeet-plan.json", plan["parakeet_plan_sha256"])
        changed_third = read_pinned(args.out / "parakeet/recognition.json", args.parakeet_sha256)
        a = read_pinned(args.out / "new-ctc/summary.json", args.ctc_sha256)
        b = read_pinned(args.out / "new-whisper.json", args.whisper_sha256)
        if (a["input_sha256"] != plan["ctc_input_sha256"] or b["catalog_sha256"] != plan["whisper_input_sha256"]
                or changed_third["plan_sha256"] != plan["parakeet_plan_sha256"]
                or changed_third["engine"] != "parakeet" or b["temperature_fallback"]
                or a["device"] != "cpu" or b["device"] != "cpu"
                or new_plan["sources"]["changed"]["recordings"] != plan["changed"]):
            raise ValueError("New recognizers did not score the declared changed subset")
        maps = [{row[key]: row for row in result["rows"]}
                for result, key in ((a, "parent"), (b, "id"), (changed_third, "parent"))]
        ids = {row["score_id"] for row in plan["rows"] if row["changed"]}
        if len(ids) != plan["changed"] or any(mapping.keys() != ids for mapping in maps):
            raise ValueError("A changed native take has missing or extra ASR results")
        all_scores = {key: tuple(mapping[key] for mapping in maps) for key in ids}

    records = []
    for cohort in plan["captures"]:
        old_dir, old, new_dir, new, pins = compare_snapshots(args.before, args.after, cohort, plan["guard_sha256"])
        clock = args.before / cohort / "fitting-clock"
        ctc, whisper = read_clocks(clock, word_catalog(clock))
        if pins != plan["captures"][cohort]:
            raise ValueError("The native capture changed after word clock staging")
        if all_scores:
            a0 = read_pinned(clock / "ctc/summary.json", digest(clock / "ctc/summary.json"))
            w0 = read_pinned(clock / "whisper.json", digest(clock / "whisper.json"))
            for prior, fresh, config in ((a0, a, ("aligner_sha256", "device", "compute_dtype", "guard_s")),
                                          (w0, b, ("asr_model_sha256", "device", "compute_type", "temperature_fallback"))):
                if any(prior[field] != fresh[field] for field in config):
                    raise ValueError("The new word clock changed the pinned recognizer settings")
        for entry in (row for row in plan["rows"] if row["cohort"] == cohort):
            key = entry["id"]
            first, second = old[key], new[key]
            text = first["tagged_text"]
            scores = (ctc[key], whisper[key], original.pop((cohort, key)))
            pcm_a, prior = measure(old_dir / f"{key}.wav", entry["original_sha256"], text, *scores)
            pcm_b, after = measure(new_dir / f"{key}.wav", entry["guarded_sha256"], text,
                                   *all_scores.get(entry["score_id"], scores))
            common = min(len(pcm_a), len(pcm_b))
            different = np.flatnonzero(pcm_a[:common] != pcm_b[:common])
            identical = int(different[0]) if len(different) else common
            if not entry["changed"] and (len(different) or len(pcm_a) != len(pcm_b)):
                raise ValueError("An unchanged PCM receipt diverged")
            records.append({
                **entry, "text": text, "triggered_frames": second["punctuation_advance_frames"],
                "identical_prefix_s": identical / 24000, "original": prior, "guarded": after,
            })
    if original or len(records) != 276:
        raise ValueError("A fitting take is missing from the punctuation comparison")
    changed = [row for row in records if row["changed"]]
    timed = [row for row in changed if row["original"]["tail"] and row["guarded"]["tail"]]
    regressions = {clock: [row["id"] for row in changed if row["guarded"]["edits"][clock]
                           > row["original"]["edits"][clock]] for clock in ("ctc", "whisper", "parakeet")}
    waveforms = {(row["cohort"], row["id"]): row["guarded_sha256"] for row in records}
    zero_exact = 0
    for row in records:
        if row["id"].endswith("-zero"):
            stock = row["id"].removesuffix("-zero") + "-stock"
            zero_exact += waveforms[row["cohort"], stock] == row["guarded_sha256"]
    write_json(args.out / "paired-verdict.json", {
        "scope": "Fitting-only native punctuation replay. Original PCM and exact-input word scores are preserved.",
        "paired_input_sha256": args.paired_input_sha256, "takes": len(records), "changed": len(changed),
        "changed_with_supported_ends": len(timed), "word_regressions": regressions,
        "changed_before_final_word_end": [row["id"] for row in timed if row["identical_prefix_s"]
                                          < row["original"]["tail"]["last_end_s"]],
        "active_tail_reduced": [row["id"] for row in timed
                                if row["original"]["tail"]["active_s"] - row["guarded"]["tail"]["active_s"] >= .2],
        "zero_controls_exact": zero_exact,
        "rows": records,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(required=True, dest="mode")
    for mode in (modes.add_parser("stage"), modes.add_parser("score")):
        for name in ("before", "after", "out"):
            mode.add_argument(f"--{name}", type=Path, required=True)
    for name in ("guard", "reference-plan"):
        modes.choices["stage"].add_argument(f"--{name}", type=Path, required=True)
        modes.choices["stage"].add_argument(f"--{name}-sha256", required=True)
    modes.choices["score"].add_argument("--reference-parakeet", type=Path, required=True)
    for name in ("paired-input", "reference-parakeet", "ctc", "whisper", "parakeet"):
        modes.choices["score"].add_argument(f"--{name}-sha256", default=None,
                                            required=name in ("paired-input", "reference-parakeet"))
    args = cli.parse_args()
    (stage if args.mode == "stage" else score)(args)
