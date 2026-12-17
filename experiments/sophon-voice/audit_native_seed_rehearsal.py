"""Register original Talker repeats and audit independently verified speech targets."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words, write_json
from compare_native_expression import verified_word_clocks, word_catalog
from score_native_audibility import evaluate


def load(path):
    return read_pinned(path, digest(path))


def register(out, partitions, archives, seed, repeats):
    """Freeze every archived script and seed before native generation begins."""
    assignment = {}
    for row in load(partitions)["rows"]:
        key = tuple(words(row["text"]))
        if assignment.setdefault(key, row["partition"]) != row["partition"]:
            raise ValueError("An identical script crosses fitting and held partitions")
    archive_pins, rows, panel = {}, [], []
    for index, archive in enumerate(archives):
        clock = archive / "clock"
        capture = archive / "capture"
        catalog = word_catalog(clock)
        verified_word_clocks(clock, catalog)
        recorded = load(capture / "summary.json")
        if recorded["completed"] != recorded["replay_exact"] or recorded["completed"] != len(catalog):
            raise ValueError("Original native capture is incomplete")
        archive_pins[str(index)] = {
            "root": str(archive.resolve()),
            "clock_sha256": digest(clock / "clock-evidence.sha256"),
            "capture_sha256": digest(capture / "summary.json"),
        }
        for case in recorded["rows"]:
            identifier = case["id"]
            original = catalog[identifier]
            text = original["text"]
            if original["waveform_sha256"] != case["waveform_sha256"] or text != case["tagged_text"]:
                raise ValueError("Original capture and independent word catalog disagree")
            partition = assignment.get(tuple(words(text)), "diagnostic-only")
            family = sha256(" ".join(words(text)).encode()).hexdigest()
            for repeat in range(1, repeats + 1):
                name = f"seed-{repeat}-{index}-{identifier}"
                rows.append({"id": name, "source_id": identifier, "archive": str(index),
                             "source_sha256": case["waveform_sha256"], "text": text,
                             "family": family, "partition": partition,
                             "repeat": repeat, "seed": seed + len(panel)})
                panel.append([name, case["language"], text])
    write_json(out / "native-panel.json", panel)
    write_json(out / "registration.json", {
        "scope": "Fresh original Talker realizations per archived script; unassigned families are diagnostic only.",
        "seed": seed, "repeats": repeats, "partition_sha256": digest(partitions),
        "panel_sha256": digest(out / "native-panel.json"), "archives": archive_pins,
        "rows": rows, "summary": dict(Counter(row["partition"] for row in rows)),
    })


def prepare(out):
    registered = load(out / "registration.json")
    capture = out / "capture"
    source = load(capture / "source.json")
    summary = load(capture / "summary.json")
    captured = {row["id"]: row for row in summary["rows"]}
    if (source["seed"] != registered["seed"] or source["panel_sha256"] != registered["panel_sha256"]
            or source["arm"] != "stock" or len(captured) != len(registered["rows"])
            or summary["completed"] != summary["replay_exact"]):
        raise ValueError("Native repeats do not match the frozen original Talker plan")
    clock = out / "clock"
    (clock / "audio").mkdir(parents=True, mode=0o700)
    catalog, review, mappings = [], [], {}
    known = {}
    for key, item in registered["archives"].items():
        source_clock = Path(item["root"]) / "clock"
        if digest(source_clock / "clock-evidence.sha256") != item["clock_sha256"]:
            raise ValueError("Archived word clocks changed")
        source_catalog = word_catalog(source_clock)
        verified_word_clocks(source_clock, source_catalog)
        for name, item in source_catalog.items():
            known[(item["waveform_sha256"], item["text"])] = {"archive": key, "id": name}
    for case in registered["rows"]:
        row = captured[case["id"]]
        name = f'{case["id"]}.wav'
        path = capture / name
        if (row["tagged_text"] != case["text"] or not row["native_replay_exact"]
                or digest(path) != row["waveform_sha256"]):
            raise ValueError(f"Changed native repeat {name}")
        signature = (row["waveform_sha256"], case["text"])
        if signature in known:
            mappings[case["id"]] = known[signature]
            continue
        mappings[case["id"]] = known[signature] = {"archive": "new", "id": case["id"]}
        relative = Path("audio") / name
        (clock / relative).hardlink_to(path)
        catalog.append({"id": case["id"], "text": case["text"], "file": str(relative),
                        "sample_rate_hz": 24000, "samples": row["replay_samples"],
                        "waveform_sha256": row["waveform_sha256"], "max_arrival_gap_ms": None,
                        "language": row["language"]})
        review.append({"parent": case["id"], "speaker": "default-clone", "review_stratum": case["partition"],
                       "annotation": case["text"],
                       "playback": {"file": str(relative), "sha256": row["waveform_sha256"]}})
    write_json(clock / "ctc-input.json", {"review": review})
    write_json(clock / "whisper-input.json", {"cases": catalog})
    write_json(clock / "reuse.json", {"registration_sha256": digest(out / "registration.json"),
               "capture_sha256": digest(capture / "summary.json"), "new_unique_wavs": len(catalog),
               "attempted": len(mappings), "mappings": mappings})


def score(out):
    registered = load(out / "registration.json")
    reuse = load(out / "clock/reuse.json")
    if (reuse["registration_sha256"] != digest(out / "registration.json")
            or reuse["capture_sha256"] != digest(out / "capture/summary.json")):
        raise ValueError("Changed recognition reuse plan")
    audio = evaluate(out / "clock") if reuse["new_unique_wavs"] else {"rows": [], "summary": {"recordings": 0}}
    current = {row["id"]: row for row in audio["rows"]}
    baselines = {}
    for key, item in registered["archives"].items():
        root = Path(item["root"])
        if (digest(root / "clock/clock-evidence.sha256") != item["clock_sha256"]
                or digest(root / "capture/summary.json") != item["capture_sha256"]):
            raise ValueError("Archived baseline evidence changed")
        baselines[key] = {row["id"]: row for row in evaluate(root / "clock")["rows"]}
    rows, groups = [], defaultdict(list)
    for case in registered["rows"]:
        base = baselines[case["archive"]][case["source_id"]]
        reference = reuse["mappings"][case["id"]]
        take = (current if reference["archive"] == "new" else baselines[reference["archive"]])[reference["id"]]
        captured = load(out / "capture" / f'{case["id"]}.json')
        if (base["sha256"] != case["source_sha256"] or base["text"] != take["text"]
                or captured["waveform_sha256"] != take["sha256"]):
            raise ValueError("Changed baseline for repeat comparison")
        clean = (take["both_transcripts_exact"] and take["timed_words"] == take["expected_word_count"]
                 and take["full_scale_samples"] == 0 and take["oversampled_peak_dbfs"] <= 0)
        row = {**case, "baseline": base, "repeat_measurements": take,
               "clock_reference": reference, "byte_identical_to_baseline": base["sha256"] == take["sha256"],
               "clean_word_and_peak_target": clean,
               "baseline_word_miss": not base["both_transcripts_exact"] or not base["final_word_supported"]}
        rows.append(row)
        groups[case["partition"], case["repeat"]].append(row)
    results = {}
    for (partition, repeat), cohort in sorted(groups.items()):
        results.setdefault(partition, {})[str(repeat)] = {
            "attempted": len(cohort),
            "byte_identical_to_baseline": sum(row["byte_identical_to_baseline"] for row in cohort),
            "exact_both": sum(row["repeat_measurements"]["both_transcripts_exact"] for row in cohort),
            "final_supported": sum(row["repeat_measurements"]["final_word_supported"] for row in cohort),
            "baseline_final_supported": sum(row["baseline"]["final_word_supported"] for row in cohort),
            "baseline_exact_both": sum(row["baseline"]["both_transcripts_exact"] for row in cohort),
            "clean_targets": sum(row["clean_word_and_peak_target"] for row in cohort),
            "clean_on_baseline_miss": sum(row["clean_word_and_peak_target"] and row["baseline_word_miss"] for row in cohort),
        }
    write_json(out / "absolute-audibility.json", audio)
    write_json(out / "decision.json", {"scope": "Unselected repeated original-level speech; all seeds and partitions reported."
               " Fitting-only clean examples are candidates for native rehearsal, subject to speaker qualification.",
               "registration_sha256": digest(out / "registration.json"), "clock_reuse_sha256": digest(out / "clock/reuse.json"),
               "summary": results,
               "rows": rows})
    clean = [row for row in rows if row["partition"] == "fit" and row["clean_word_and_peak_target"]]
    write_json(out / "fitting-candidates.json", {"scope": "Candidate training pool only, prior to independent identity and acoustic checks.",
               "decision_sha256": digest(out / "decision.json"), "rows": clean})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "prepare", "score"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partitions", type=Path)
    parser.add_argument("--archive", type=Path, action="append")
    parser.add_argument("--seed", type=int, default=2026121702)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.phase == "register":
        if not args.partitions or not args.archive or args.repeats < 1 or args.seed < 0:
            parser.error("Register needs partitions, original archives and positive repeat count")
        register(args.out, args.partitions, args.archive, args.seed, args.repeats)
    elif args.phase == "prepare":
        prepare(args.out)
    else:
        score(args.out)
