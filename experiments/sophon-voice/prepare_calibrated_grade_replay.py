"""Register generated speech and its measured strength order for the next native fit."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from capture_grade_training_replay import ANCHOR_ARMS, GRADES
from compare_native_expression import read_clocks
from score_native_grade_response import blocks
from training_suite.evals.transcription import word_error_counts


def captured(root, cases, pins):
    plan_path = root / "plan.json"
    plan = read_pinned(plan_path, pins["plan_sha256"])
    report = read_pinned(root / "capture-train/summary.json", pins["capture_sha256"])
    source = read_pinned(root / "capture-train/source.json", pins["source_sha256"])
    native = {row["id"]: row for row in report["rows"]}
    expected = {f"{case['id']}-{arm}" for case in cases for arm in plan["arms"]}
    if (plan["cases"] != {"train": [case["id"] for case in cases]} or set(native) != expected
            or len(native) != len(report["rows"]) or report["replay_exact"] != len(native)
            or source["response_split"] != "train" or source["response_plan_sha256"] != pins["plan_sha256"]
            or digest(root / "clock-evidence.sha256") != pins["clock_manifest_sha256"]):
        raise ValueError("Expected the complete training-only native capture")
    exact = set()
    for index, part in enumerate(blocks(cases)):
        subset = {f"{case['id']}-{arm}": native[f"{case['id']}-{arm}"] for case in part for arm in plan["arms"]}
        ctc, whisper = read_clocks(root / f"clock-train/block-{index:02d}", subset)
        for name, take in subset.items():
            if (not take["native_replay_exact"]
                    or not take["waveform_sha256"] == ctc[name]["hash"] == whisper[name]["input_sha256"]):
                raise ValueError("Generated retention evidence requires exact native replay and both pinned clocks")
            if all(word_error_counts(take["tagged_text"], hypothesis)[0] == 0
                   for hypothesis in (ctc[name]["decoded"], whisper[name]["transcript"])):
                exact.add(name)
    return native, exact, source


def run(args):
    sealed = read_pinned(args.anchor / "fit-1/training-decision.json", args.decision_sha256)
    fit = read_pinned(args.anchor / "fit-1/summary.json", args.fit_sha256)
    weights = args.anchor / "fit-1/conditions.safetensors"
    if fit["decision_sha256"] != args.decision_sha256 or fit["conditions_sha256"] != digest(weights):
        raise ValueError("Anchor speech and the selected checkpoint must share the same training decision")
    manifest = read_pinned(args.registration, args.registration_sha256)
    cases = [row for row in manifest["rows"] if row["split"] == "train"]
    protected = {row["id"] for row in manifest["rows"] if row["split"] != "train"}
    if protected != set(fit["protected_held_scripts"]):
        raise ValueError("Protected scripts changed")
    selected = sealed["selected"]
    anchors = {row["id"]: row for row in selected["rows"]}
    if set(anchors) != {case["id"] for case in cases} or len(anchors) != len(selected["rows"]):
        raise ValueError("Measured strength targets must cover precisely the original fitting split")

    old, old_exact, old_source = captured(args.archive, cases, sealed["archives"]["original"])
    new, new_exact, new_source = captured(args.anchor, cases, sealed["input_evidence"])
    if (old_source["reference_conditions_sha256"] != new_source["reference_conditions_sha256"]
            or new_source["current_conditions_sha256"] != fit["initial_conditions_sha256"]
            or any(old_source[key] != new_source[key] for key in ("seed", "voice_sha256", "audit_sha256", "punctuation_fit_sha256"))):
        raise ValueError("Retention takes must use the original voice and generation settings")

    candidates = defaultdict(list)
    records = []
    for case in cases:
        script = case["id"]
        measured = anchors[script]
        if measured["style"] != case["style"]:
            raise ValueError("A measured trajectory changed cue direction")
        records.append({"script": script, "style": case["style"], "projection": measured["strong_target_projection"]})
        for grade, choice in zip(GRADES, fit["choices"], strict=True):
            take_id = f"{script}-{choice}"
            folder, native, clean = (args.anchor, new, new_exact) if choice in ANCHOR_ARMS else (args.archive, old, old_exact)
            take = native[take_id]
            stock = old[f"{script}-stock"]
            if take["tagged_text"] != case["text"] or stock["tagged_text"] != case["text"]:
                raise ValueError("The lexical replay changed the registered fitting text")
            if take_id in clean:
                candidates[case["style"], grade].append({"id": take_id, "style": case["style"], "grade": grade,
                                                        "source": str(folder / "capture-train"), "take": take, "stock": stock})

    replay = []
    for group in sorted(candidates):
        order = sorted(candidates[group], key=lambda item: sha256(f"grade-replay-v1:{item['id']}".encode()).digest())
        replay.extend(order[:3])
    if not replay:
        raise ValueError("No generated rehearsals passed both word checks")
    write_json(args.out, {
        "scope": "Fitting-only empirical projections and word-exact generated speech from the selected strength checkpoint.",
        "registration_sha256": args.registration_sha256, "checkpoint_sha256": fit["conditions_sha256"],
        "checkpoint_summary_sha256": args.fit_sha256, "decision_sha256": args.decision_sha256,
        "archive_capture": str(args.archive / "capture-train"), "rows": records, "rehearsal": replay,
        "voice_sha256": new_source["voice_sha256"], "punctuation_fit_sha256": new_source["punctuation_fit_sha256"],
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("anchor", "archive", "registration", "out"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    for field in ("decision-sha256", "fit-sha256", "registration-sha256"):
        parser.add_argument(f"--{field}", required=True)
    run(parser.parse_args())
