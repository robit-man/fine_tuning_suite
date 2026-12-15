"""Measure exact-input word score reuse without changing a fitting decision."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from audit_opening_breath import digest, read_pinned, write_json
from reuse_native_word_clocks import CLOCKS, inputs, inventory


CATALOGS = {"ctc": "ctc-input.json", "whisper": "whisper-catalog.json"}
SCORES = {"ctc": "ctc/summary.json", "whisper": "whisper.json"}
CONFIG = {"ctc": (*CLOCKS["ctc"]["config"], "scope", "frame_s"),
          "whisper": (*CLOCKS["whisper"]["config"], "scope")}


def verify_seal(seal, pin):
    if digest(seal) != pin:
        raise ValueError(f"Changed evidence seal: {seal}")
    subprocess.run(["sha256sum", "--strict", "--status", "-c", str(seal)], check=True)
    return {Path(path).resolve(): checksum for checksum, path in
            (line.split("  ", 1) for line in seal.read_text().splitlines())}


def read_panel(run, acoustic_pin):
    root = run / "plan"
    acoustic = read_pinned(root / "acoustic.json", acoustic_pin)
    plan = read_pinned(root / "search.json", acoustic["search_sha256"])
    if (plan.get("phase") is not None or plan["optimizer_validation_audio_opened"] is not False
            or acoustic["cases"] != len(plan["cases"]) or acoustic["recordings"] != len(plan["trials"])):
        raise ValueError("Word input comparison requires the complete fitting cohort")
    read_pinned(root / "render/summary.json", acoustic["render_sha256"])
    catalogs = {
        name: inventory(read_pinned(root / CATALOGS[name], acoustic["word_inputs"][name])[clock["list"]], clock["id"])
        for name, clock in CLOCKS.items()
    }
    if (catalogs["ctc"].keys() != catalogs["whisper"].keys()
            or len(catalogs["ctc"]) != acoustic["candidate_clips_to_transcribe"]):
        raise ValueError("Both word clocks must cover the full registered shortlist")
    return root, plan, acoustic, catalogs


def fitting_receipts(run, evidence_pin):
    pins = verify_seal(run / "fitting-evidence.sha256", evidence_pin)
    root = run / "plan"
    acoustic_pin = pins[root / "acoustic.json"]
    decision = read_pinned(root / "fitting-decision.json", pins[root / "fitting-decision.json"])
    root, plan, acoustic, catalogs = read_panel(run, acoustic_pin)
    if decision["acoustic_sha256"] != acoustic_pin or decision["search_sha256"] != acoustic["search_sha256"]:
        raise ValueError("The score decision does not bind the registered acoustic shortlist")
    results = {}
    for name, clock in CLOCKS.items():
        catalog_path = root / CATALOGS[name]
        receipt_path = root / SCORES[name]
        catalog_pin = pins[catalog_path]
        receipt_pin = pins[receipt_path]
        if catalog_pin != acoustic["word_inputs"][name] or receipt_pin != decision["word_receipts"][name]:
            raise ValueError(f"The scored decision must seal the {name} catalog and receipt")
        receipt = read_pinned(receipt_path, receipt_pin)
        rows = inventory(receipt["rows"], clock["id"])
        if receipt[clock["pin"]] != catalog_pin or rows.keys() != catalogs[name].keys() or receipt["device"] != "cpu":
            raise ValueError(f"The {name} result did not cover its complete CPU word catalog")
        for take, row in catalogs[name].items():
            checksum = row["playback"]["sha256"] if name == "ctc" else row["waveform_sha256"]
            if rows[take][clock["wav"]] != checksum:
                raise ValueError(f"Scored {name} audio differs from its registered input for {take}")
        results[name] = (receipt, rows)
    return (root, plan, acoustic, catalogs), results


def native_key(root, plan, catalogs, take):
    fields = {}
    for name, clock in CLOCKS.items():
        row, checksum = inputs(catalogs[name][take], name, root)
        fields[name] = {key: value for key, value in row.items() if key != clock["id"]}
        fields[name]["audio_sha256"] = checksum
    if fields["ctc"]["audio_sha256"] != fields["whisper"]["audio_sha256"]:
        raise ValueError("CTC and Whisper scoring inputs refer to different original audio")
    fields["registered_script"] = plan["trials"][take]["source_case"]
    return sha256(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def signatures(panel):
    root, plan, _, catalogs = panel
    return {take: native_key(root, plan, catalogs, take) for take in catalogs["ctc"]}


def cohort(plan):
    fields = ("id", "style", "actor", "script_sha256", "target_effort_delta_db")
    return sorted(tuple(case[key] for key in fields) for case in plan["cases"])


def match(target, reference, reference_evidence, acoustic_pin, actual_evidence=None):
    if target == reference:
        raise ValueError("Word input comparison requires two different fitting reviews")
    prior, prior_results = fitting_receipts(reference, reference_evidence)
    current = read_panel(target, acoustic_pin)
    if prior[1]["inputs"] != current[1]["inputs"] or cohort(prior[1]) != cohort(current[1]):
        raise ValueError("Compare only reviews of the same fitting cohort, original voice and guarded condition")
    previous = {}
    for take, signature in signatures(prior).items():
        previous.setdefault(signature, []).append(take)
    rows = [{"target": take, "input_sha256": key, "reference": previous[key][0]}
            for take, key in signatures(current).items() if len(previous.get(key, ())) == 1]
    report = {
        "scope": "Fitting-only exact word input comparison. Does not change training gates.",
        "reference_fitting_evidence_sha256": reference_evidence, "target_acoustic_sha256": acoustic_pin,
        "target_word_clips": current[2]["candidate_clips_to_transcribe"], "exact_matches": rows,
        "unmatched_word_clips": current[2]["candidate_clips_to_transcribe"] - len(rows),
    }
    if actual_evidence:
        actual, actual_results = fitting_receipts(target, actual_evidence)
        if actual[2] != current[2]:
            raise ValueError("The scored target does not bind the acoustically registered input panel")
        if any(prior_results[name][0][key] != actual_results[name][0][key]
               for name, fields in CONFIG.items() for key in fields):
            raise ValueError("The two completed word clocks used different scoring settings")
        for row in rows:
            row["scores_equal"] = all(
                recognition_output(prior_results[name][1][row["reference"]], name)
                == recognition_output(actual_results[name][1][row["target"]], name)
                for name in CLOCKS
            )
        report.update(target_fitting_evidence_sha256=actual_evidence,
                      scores_equal=sum(row["scores_equal"] for row in rows),
                      scores_differ=sum(not row["scores_equal"] for row in rows))
    return report


def recognition_output(row, name):
    return {key: value for key, value in row.items() if key not in (CLOCKS[name]["id"], "file")}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("target", "reference", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--reference-evidence-sha256", required=True)
    parser.add_argument("--target-acoustic-sha256", required=True)
    parser.add_argument("--target-evidence-sha256")
    args = parser.parse_args()
    result = match(args.target.resolve(), args.reference.resolve(), args.reference_evidence_sha256,
                   args.target_acoustic_sha256, args.target_evidence_sha256)
    write_json(args.out, result)
    print(f"Exact paired inputs: {len(result['exact_matches'])}/{result['target_word_clips']}")
