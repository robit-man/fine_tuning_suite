"""Reuse a sealed waveform rejection for a byte-identical fitting proposal."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess

from audit_opening_breath import digest, read_pinned, write_json
from prepare_joint_native_effort_validation import read_review


LINEAGE_FIELDS = {"batch_fit_sha256", "batch_plan_sha256"}
PANEL_FILES = {
    "panel.json": "panel_sha256",
    "proposals.safetensors": "proposals_sha256",
    "vectors.safetensors": "vectors_sha256",
}
RUNTIME_FILES = {
    "native-entry.py", "search_native_effort.py", "latent_targets.py",
    "score_native_effort_search.py", "native_affect_scoring_assets.sh",
}


def verify_manifest(path):
    subprocess.run(["sha256sum", "--strict", "--status", "-c", str(path)], check=True)


def renderer_and_scorer(root):
    pins = {}
    for filename in ("execution-plan.sha256", "score-plan.sha256"):
        evidence = root / filename
        verify_manifest(evidence)
        for row in evidence.read_text().splitlines():
            pin, path = row.split("  ", 1)
            key = Path(path).name
            if key in RUNTIME_FILES:
                if key in pins and pins[key] != pin:
                    raise ValueError(f"Conflicting runtime seals for {key}")
                pins[key] = pin
    if pins.keys() != RUNTIME_FILES:
        raise ValueError("The renderer and both scoring stages require complete source seals")
    return pins


def frozen_inputs(plan):
    return {name: value for name, value in plan.items() if name not in LINEAGE_FIELDS}


def certify(archive, repeat, archive_fit, repeat_fit, archive_pin, repeat_pin):
    previous = read_review(archive, archive_pin)
    if previous.changed or not previous.plan.get("declared_changed_styles"):
        raise ValueError("Equivalent review reuse requires a completed waveform rejection")
    verify_manifest(archive / "render-evidence.sha256")
    current = read_pinned(repeat / "plan/search.json", repeat_pin)
    if frozen_inputs(previous.plan) != frozen_inputs(current):
        raise ValueError("The repeated waveform panel or its evaluation inputs differ")
    runtime = renderer_and_scorer(archive)
    if runtime != renderer_and_scorer(repeat):
        raise ValueError("The repeated renderer or word scoring code differs")
    fit_digests = []
    for folder, plan in ((archive_fit, previous.plan), (repeat_fit, current)):
        verify_manifest(folder / "fitting-evidence.sha256")
        summary = read_pinned(folder / "fit/summary.json", plan["batch_fit_sha256"])
        condition = digest(folder / "fit/conditions.safetensors")
        if (condition != summary["best"]["condition_sha256"]
                or summary["best"]["styles"] != plan["declared_changed_styles"]
                or summary["optimizer_validation_audio_opened"] is not False
                or summary["contract"]["plan_sha256"] != plan["batch_plan_sha256"]):
            raise ValueError("The fitting checkpoint differs from its registered waveform candidate")
        fit_digests.append(condition)
    if len(set(fit_digests)) != 1:
        raise ValueError("The repeated fitted condition bytes differ")
    for filename, field in PANEL_FILES.items():
        if any(digest(folder / "plan" / filename) != current[field] for folder in (archive, repeat)):
            raise ValueError(f"Frozen waveform panel file changed: {filename}")
    return {
        "scope": "Equivalent fitting waveform rejection",
        "repeat_search_sha256": repeat_pin,
        "original_search_sha256": previous.search_pin,
        "original_fitting_evidence_sha256": archive_pin,
        "original_decision_sha256": previous.decision_pin,
        "condition_sha256": fit_digests[0],
        "runtime_sha256": runtime,
        "original_review": str(archive),
        "fitting_pairs": len(current["cases"]),
        "waveforms": len(current["trials"]),
        "updated_styles": [],
        "optimizer_validation_audio_opened": False,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("archive", "repeat", "archive-fit", "repeat-fit", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--archive-evidence-sha256", required=True)
    parser.add_argument("--repeat-plan-sha256", required=True)
    args = parser.parse_args()
    result = certify(
        args.archive.resolve(), args.repeat.resolve(), args.archive_fit.resolve(), args.repeat_fit.resolve(),
        args.archive_evidence_sha256, args.repeat_plan_sha256,
    )
    write_json(args.out, result)
    print(f"Verified the same rejected condition across {result['fitting_pairs']} fitting pairs and {result['waveforms']} waveforms.")
