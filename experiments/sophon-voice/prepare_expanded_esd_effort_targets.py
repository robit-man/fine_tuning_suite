"""Measure the expanded word-admitted ESD fitting targets on original audio."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
from statistics import median
import subprocess

import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_waveform_vocal_effort import FEATURES, decode, features


def sealed(root, name, expected=None):
    path = root / name
    if expected is not None and digest(path) != expected:
        raise ValueError(f"Changed source seal: {name}")
    subprocess.run(["sha256sum", "--strict", "--status", "-c", str(path)], check=True)
    return {Path(file).resolve(): pin for pin, file in
            (row.split("  ", 1) for row in path.read_text().splitlines())}


def read_source(root, source_pin):
    pins = sealed(root, "evidence.sha256", source_pin)
    capture = sealed(root, "capture.sha256")
    registration_pins = sealed(root, "registration.sha256")
    registration_path, audio_path = root / "registration.json", root / "audio.json"
    registration = read_pinned(registration_path, registration_pins[registration_path])
    audio = read_pinned(audio_path, capture[audio_path])
    screen_path = root / "four-affect-targets.json"
    screen = read_pinned(screen_path, pins[screen_path])
    if (screen["registration_sha256"] != audio["input_registration_sha256"]
            or screen["registration_sha256"] != registration_pins[registration_path]
            or screen["capture_sha256"] != capture[audio_path]
            or screen["ctc_sha256"] != pins[root / "ctc/summary.json"]
            or screen["whisper_sha256"] != pins[root / "whisper.json"]):
        raise ValueError("Exact-word source admission must bind the expanded fitting capture")
    cases = {case["id"]: case for case in registration["cases"]}
    if (any(case["split"] != "train" for case in cases.values()) or not registration["mixed_role_row_groups_excluded"]
            or registration["held_audio_accessed"] is not False):
        raise ValueError("The new effort targets require only the registered fitting readers")
    takes = {(row["case"], row["style"]): row for row in audio["audio"]}
    return screen, cases, takes


@torch.no_grad()
def prepare(run, plan_pin, expanded, source_pin, out):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Expanded source targets require explicit CPU scope")
    torch.set_num_threads(1)
    plan = read_pinned(run / "plan/search.json", plan_pin)
    if plan.get("phase") is not None:
        raise ValueError("Use the original fitting plan")
    cal_asset = plan["inputs"]["calibration"]
    cal = read_pinned(Path(cal_asset["path"]), cal_asset["sha256"])
    if cal["features"] != list(FEATURES) or not cal["accepted_for_native_gradient_preflight"]:
        raise ValueError("The native waveform effort calibration must be the qualified original readout")
    target_asset = plan["inputs"]["targets"]
    previous = read_pinned(Path(target_asset["path"]), target_asset["sha256"])
    baseline = [row for row in previous["rows"] if row["split"] == "train"]
    if ({row["case"] for row in baseline} != {row["id"] for row in plan["cases"]}
            or previous["calibration_sha256"] != cal_asset["sha256"]):
        raise ValueError("The existing targets must be the complete original fitting subset")
    screen, cases, takes = read_source(expanded, source_pin)
    protected = {row["script_sha256"] for row in baseline}
    readers = {row["actor"] for row in baseline}
    if (protected & {case["script_sha256"] for case in cases.values()}
            or not {case["speaker"] for case in cases.values()} <= readers):
        raise ValueError("The new targets must use fresh scripts from the existing fitting readers")

    scores, measured = {}, []
    coefficients = torch.tensor(cal["coefficients"], dtype=torch.float64)
    for row in screen["rows"]:
        if not row["admitted_twin_clock"]:
            continue
        name, style = row["case"], row["direction"]
        case = cases[name]
        admitted = {"ctc_exact": True, "whisper_exact": True}
        if (row["reader"] != case["speaker"] or row["script_sha256"] != case["script_sha256"]
                or style not in plan["styles"] or row["neutral_words"] != admitted or row["directed_words"] != admitted):
            raise ValueError(f"Changed word or speaker admission for {name}/{style}")
        source = {}
        for arm in ("neutral", style):
            take = takes[name, arm]
            path = (expanded / take["file"]).resolve(strict=True)
            if not path.is_relative_to((expanded / "pcm").resolve()) or take["script_sha256"] != case["script_sha256"]:
                raise ValueError(f"Changed fitting recording for {name}/{arm}")
            if path not in scores:
                raw = path.read_bytes()
                if sha256(raw).hexdigest() != take["sha256"]:
                    raise ValueError(f"Changed original-level fitting PCM: {path}")
                scores[path] = float(features(decode(raw)) @ coefficients)
            source[arm] = {"file": str(path), "sha256": take["sha256"]}
        delta = scores[Path(source[style]["file"])] - scores[Path(source["neutral"]["file"])]
        measured.append({"case": f"{name}-{style}", "split": "train", "style": style, "actor": case["speaker"],
                         "script_sha256": case["script_sha256"], "native_reference": name,
                         "source": source, "waveform_effort_delta_db": delta})
    if len(measured) != screen["summary"]["admitted_pairs"] or len({row["case"] for row in measured}) != len(measured):
        raise ValueError("The calibrated measurements must retain every admitted new source pair")
    stats = {}
    for style in plan["styles"]:
        earlier = [row["waveform_effort_delta_db"] for row in baseline if row["style"] == style]
        fresh = [row["waveform_effort_delta_db"] for row in measured if row["style"] == style]
        stats[style] = {"previous_pairs": len(earlier), "new_pairs": len(fresh),
                        "previous_median_db": median(earlier), "new_median_db": median(fresh) if fresh else None}
    write_json(out, {
        "scope": "Original word-admitted fitting audio only. Prospective native reference IDs require a fresh Talker capture.",
        "source_fitting_plan_sha256": plan_pin, "source_screen_evidence_sha256": source_pin,
        "calibration_sha256": cal_asset["sha256"], "previous_targets_sha256": target_asset["sha256"],
        "optimizer_registration_sha256": digest(expanded / "optimizer-registration.json"),
        "held_audio_accessed": False, "by_style": stats, "rows": [*baseline, *measured],
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("run", "expanded", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--fit-plan-sha256", required=True)
    parser.add_argument("--source-evidence-sha256", required=True)
    args = parser.parse_args()
    prepare(args.run.resolve(), args.fit_plan_sha256, args.expanded.resolve(), args.source_evidence_sha256, args.out)
