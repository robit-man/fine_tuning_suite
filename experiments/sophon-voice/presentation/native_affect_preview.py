"""Build a listening preview of the frozen affect captures while scoring runs."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from score_native_delivery import LEVELS, capture_rows


def build(run, fit_path, hold, root):
    files = {"fit": fit_path, "hold": hold, "access": run / "access.json", "registration": run / "registration.json"}
    pins = {name: digest(path) for name, path in files.items()}
    fit = read_pinned(fit_path, pins["fit"])
    plan = read_pinned(hold, pins["hold"])
    registration = read_pinned(files["registration"], pins["registration"])
    access = read_pinned(files["access"], pins["access"])
    condition = fit["best"]["condition_sha256"]
    if (registration["hold_sha256"] != pins["hold"] or access["hold_sha256"] != pins["hold"]
            or access["fit_sha256"] != pins["fit"] or access["condition_sha256"] != condition
            or digest(fit_path.with_name("conditions.safetensors")) != condition
            or set(plan["styles"]) != set(registration["by_style"]) or tuple(plan["levels_percent"]) != LEVELS):
        raise ValueError("The preview must use the selected fit and complete frozen development panel")
    stock, stock_settings, _ = capture_rows(run, registration, "stock", fit["voice_sha256"])
    learned, learned_settings, _ = capture_rows(run, registration, "candidate", fit["voice_sha256"], pins["fit"], condition)
    counts = plan["per_cohort"]
    if (stock_settings != learned_settings or len(stock) != counts["scripts"] * len(plan["styles"])
            or len(learned) != counts["directed_renders"]):
        raise ValueError("The complete matched render inventory is required for preview")
    capture = {**stock, **learned}
    case = plan["cohorts"]["development"][0]
    examples = []
    for style in plan["styles"]:
        tracks = []
        for arm in ("stock", *LEVELS):
            take = capture[style, case["id"], arm]
            path, checksum = take["path"], take["waveform_sha256"]
            if (take["tagged_text"] != case["text"] or digest(path) != checksum
                    or digest(path.with_name(f"{case['id']}-replay.wav")) != checksum):
                raise ValueError("Preview playback must match the registered original and exact replay")
            receipt = path.with_suffix(".json")
            pin = digest(receipt)
            if read_pinned(receipt, pin)["waveform_sha256"] != checksum:
                raise ValueError("A native clip differs from its original capture receipt")
            source = f"{style}_{arm}"
            files[source] = receipt
            pins[source] = pin
            label = "Original Talker" if arm == "stock" else f"Strength {int(arm) / 100:g}"
            tracks.append({"label": label, "path": path.relative_to(root).as_posix(),
                           "sha256": {"source": source, "pointer": "/waveform_sha256"}})
        examples.append({"id": f"{style}-{case['id']}", "reference": case["text"], "tracks": tracks})
    metrics = [{"name": title, "detail": detail, "group": "Frozen component checks",
                "gate": {"operator": operator, "target": threshold, "display": f"{operator} {threshold:g}"}}
               for title, detail, operator, threshold in (
                   ("Ordered strength steps", f"{counts['adjacent_comparisons']} registered comparisons",
                    ">=", plan["minimum_adjacent_strength_order"]),
                   ("Exact neutral controls", f"{counts['exact_zero_pairs']} registered controls", "=", 1),
                   ("Whisper word-error upper bound", "Percentage points at unit strength", "<=", plan["max_word_error_increase_pp"]),
                   ("CTC word-error upper bound", "Percentage points at unit strength", "<=", plan["max_word_error_increase_pp"]))]
    return {"schema": 1, "title": "Phosphor four-direction affect preview",
            "date": datetime.now(timezone.utc).date().isoformat(), "scope": "Frozen original Talker component audio",
            "summary": "The native renders are complete. Independent word and acoustic checks are pending.",
            "arms": {"baseline": "Original Talker", "candidate": "Selected native affect conditions"},
            "setup": [{"label": "Condition digest", "value": condition},
                      {"label": "Measured route", "value": "Original Talker, E2 and HiFT on this workstation to 24 kHz PCM"}],
            "sources": {name: {"label": name.replace("_", " "), "path": path.relative_to(root).as_posix(), "sha256": pins[name]}
                        for name, path in files.items()},
            "metrics": metrics, "audio": {"selection": "First development script at every grade, original PCM level.", "examples": examples},
            "method": ["Compare each captured WAV to its exact replay and original pinned receipt."],
            "qualifications": [{"name": "Development decision", "detail": "Word retention and measured strength ordering are pending."},
                               {"name": "Independent confirmation", "detail": "Reserve, blind listening and physical validation have separate gates."}]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "fit", "hold", "root", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, build(args.run, args.fit, args.hold, args.root))
