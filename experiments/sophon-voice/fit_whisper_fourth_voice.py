"""Compare the frozen three-voice calibration with an expanded fitting inventory."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from compare_whisper_guard_history import measure
from fit_whisper_voicing_continuity import counts, samples


def pin(path):
    return {"path": str(path), "sha256": digest(path)}


def summary(omitted):
    return {
        "worst_voiced_recall": min(row["voiced_recall"] for row in omitted.values()),
        "worst_unvoiced_protection": min(row["unvoiced_protection"] for row in omitted.values()),
        "stable_guard_change_rate": sum(row["guard_changes"] for row in omitted.values())
        / sum(row["stable_label_pairs"] for row in omitted.values()),
    }


def fit(args):
    original = read_pinned(args.registration, args.registration_sha256)
    anchor = read_pinned(args.envelope, args.envelope_sha256)
    added = read_pinned(args.capture_registration, args.capture_registration_sha256)
    if anchor["registration_sha256"] != args.registration_sha256 or len(original["conditioning_banks"]) != 3:
        raise ValueError("Use the sealed original three-voice calibration")
    capture = args.capture_registration.parent
    stock = pin(capture / "render/summary.json")
    mels = pin(capture / "mels/summary.json")
    source_pin = digest(capture / "render/source.json")
    reserved = {*original["reserved_voices"], *(row["voice_sha256"] for row in original["conditioning_banks"])}
    if added["voice_sha256"] in reserved:
        raise ValueError("The additional native bank must be voice-disjoint")
    voice = args.voice_name
    if voice in {row["name"] for row in original["conditioning_banks"]}:
        raise ValueError("The fourth fitting bank needs a distinct name")
    inventory = {**original, "conditioning_banks": [*original["conditioning_banks"], {
        "name": voice, "voice_sha256": added["voice_sha256"], "stock": stock, "mels": mels,
        "stock_source_sha256": source_pin,
    }]}
    write_json(args.out.with_name("registration-expanded.json"), inventory)
    all_frames = samples(inventory, anchor)
    frames = all_frames.subset(all_frames.eligible)
    added_mask = frames.voices == voice
    prior = frames.subset(~added_mask)
    baseline = measure(prior.features, prior.truth, prior.scripts, prior.voices, prior.steady)
    anchored = anchor["results"][str(anchor["selected_time_ms"])]
    if len(prior.truth) != anchor["frames"] or baseline != anchored:
        raise ValueError("The three-voice control must reproduce without the added fitting speech")
    weights = baseline["gate"]
    new_voice = frames.subset(added_mask)
    scores = (np.einsum("fi,i->f", new_voice.features, weights["coef"], dtype=np.float64) + weights["intercept"])
    # Preserve the first-frame boundary before applying the prior guard on a genuinely novel voice.
    new_voice_counts = counts(new_voice, scores >= weights["threshold"])
    expanded = measure(frames.features, frames.truth, frames.scripts, frames.voices, frames.steady)
    if expanded["omitted"][voice] != new_voice_counts:
        raise ValueError("The added voice affected the model for its own omitted-voice fold")
    previous = {**baseline["omitted"], voice: new_voice_counts}
    before, after = summary(previous), summary(expanded["omitted"])
    qualifies = (after["worst_voiced_recall"] >= before["worst_voiced_recall"]
                 and after["worst_unvoiced_protection"] >= before["worst_unvoiced_protection"]
                 and after["stable_guard_change_rate"] < before["stable_guard_change_rate"])
    write_json(args.out, {
        "scope": "Same matched fitting scripts, reserve voices unchanged. Compare omitted conditioning voices on the same four-bank denominator.",
        "selection": "Preserve the weakest omitted-voice recall and protection and reduce stable-span guard changes.",
        "input_pins": {name: getattr(args, f"{name}_sha256") for name in ("registration", "envelope", "capture_registration")},
        "expanded_registration_sha256": digest(args.out.with_name("registration-expanded.json")),
        "prior_frames": len(prior.truth), "total_frames": len(frames.truth),
        "control": {**before, "omitted": previous}, "expanded": expanded,
        "qualifies": qualifies, "selected_parameters": expanded["gate"] if qualifies else None,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("registration", "envelope", "capture-registration"):
        cli.add_argument(f"--{name}", type=Path, required=True)
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--voice-name", required=True)
    cli.add_argument("--out", type=Path, required=True)
    fit(cli.parse_args())
