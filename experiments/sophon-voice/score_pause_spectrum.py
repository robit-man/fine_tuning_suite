"""Verify whole utterances, gap energy, detector coverage and protected speech on original clocks."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from audit_pause_context import energy, read_clip, regions
from fit_pause_context import evidence, reference, report
from fit_pause_cursor import rows_for
from fit_pause_spectrum import detector, select


def event_levels(frames):
    """Compare the loudest eligible frame per site and total low-band power, including misses."""
    idx = np.flatnonzero(frames["target"])
    if not len(idx):
        return {"quieter_peaks": 0, "louder_peaks": 0, "power_drop_db": None}
    raw = frames["original_low"][idx]
    new = frames["corrected_low"][idx]
    identifiers = np.column_stack((frames["utterance"][idx], frames["sites"][idx]))
    _, groups = np.unique(identifiers, axis=0, return_inverse=True)
    groups = groups.reshape(-1)

    def peaks(values):
        maxima = np.full(int(groups.max()) + 1, -np.inf)
        np.maximum.at(maxima, groups, values)
        return maxima

    drop = peaks(raw) - peaks(new)
    return {
        "quieter_peaks": int((drop >= 3).sum()),
        "louder_peaks": int((drop <= -3).sum()),
        "power_drop_db": float(10 * np.log10(np.sum(10.0 ** (raw / 10)) / np.sum(10.0 ** (new / 10)))),
    }


def quantify(frames, detected, *, broad=False):
    target = frames["target"]
    focus = target & frames["mask"]
    speech = frames["speech"]
    active = speech & (frames["original_speech"] >= -50)
    delta = frames["original_low"] - frames["corrected_low"]
    changes = frames["original_speech"] - frames["corrected_speech"]

    def sites(mask):
        return len(set(zip(frames["utterance"][mask].tolist(), frames["sites"][mask].tolist(), strict=True)))

    def median(values):
        return float(np.median(values)) if len(values) else None

    all_targets = sites(target)
    better = sites(focus & (delta >= 3))
    p99 = float(np.percentile(np.abs(changes[speech]), 99))
    worst = float(changes[active].max())
    changed = median(delta[focus])
    if all_targets != detected["sites"] or sites(focus) != detected["found"] or focus.sum() != detected["correct"]:
        raise ValueError("Missing targets or inconsistent masks")
    checks = {
        **detected["checks"],
        "lower_low_band": changed is not None and changed >= 6,
        "improved_sites": all_targets > 0 and better >= (0.5 if broad else 0.25) * all_targets,
        "speech_p99": p99 <= 1,
        "active_speech": worst <= 6,
    }
    return {
        **event_levels(frames),
        "target_sites": all_targets,
        "improved_sites": better,
        "selected_targets": int(focus.sum()),
        "target_frames": int(target.sum()),
        "speech_frames": int(speech.sum()),
        "active_speech": int(active.sum()),
        "selection_drop_db": changed,
        "selected_after_dbfs": median(frames["corrected_low"][focus]),
        "all_targets_drop_db": median(delta[target]),
        "all_core_drop_db": median(delta[frames["core"]]),
        "core_sites": sites(frames["core"]),
        "core_frames": int(frames["core"].sum()),
        "low_increases_3db": int((frames["core"] & (delta <= -3)).sum()),
        "speech_absolute_p99_db": p99,
        "worst_active_loss_db": worst,
        "active_losses_above_6": int((active & (changes > 6)).sum()),
        "checks": checks,
        "passes": all(checks.values()),
    }


def run(args):
    p = args.root
    plan = read_pinned(p / "pause-plan.json", args.plan_sha256)
    fit = read_pinned(p / "fit/fit.json", args.fit_sha256)
    renders = read_pinned(p / args.split / "renders.json", args.render_sha256)
    if (
        fit["plan_sha256"] != args.plan_sha256
        or renders["plan_sha256"] != args.plan_sha256
        or renders["fit_sha256"] != args.fit_sha256
        or renders["split"] != args.split
        or plan["arms"] != renders["arms"]
        or plan["arms"] != ["stock", "zero", "low", "wide"]
    ):
        raise ValueError("Wrong comparison")
    if args.split == "held":
        earlier = read_pinned(p / "validation-decision.json", renders["validation_sha256"])
        if not earlier["passes"] or earlier["split"] != "validation" or earlier["fit_sha256"] != args.fit_sha256:
            raise ValueError("Missing earlier qualification")
    rows = rows_for(plan, args.split)
    det = detector(p, plan)
    results = []
    batches = []
    for ix, (row, record) in enumerate(zip(renders["rows"], evidence(plan, args.split), strict=True)):
        key = record["id"]
        clip, wave = read_clip(Path(plan["capture"]), record)
        mask = select(clip, rows[key], det)
        if (
            key != row["id"]
            or rows[key]["tagged_text"] != row["text"]
            or row["samples"] != len(wave)
            or set(row["arms"]) != set(plan["arms"])
            or row["stock_sha256"] != record["waveform_sha256"]
            or np.flatnonzero(mask).tolist() != row["selected"]
        ):
            raise ValueError("Changed input, schedule or detector decisions")
        ref = reference(clip, wave)
        _, core, _ = regions(clip["labels"], clip["sites"])
        original = energy(wave)
        batch = {
            **ref,
            "core": core,
            "mask": mask,
            "utterance": np.full(len(mask), ix),
            "original_low": original["low"],
            "original_speech": original["speech_band"],
        }
        details = {}
        for arm, take in row["arms"].items():
            if take["file"] != f"{key}-{arm}.wav" or any(
                take[k] != row["arms"]["stock"][k] or len(take[k]) != 64 for k in ("pitch", "excitation")
            ):
                raise ValueError("Broken voice or source identity")
            audio = pcm16(p / args.split / take["file"], take["sha256"])
            if len(audio) != len(wave) or (
                (arm in ("stock", "zero") or not mask.any())
                and (not np.array_equal(audio, wave) or take["sha256"] != row["stock_sha256"])
            ):
                raise ValueError("Changed control, length or untouched recording")
            if arm in ("stock", "zero"):
                continue
            measured = energy(audio)
            batch[arm + "_low"] = measured["low"]
            batch[arm + "_speech"] = measured["speech_band"]
            active = ref["speech"] & (original["speech_band"] >= -50)
            change = original["speech_band"] - measured["speech_band"]
            diff = original["low"] - measured["low"]
            selected = np.flatnonzero(ref["target"] & mask)
            details[arm] = {
                "changed_samples": int(np.count_nonzero(audio != wave)),
                "target_drop_db": diff[selected].tolist(),
                "worst_active_loss_db": float(change[active].max()),
                "lost_speech_frames": np.flatnonzero(active & (change > 6)).tolist(),
            }
        results.append(
            {"id": key, "selected": row["selected"], "target_positions": selected.tolist(), "arms": details}
        )
        batches.append(batch)
        print(f"{ix + 1}/{len(rows)} {key}", flush=True)
    frames = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    detected = report(frames["mask"], 0.5, frames)
    broad = plan["kind"] == "pause_spectrum_v2"
    if broad:
        if args.split == "validation":
            expected = det.expected["validation"]
            if any(detected[k] != v for k, v in expected.items() if k != "checks"):
                raise ValueError("Different detector evaluation")
        detected["checks"].update(
            coverage=detected["found"] >= 0.5 * detected["sites"] > 0,
            frame_coverage=detected["correct"] >= 0.25 * detected["targets"] > 0,
        )
    arms = {
        arm: quantify(
            {**frames, "corrected_low": frames[arm + "_low"], "corrected_speech": frames[arm + "_speech"]},
            detected,
            broad=broad,
        )
        for arm in plan["channels"]
    }
    result = {
        "plan_sha256": args.plan_sha256,
        "fit_sha256": args.fit_sha256,
        "render_sha256": args.render_sha256,
        "code_sha256": digest(Path(__file__)),
        "split": args.split,
        "controls": len(results),
        "untouched": sum(not r["selected"] for r in results),
        "detection": detected,
        "arms": arms,
        "results": results,
        "passes": arms[plan["primary"]]["passes"],
        "scope": "Acoustic checks only. Recognition, listening and deployment require separate evidence.",
    }
    write_json(p / (args.split + "-decision.json"), result)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--split", required=True, choices=("validation", "held"))
    for k in ("plan", "render", "fit"):
        cli.add_argument("--" + k + "-sha256", required=True)
    run(cli.parse_args())
