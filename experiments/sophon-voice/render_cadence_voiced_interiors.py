"""Retiming experiment that edits only sustained periodic regions of original Talker PCM."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np
from scipy.signal import correlate, find_peaks

from audit_opening_breath import digest, read_pinned, write_json
from fit_emitted_pause_boundary import HOP, RATE, RMS_LIMIT_DB, read_pcm
from fit_native_cadence_mask import classify
from render_native_cadence_pcm_reference import HOP as MEL_HOP, retime_pcm
from training_suite.training.sophon_voice.latent_targets import _wav


LAGS = np.arange(RATE // 500, RATE // 65 + 1)
CONTEXT = 2 * HOP
PERIODICITY = .80
GUARD = 2 * HOP
MIN_REGION = 4 * HOP
MAX_EXTRA = .5
GRADED = ("50", "100", "150")


def voiced_interiors(pcm):
    """Find sustained periodic regions, trimming band onsets and endings before edits."""
    samples = pcm.astype(np.float64) / 32768.
    periodic = np.zeros(len(pcm) // HOP, dtype=bool)
    # A first difference reduces slow envelope correlation in aperiodic speech and breaths.
    difference = np.diff(samples, prepend=samples[0])
    for index in range(len(periodic)):
        start, end = index * HOP, (index + 1) * HOP
        if end + HOP > len(pcm) or start < LAGS[-1] + HOP:
            continue
        if np.mean(samples[start:end] ** 2) <= 10. ** (RMS_LIMIT_DB / 10.):
            continue
        center = start - HOP // 2
        anchor = difference[center:center + CONTEXT]
        earlier = difference[center - LAGS[-1]:center - LAGS[0] + CONTEXT]
        power = np.r_[0., np.cumsum(earlier ** 2)]
        denom = np.sqrt(np.maximum(power[CONTEXT:] - power[:-CONTEXT], 0.) * (anchor @ anchor))
        corr = correlate(earlier, anchor, mode="valid", method="direct")
        normalized = np.divide(corr, denom, out=np.zeros_like(corr), where=denom > 0.)
        periodic[index] = len(find_peaks(normalized, height=PERIODICITY)[0]) > 0
    edges = np.flatnonzero(np.diff(np.r_[False, periodic, False])) * HOP
    return [(left + GUARD, right - GUARD) for left, right in edges.reshape(-1, 2)
            if right - left >= MIN_REGION + 2 * GUARD]


def distribute(regions, weights, requested):
    """Apportion the registered time budget with a hard local expansion cap."""
    cap = np.array([int((right - left) * MAX_EXTRA) for left, right in regions], dtype=int)
    dosage = np.array([np.mean(weights[left:right]) * (right - left) for left, right in regions])
    eligible = dosage > 0.
    cap[~eligible] = 0
    total = min(requested, int(cap.sum()))
    if not total or total == cap.sum():
        return cap if total else np.zeros_like(cap)
    low, high = 0., float(np.max(cap[eligible] / dosage[eligible]))
    for _ in range(48):
        middle = (low + high) / 2.
        if np.minimum(middle * dosage, cap).sum() < total:
            low = middle
        else:
            high = middle
    allocation = np.minimum(low * dosage, cap)
    added = allocation.astype(int)
    room = np.flatnonzero(added < cap)
    priority = room[np.argsort((added - allocation)[room], kind="stable")]
    added[priority[:total - added.sum()]] += 1
    if added.sum() != total or np.any(added > cap):
        raise RuntimeError("The length budget could not be placed within voiced regions")
    return added


def extend_interiors(pcm, regions, added):
    """Return PCM and an edit map, copying every sample outside these regions verbatim."""
    chunks, edits = [], []
    source_end = offset = 0
    for (left, right), increment in zip(regions, added, strict=True):
        if not increment:
            continue
        duration = right - left
        section = pcm[left:right]
        target = duration + int(increment)
        retimed = retime_pcm(section, [0, duration], [0, target], target)
        width = HOP
        fade = (.5 - .5 * np.cos(np.linspace(0., np.pi, width)))
        retimed[-width:] = np.rint((1. - fade) * retimed[-width:] + fade * section[-width:]).astype("<i2")
        chunks.extend((pcm[source_end:left], retimed))
        edits.append({"source": [int(left), int(right)], "output": [int(left + offset), int(left + offset + target)]})
        source_end = right
        offset += int(increment)
    if not edits:
        return pcm, edits
    chunks.append(pcm[source_end:])
    result = np.concatenate(chunks)
    if len(result) != len(pcm) + offset:
        raise RuntimeError("The edit map disagrees with the realized sample count")
    return result, edits


def stationary_regions(pcm, mel, weights, baseline, profile):
    from fit_cadence_stationary_support import boundary_features, boundary_logits, eligible_levels, masked_regions

    change, active = eligible_levels(pcm, mel, weights)
    permit = boundary_logits(boundary_features(mel, weights, change), profile) < profile["threshold"]
    # The profile uses original acoustic features. Word clocks are reserved for evaluation.
    return masked_regions({"change": change, "active": active, "baseline": baseline}, permit)


def render(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Use explicit CPU scope for original PCM retiming")
    source = read_pinned(args.render, args.render_sha256)
    mask = read_pinned(args.mask, source["mask_fit_sha256"])
    captures = read_pinned(args.anchors / "mels/summary.json", mask["mel_sha256"])
    anchors = {row["id"]: row for row in captures["rows"]}
    if not mask["passed"] or len(source["rows"]) != source["cases"] or len(mask["cases"]) != source["cases"]:
        raise ValueError("Use the complete registered native cadence fitting replay")
    fit, prior = None, {}
    if args.stationary_fit is not None:
        fit = read_pinned(args.stationary_fit, args.stationary_fit_sha256)
        reference = read_pinned(args.voiced_baseline, fit["baseline_sha256"])
        prior = {row["id"]: row for row in reference["rows"]}
        if (fit["passed"] is not True or not fit["profile"] or not all(fold["passed"] for fold in fit["folds"].values())
                or fit["replay_sha256"] != args.render_sha256 or reference["reference_render_sha256"] != args.render_sha256
                or fit["cases"] != source["cases"] or reference["cases"] != len(prior) or len(prior) != source["cases"]):
            raise ValueError("Use the fitted threshold and exact original voiced replay from every omitted-reader comparison")
    args.out.mkdir(mode=0o700)
    rows = []
    for case in source["rows"]:
        stock, zero = (case["arms"][arm] for arm in ("stock", "zero"))
        path = args.render.parent / stock["file"]
        capture = anchors[case["anchor"]]
        mel_path = args.anchors / "mels" / capture["mel"]
        if (stock["sha256"] != digest(path) or stock["sha256"] != zero["sha256"]
                or stock["sha256"] != capture["waveform_sha256"] or digest(mel_path) != capture["mel_sha256"]):
            raise ValueError("Voiced-interior retiming requires the unchanged original Talker PCM and mel mask")
        pcm = read_pcm(path)
        mel = np.load(mel_path, allow_pickle=False).astype(np.float64)
        frame_weights = classify(mel, mask["profile"])
        weights = frame_weights.repeat(MEL_HOP)
        if len(weights) != len(pcm) or stock["samples"] != len(pcm) or zero["samples"] != len(pcm):
            raise ValueError("The original mel and PCM sample clocks must match")
        if fit is None:
            regions = voiced_interiors(pcm)
        else:
            original_edits = prior[case["id"]]["arms"]["150"]["edit_map"]
            regions = stationary_regions(pcm, mel, frame_weights, [tuple(edit["source"]) for edit in original_edits], fit["profile"])
        sets = {"stock": stock, "zero": zero}
        for arm in (stock, zero):
            os.link(path, args.out / arm["file"])
        for arm in GRADED:
            take = case["arms"][arm]
            requested = take["samples"] - len(pcm)
            if requested < 0:
                raise ValueError("This fitting experiment requires a slowing target")
            added = distribute(regions, weights, requested)
            result, edits = extend_interiors(pcm, regions, added)
            filename = args.out / take["file"]
            _wav(filename, result.tobytes())
            sets[arm] = {**take, "sha256": digest(filename), "samples": len(result), "edit_map": edits,
                         "requested_extra_samples": requested, "missing_extra_samples": take["samples"] - len(result)}
        take = case["arms"]["matched-uniform"]
        samples = sets["100"]["samples"]
        uniform = retime_pcm(pcm, [0, len(pcm)], [0, samples], samples)
        filename = args.out / take["file"]
        _wav(filename, uniform.tobytes())
        sets["matched-uniform"] = {**take, "sha256": digest(filename), "samples": samples}
        rows.append({**case, "arms": sets, "eligible_voiced_samples": int(sum(right - left for left, right in regions))})
        print(f"Cadence voiced interiors {len(rows)}/{source['cases']} {case['id']}", flush=True)
    scope = ("Offline voiced-interior timing fitting trial on original Talker PCM" if fit is None
             else "Offline stationary-speech timing trial with fitted word-boundary protection on original Talker PCM")
    write_json(args.out / "summary.json", {**source, "scope": scope,
                                          **({"stationary_fit_sha256": args.stationary_fit_sha256} if fit is not None else {}),
                                          "reference_render_sha256": args.render_sha256, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("render", "mask", "anchors", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--render-sha256", required=True)
    parser.add_argument("--stationary-fit", type=Path)
    parser.add_argument("--stationary-fit-sha256")
    parser.add_argument("--voiced-baseline", type=Path)
    args = parser.parse_args()
    option_count = sum(value is not None for value in (args.stationary_fit, args.stationary_fit_sha256, args.voiced_baseline))
    if option_count not in (0, 3):
        parser.error("Supply the fitted stationarity profile, digest and prior voiced replay together")
    render(args)
