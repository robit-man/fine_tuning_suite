"""Check a causal playback-only residual filter on registered Egg recordings."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import lfilter
from scipy.special import expit

from audit_opening_breath import digest, read_pinned, write_json
from compare_quiet_caller_detectors import check_callers, pinned
from fit_acoustic_playback_echo import RIDGE_FRACTION, load_capture
from fit_quiet_caller_onset import FRAME, human_audio, observations, read_features, record_turn, summarize
from training_suite.sophon_vad import SileroSpeechProbability


def powers(reference, peak):
    limited = np.clip(reference / peak, -1, 1)
    return np.stack((limited ** 2, limited ** 3))


def fit_residual(captures, linear):
    """Learn even and odd playback terms with independently filtered histories."""
    taps = len(linear)
    samples = np.concatenate([reference[span] for reference, _, span, _ in captures])
    peak = np.max(np.abs(samples))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Fitting needs a nonzero synchronized playback signal")
    # Remove each branch's linear projection using training samples only.
    projection = powers(samples, peak) @ samples / (samples @ samples)
    gram = np.zeros((2 * taps, 2 * taps))
    target = np.zeros(2 * taps)
    for index, (reference, microphone, span, _) in enumerate(captures, 1):
        residual = microphone - lfilter(linear, [1.0], reference)
        source = powers(reference, peak) - projection[:, None] * reference
        windows = sliding_window_view(np.pad(source, ((0, 0), (taps - 1, 0))), taps, axis=-1)
        for start in range(span.start, span.stop, 2048):
            batch = slice(start, min(start + 2048, span.stop))
            design = np.ascontiguousarray(windows[:, batch, ::-1].transpose(1, 0, 2)).reshape(-1, 2 * taps)
            gram += design.T @ design
            target += design.T @ residual[batch]
        print(f"fit {index}/{len(captures)}", flush=True)
    penalty = RIDGE_FRACTION * np.trace(gram) / len(target)
    if penalty <= 0:
        raise ValueError("The registered playback has no nonlinear training support")
    gram.flat[::len(target) + 1] += penalty
    impulse = np.linalg.solve(gram, target).reshape(2, taps)
    return peak, projection, impulse


def estimates(reference, linear, fitted):
    peak, projection, impulse = fitted
    baseline = lfilter(linear, [1.0], reference)
    source = powers(reference, peak) - projection[:, None] * reference
    correction = sum(lfilter(taps, [1.0], signal) for taps, signal in zip(impulse, source, strict=True))
    return baseline, baseline + correction


def evaluate_calibration(captures, linear, fitted, detector, predict):
    rows = []
    for index, (reference, microphone, span, proof) in enumerate(captures, 1):
        end = len(reference) // FRAME * FRAME
        if span.stop > end:
            raise ValueError("Calibration playback tail exceeds its complete acoustic frames")
        arms = {}
        original_power = np.sum(microphone[span] ** 2)
        for arm, echo in zip(("stock", "candidate"), estimates(reference[:end], linear, fitted), strict=True):
            residual = microphone[:end] - echo
            power = np.sum(residual[span] ** 2)
            features, _ = read_features(detector, residual, echo)
            records = record_turn(predict(features), np.zeros(len(features), dtype=bool))
            arms[arm] = {"echo_reduction_db": float(10 * np.log10(original_power / power)), **records}
        rows.append({"recording": proof, **arms})
        print(f"calibration {index}/{len(captures)}", flush=True)
    return rows


def evaluate_opened(clips, settings, linear, fitted, detector, predict):
    rows = []
    for index, clip in enumerate(clips, 1):
        reference, microphone, _, proof = load_capture(Path(), clip["take"], settings, len(linear))
        end = len(reference) // FRAME * FRAME
        humans = [(entry, *human_audio(entry)) for entry in clip["callers"]]
        baseline, candidate = estimates(reference[:end], linear, fitted)
        comparisons = zip(observations(detector, microphone[:end], baseline, humans, "overlap"),
                          observations(detector, microphone[:end], candidate, humans, "overlap"), strict=True)
        for (info, before, _, truth), (match, after, _, matched_truth) in comparisons:
            if info != match or not np.array_equal(truth, matched_truth):
                raise ValueError("The replay arms require the same registered acoustic mixture")
            rows.append({**info, "clip": clip["id"], "capture_sha256": proof["capture_sha256"],
                         "stock": record_turn(predict(before), truth), "candidate": record_turn(predict(after), truth)})
        print(f"opened {index}/{len(clips)}", flush=True)
    return rows


def run(args):
    plan = read_pinned(args.registration, args.sha256)
    recordings = pinned(plan["recordings"])
    original = pinned(recordings["original"])
    settings = pinned(original["assets"]["echo"])
    approved = pinned(plan["linear_results"])
    path = Path(plan["linear_filter"]["path"])
    if (approved["selected"] != "refit_64" or digest(path) != plan["linear_filter"]["sha256"]
            or plan["linear_filter"]["sha256"] != approved["selected_sha256"]):
        raise ValueError("Use the prior selected 64 ms filter on both sides")
    linear = np.load(path, allow_pickle=False)
    opened = pinned(recordings["open_development"])["clips"]
    check_callers(original, opened)
    all_takes = [*recordings["train"], *recordings["calibration"], *(clip["take"] for clip in opened)]
    if any(len({row[asset]["sha256"] for row in all_takes}) != len(all_takes) for asset in ("capture", "playback")):
        raise ValueError("Separate training, calibration and opened playback sources")
    model = original["assets"]["silero"]
    detector = SileroSpeechProbability(Path(model["path"]), expected_sha256=model["sha256"])
    fit = pinned(plan["caller_fit"])["fits"]["broader"]
    center, scale, coef = (np.asarray(fit[key]) for key in ("center", "scale", "coef"))

    def predict(features):
        return expit(((features - center) / scale) @ coef + fit["intercept"][0]) >= fit["threshold"]

    training = [load_capture(args.registration.parent, row, settings, len(linear)) for row in recordings["train"]]
    fitted = fit_residual(training, linear)
    peak, projection, impulse = fitted
    weights = args.out / "residual-filter.npz"
    np.savez(weights, peak=peak, projection=projection, impulse=impulse)
    calibration = [load_capture(args.registration.parent, row, settings, len(linear)) for row in recordings["calibration"]]
    rows = evaluate_calibration(calibration, linear, fitted, detector, predict)
    delta = median(row["candidate"]["echo_reduction_db"] - row["stock"]["echo_reduction_db"] for row in rows)
    eligible = delta > 0 and all(row["candidate"]["onsets"] == row["candidate"]["commits"] == 0 for row in rows)
    result = {"scope": "Frozen detector with a causal playback-only component. No physical overlap in this study.",
              "registration_sha256": args.sha256, "weights_sha256": digest(weights),
              "training_recordings": [take[-1] for take in training], "calibration": rows,
              "calibration_median_change_db": delta, "admitted_to_opened": eligible}
    write_json(args.out / "calibration.json", result)
    if eligible:
        rows = evaluate_opened(opened, settings, linear, fitted, detector, predict)
        summary = summarize(rows)
        eligible = (summary["candidate"]["control_onsets"] == 0
                    and summary["candidate"]["complete"] >= summary["stock"]["complete"])
        result.update(opened=summary, opened_rows=rows, admitted_to_fresh=eligible)
    write_json(args.out / "decision.json", result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
