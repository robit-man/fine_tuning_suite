"""Compare frozen caller detectors on fresh playback-only and offline overlap cases."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.special import expit

from audit_opening_breath import digest, read_pinned, write_json
from fit_acoustic_playback_echo import load_capture
from fit_quiet_caller_onset import FRAME, SIGNAL_FRAMES, START_FRAME, human_audio, observations, record_turn, summarize
from training_suite.sophon_vad import SileroSpeechProbability


def pinned(receipt):
    return read_pinned(Path(receipt["path"]), receipt["sha256"])


def check_callers(previous, clips):
    frozen = [row for group in ("train", "calibration", "held") for row in previous[group]]
    fresh = [row for clip in clips for row in clip["callers"]]
    if not fresh or len({row["sha256"] for row in fresh}) != len(fresh):
        raise ValueError("Each comparison caller needs a distinct source recording")
    for key in ("speaker", "script", "sha256"):
        if {row[key] for row in frozen} & {row[key] for row in fresh}:
            raise ValueError(f"The comparison caller overlaps the original study by {key}")


def run(args):
    plan = read_pinned(args.registration, args.sha256)
    original = pinned(plan["original_registration"])
    fit = pinned(plan["fit"])
    if fit["registration_sha256"] != plan["original_registration"]["sha256"]:
        raise ValueError("The caller fit came from a different original registration")
    controls = pinned(plan["physical_controls"])
    by_id = {row["id"]: row for row in controls["tests"]}
    clips = plan["clips"]
    if len(clips) != len(by_id) or {row["id"] for row in clips} != by_id.keys():
        raise ValueError("Compare every registered physical playback control once")
    check_callers(original, clips)

    assets = original["assets"]
    settings = pinned(assets["echo"])
    weights = Path(assets["weights"]["path"])
    if digest(weights) != assets["weights"]["sha256"]:
        raise ValueError("The pinned echo coefficients changed")
    taps = np.load(weights, allow_pickle=False)
    model = assets["silero"]
    detector = SileroSpeechProbability(Path(model["path"]), expected_sha256=model["sha256"])
    classifier = fit["fit"]
    center, scale, coef = (np.asarray(classifier[key]) for key in ("center", "scale", "coef"))
    continuation = None
    if "continuation" in plan:
        sources = pinned(plan["continuation_inputs"])
        if sources["original"] != plan["original_registration"] or sources["onset_fit"] != plan["fit"]:
            raise ValueError("The continuation fit uses a different original onset model or registration")
        continuation = pinned(plan["continuation"])
        fitted = continuation["fitted"]
        tail_center, tail_scale, tail_coef = (np.asarray(fitted[key]) for key in ("center", "scale", "coef"))

    rows = []
    for index, clip in enumerate(clips, 1):
        playback = by_id[clip["id"]]
        if clip["take"]["playback"]["sha256"] != playback["fixture_sha256"]:
            raise ValueError(f"Wrong digital playback reference for {clip['id']}")
        reference, mic, _, proof = load_capture(args.registration.parent, clip["take"], settings, len(taps))
        end = len(mic) // FRAME * FRAME
        if proof["playback_start_sample"] < FRAME * 16 or end < (START_FRAME + SIGNAL_FRAMES) * FRAME:
            raise ValueError(f"Incomplete quiet lead-in or caller window in {clip['id']}")
        echo = lfilter(taps, [1.0], reference[:end])
        callers = [(entry, *human_audio(entry)) for entry in clip["callers"]]
        for kind in ("quiet", "overlap"):
            for info, features, stock, expected in observations(detector, mic[:end], echo, callers, kind):
                logits = ((features - center) / scale) @ coef + classifier["intercept"][0]
                learned = np.asarray(expit(logits) >= fit["threshold"], dtype=float)
                row = {**info, "clip": clip["id"], "capture_sha256": proof["capture_sha256"],
                       "stock": record_turn(stock, expected), "candidate": record_turn(learned, expected),
                       "stock_or_candidate": record_turn(np.maximum(stock, learned), expected)}
                if continuation is not None:
                    tail_logits = ((features - tail_center) / tail_scale) @ tail_coef + fitted["intercept"][0]
                    active_playback = features[:, 3] > -6
                    row["continuation"] = record_turn(learned, expected,
                                                       continuation=expit(tail_logits) >= continuation["chosen"]["threshold"],
                                                       playback_active=active_playback)
                rows.append(row)
        print(f"physical playback clip {index}/{len(clips)}", flush=True)

    summaries = {}
    for kind in ("quiet", "overlap"):
        group = [row for row in rows if row["kind"] == kind]
        summaries[kind] = summarize(group)
        arms = ("stock_or_candidate", "continuation") if continuation is not None else ("stock_or_candidate",)
        for arm in arms:
            renamed = [{**row, "candidate": row[arm]} for row in group]
            summaries[kind][arm] = summarize(renamed)["candidate"]
    write_json(args.out, {"registration_sha256": args.sha256,
                          "scope": "Physical playback-only recordings and offline mixes with unseen caller speakers and scripts",
                          "summaries": summaries, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
