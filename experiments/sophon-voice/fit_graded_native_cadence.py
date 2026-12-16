"""Fit timing on two archived word clocks and replay it on the native mel clock."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json


RATE_BOUNDS = (-.23, .28)
FRAME_SECONDS = .02
GRADES = ("light", "strong")


def timing_weights(frames, policy):
    from fit_native_cadence_mask import classify
    from fit_native_cadence_transitions import transition_mask
    from render_native_cadence_mask import transition_taper

    weight = classify(frames, policy["speech_mask"])
    transitions = transition_mask(frames, policy["transition_mask"])
    return transition_taper(weight, transitions, policy["recovery_frames"])


def retime(mel, batches, weight, amount):
    """Keep the native 40 output-frame context and remap each available prefix."""
    from render_native_cadence_mask import warp

    if not RATE_BOUNDS[0] <= amount <= RATE_BOUNDS[1]:
        raise ValueError("The requested cadence would exceed the fitted local stretch bounds")
    if amount == 0. or not weight.any():
        return mel, batches
    warped, edges = warp(mel, weight, 1. + amount, final=True)
    mapped, previous = [], 0
    for batch in batches:
        prefix = batch[0]["prefix_frames"]
        final = any(window["final"] for window in batch)
        if any(window["prefix_frames"] != prefix for window in batch) or final != (prefix == mel.shape[-1]):
            raise ValueError("Cadence replay needs consecutive native prefixes with one final packet")
        available = round(edges[prefix]) if final else int(np.floor(
            (edges[prefix - 1] + edges[prefix]) * .5 + .5))
        if not previous < available <= warped.shape[-1]:
            raise ValueError("Retimed native prefixes must advance to the final frame count")
        windows = []
        for window in batch:
            start = window["start_frame"]
            # Several native requests can share the same cumulative prefix.
            # Their own context offsets still address their individual windows.
            mapped_start = max(0, round(edges[start + 40]) - 40) if start else 0
            windows.append(dict(window, prefix_frames=available, start_frame=mapped_start))
        mapped.append(windows)
        previous = available
    if previous != warped.shape[-1]:
        raise ValueError("Retimed native scheduling did not emit its final frames")
    return warped, mapped


def duration_response(span, cumulative):
    spans = np.asarray([[span["ctc"]["start_s"], span["ctc"]["end_s"]], span["whisper"]])
    expanded = np.interp(spans / FRAME_SECONDS, np.arange(len(cumulative)), cumulative)
    return 1000. * FRAME_SECONDS * (expanded[:, 1] - expanded[:, 0])


def estimate(rows):
    from scipy.optimize import least_squares

    scripts = Counter(row["script"] for row in rows)
    weight = np.sqrt([1. / (scripts[row["script"]] * len(scripts)) for row in rows])
    wanted = np.asarray([row["target_ms"] for row in rows]) / 80.
    response = np.asarray([row["stretch_response_ms"] for row in rows]) / 80.

    def loss(command):
        predicted = response[:, :, None] * command
        residual = (predicted - wanted) * weight[:, None, None]
        return np.r_[residual.ravel(), .16 * command / RATE_BOUNDS[1]]

    fit = least_squares(loss, np.zeros(2), bounds=RATE_BOUNDS, loss="soft_l1")
    return fit.x


def fit(args):
    from fit_graded_residual_gain import fitting_inputs
    from fit_laugh_excitation import load_mel
    from score_graded_native_delivery import provider_targets

    previous = read_pinned(args.source_fit, args.source_fit_sha256)
    registered = read_pinned(args.registration, args.registration_sha256)
    mask = read_pinned(args.mask, args.mask_sha256)
    transitions = read_pinned(args.transitions, args.transitions_sha256)
    rows, identity = fitting_inputs(args, registered)
    if (previous["voice_sha256"] != identity["voice_sha256"] or transitions["voice_sha256"] != identity["voice_sha256"]
            or not mask["passed"] or not transitions["passed"] or transitions["mask_fit_sha256"] != args.mask_sha256
            or registered["registration_sha256"] != previous["original_registration_sha256"]
            or registered["additional_registration_sha256"] != previous["additional_registration_sha256"]):
        raise ValueError("Cadence fitting requires the pinned voice, matched registration and trained causal masks")
    policy = {"speech_mask": mask["profile"], "transition_mask": transitions["profile"], "recovery_frames": 2}
    observations = defaultdict(list)
    for number, (root, pair, _, mel, words) in enumerate(rows, 1):
        weight = timing_weights(load_mel(root, mel), policy)
        cumulative = np.r_[0., np.cumsum(weight)]
        targets = provider_targets(pair)
        for word in words:
            observations[pair["style"]].append({
                "case": pair["id"], "script": pair["text_sha256"], "index": word["index"],
                "stretch_response_ms": duration_response(word["native"], cumulative).tolist(),
                "target_ms": targets[word["index"]][2:].tolist(),
            })
        print(f"Fit cadence labels {number}/{len(rows)} {pair['id']} words={len(words)}", flush=True)
    if set(observations) != set(previous["commands"]):
        raise ValueError("The scoped timing fit must retain all previously trained styles")
    commands, folds = {}, []
    for style, words in observations.items():
        commands[style] = dict(zip(GRADES, estimate(words).tolist(), strict=True))
        scripts = {row["script"] for row in words}
        if len(scripts) < 2:
            continue
        for script in sorted(scripts):
            learned = estimate([row for row in words if row["script"] != script])
            held = [row for row in words if row["script"] == script]
            target = np.asarray([row["target_ms"] for row in held])
            prediction = np.asarray([row["stretch_response_ms"] for row in held])[:, :, None] * learned
            folds.append({"style": style, "script": script, "words": len(held),
                          "zero_mae_ms": float(np.mean(np.abs(target))),
                          "fit_mae_ms": float(np.mean(np.abs(prediction - target)))})
    args.out.mkdir(mode=0o700)
    write_json(args.out / "fit-timing.json", {"fitting_cases": len(rows), "observations": observations, "folds": folds,
                                            "mask_sha256": args.mask_sha256, "transitions_sha256": args.transitions_sha256,
                                            "local_bounds": RATE_BOUNDS, "registration_sha256": args.registration_sha256})
    write_json(args.out / "summary.json", {**previous, "source_fit_sha256": args.source_fit_sha256,
                                          "cadence": {"policy": policy, "commands": commands,
                                                      "timing_fit_sha256": digest(args.out / "fit-timing.json")}})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("source-fit", "original", "supplement", "registration", "mask", "transitions", "out"):
        cli.add_argument("--" + name, required=True, type=Path)
    for name in ("source-fit", "registration", "mask", "transitions"):
        cli.add_argument("--" + name + "-sha256", required=True)
    fit(cli.parse_args())
