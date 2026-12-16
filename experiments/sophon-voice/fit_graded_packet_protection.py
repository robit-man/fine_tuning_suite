"""Fit graded native controls against the measured low-frequency packet response."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_chunk_seams import BANDS, envelope, local_prominence, pcm16
from audit_opening_breath import read_pinned, write_json
from fit_graded_source_controls import GRADES, SCALE, experiment_response, solve
from probe_native_cadence_pcm import DECODER_CHUNK_FRAMES, HOP


def packet_contrast(path, checksum, *, joins=None):
    pcm = pcm16(path, checksum)
    period = DECODER_CHUNK_FRAMES * HOP
    level = envelope(pcm, BANDS[0])
    # The archived probes have fixed native timing and no recorded join offsets.
    # Use the same nominal join and midpoint positions as the held audit.
    if joins is None:
        joins = np.arange(period, len(pcm), period)
        midpoints = joins + period // 2
    else:
        ends = [*joins[1:], len(pcm)]
        if not all(0 < left < right <= len(pcm) for left, right in zip(joins, ends, strict=True)):
            raise ValueError("Native joins must increase inside the verified waveform")
        midpoints = [(left + right) // 2 for left, right in zip(joins, ends, strict=True)]
    on_clock, on = local_prominence(level, joins)
    between_clock, between = local_prominence(level, midpoints)
    if not on or not between:
        return None
    return {"on": len(on_clock), "between": len(between_clock),
            "contrast_db": float(np.median(on) - np.median(between))}


def measure_probes(source, directory):
    by_audio = defaultdict(dict)
    for row in source["waves"]:
        family = by_audio[row["stock_sha256"]]
        if row["arm"] in family:
            raise ValueError("Duplicate packet response probe")
        family[row["arm"]] = packet_contrast(directory / row["file"], row["sha256"])

    origin, *arms = source["controls"]
    commands = np.asarray([source["controls"][arm] for arm in arms]).reshape(-1, 2, 4)
    expected = np.broadcast_to([-1., 1.], (4, 2))
    if origin != "stock" or not np.array_equal(np.sign(commands.sum(axis=2)), expected):
        raise ValueError("Use archived opposite-signed controls for all four native actuators")
    if not np.array_equal(commands != 0., np.broadcast_to(np.eye(4, dtype=bool)[:, None], commands.shape)):
        raise ValueError("Each native probe must move only its registered actuator")

    slopes = {}
    for base, measured in by_audio.items():
        if measured.keys() != source["controls"].keys():
            raise ValueError("Packet support requires all registered signed probes")
        if any(value is None for value in measured.values()):
            continue
        support = {(value["on"], value["between"]) for value in measured.values()}
        if len(support) != 1:
            raise ValueError("Signed probes must score identical packet positions")
        stock = measured["stock"]["contrast_db"]
        effects = np.asarray([measured[arm]["contrast_db"] - stock for arm in arms]).reshape(-1, 2)
        slopes[base] = (effects / commands.sum(axis=2)).T[..., None]
    return slopes, by_audio


def available_packet_rows(rows, slopes):
    return np.asarray([slopes[key] for key in sorted({row["stock_sha256"] for row in rows} & slopes.keys())])


def evaluate(commands, rows, packet_rows):
    word_slopes = np.asarray([row["slopes"] for row in rows])
    target = np.asarray([[grade if grade is not None else [np.nan, np.nan] for grade in row["target"]]
                         for row in rows])
    predicted = np.stack([experiment_response(word_slopes, arm) for arm in commands], axis=1)
    errors = np.abs(predicted - target) / SCALE
    endpoint = [float(arm[np.isfinite(arm)].mean()) if np.isfinite(arm).any() else None
                for arm in errors.transpose(1, 0, 2)]
    directions = np.nan_to_num(target[:, 1] / SCALE)
    energy = np.square(directions).sum(axis=1)
    eligible = np.isfinite(target).all(axis=(1, 2)) & (energy > 1e-6)
    projected = ((predicted / SCALE) * directions[:, None]).sum(axis=2)[eligible]
    steps = np.diff(projected, prepend=0., axis=1) > 0.
    packet_db = [float(np.median(experiment_response(packet_rows, arm))) if len(packet_rows) else None
                 for arm in commands]
    return {"endpoint": endpoint, "ordered": int(steps.sum()), "steps": steps.size, "packet_db": packet_db,
            "stock_waveforms": len(packet_rows)}


def fit(args):
    source = read_pinned(args.response, args.response_sha256)
    registration = read_pinned(args.registration, source["registration_sha256"])
    if not source["policy"].get("prosody_modulation") or not source["policy"].get("harmonic_contrast"):
        raise ValueError("Packet protection requires the four jointly calibrated native controls")
    if source["policy"].get("voiced_protection"):
        raise ValueError("Use the unguarded source response for the paired comparison")
    slopes, measured = measure_probes(source, args.response.parent)
    commands, fitting, folds = {}, {}, []
    for style in registration["styles"]:
        rows = [row for row in source["responses"] if row["style"] == style]
        packet_rows = available_packet_rows(rows, slopes)
        if not len(packet_rows):
            raise ValueError(f"No supported packet response for {style}")
        chosen, cost, zero = solve(rows, use_accent=True, packet_slopes=packet_rows)
        commands[style] = dict(zip(GRADES, chosen, strict=True))
        families = sorted({row["family"] for row in rows})
        fitting[style] = {"words": len(rows), "scripts": len(families), "stock_waveforms": len(packet_rows),
                          "objective": cost, "zero_objective": zero}
        for family in families:
            fitting_rows = [row for row in rows if row["family"] != family]
            held_rows = [row for row in rows if row["family"] == family]
            fit_packets = available_packet_rows(fitting_rows, slopes)
            eval_packets = available_packet_rows(held_rows, slopes)
            if not len(fit_packets) or not len(eval_packets):
                continue
            flexible, _, _ = solve(fitting_rows, use_accent=True)
            protected, _, _ = solve(fitting_rows, use_accent=True, packet_slopes=fit_packets)
            folds.append({"style": style, "family": family,
                          "flexible": evaluate(np.asarray(flexible), held_rows, eval_packets),
                          "protected": evaluate(np.asarray(protected), held_rows, eval_packets)})
        print(f"fit {len(commands)}/{len(registration['styles'])} {style}", flush=True)
    write_json(args.diagnostics, {"scope": "Archived native probe measurements and omitted fitting scripts",
                                  "response_sha256": args.response_sha256, "band_hz": BANDS[0],
                                  "measured": measured, "folds": folds})
    write_json(args.out, {"scope": "Graded source controls with a measured native packet continuity loss",
                          "response_sha256": args.response_sha256, "endpoints_sha256": source["endpoints_sha256"],
                          "original_registration_sha256": registration["original_registration_sha256"],
                          "additional_registration_sha256": registration["additional_registration_sha256"],
                          "voice_sha256": source["voice_sha256"], "audit_sha256": source["audit_sha256"],
                          "policy": source["policy"], "commands": commands, "fitting": fitting})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("response", "registration", "diagnostics", "out"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--response-sha256", required=True)
    fit(parser.parse_args())
