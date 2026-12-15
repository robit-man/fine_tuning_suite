"""Locate periodicity changes at actual native HiFT packet joins."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import soundfile

from audit_opening_breath import digest, read_pinned, write_json
from audit_voiced_grain import inventory


def measure(path, checksum, joins, samples, f0):
    audio = inventory(path, checksum)
    pcm, rate = soundfile.read(path, dtype="float64")
    if len(pcm) != samples:
        raise ValueError("Vocoder waveform length changed")
    edge = np.abs(np.diff(pcm, prepend=pcm[0]))
    ratios = []
    for join in joins:
        if join < 120 or join + 120 >= samples:
            continue
        local = np.concatenate((edge[join - 120:join], edge[join + 1:join + 121]))
        ratios.append(float(edge[join] / max(1 / 32768, np.quantile(local, .99))))

    times, pitch = audio["pitch_times"], audio["pitch"]
    valid = (pitch[1:] >= 75.) & (pitch[:-1] >= 75.)
    jump = np.zeros_like(valid)
    jump[valid] = np.abs(12 * np.log2(pitch[1:][valid] / pitch[:-1][valid])) > 3.
    midpoint = (times[1:] + times[:-1]) / 2
    near = np.any(np.abs(midpoint[:, None] - joins / rate) <= .025, axis=1)
    result = {"join_edge_ratios": ratios,
              **{region: {"jumps": int(np.count_nonzero(jump & mask)),
                          "opportunities": int(np.count_nonzero(valid & mask))}
                 for region, mask in (("near", near), ("away", ~near))}}
    if f0 is not None:
        source_valid = (f0[1:] >= 75.) & (f0[:-1] >= 75.)
        source_jump = np.zeros_like(source_valid)
        source_jump[source_valid] = np.abs(12 * np.log2(f0[1:][source_valid] / f0[:-1][source_valid])) > 3.
        source_times = np.arange(1, len(f0)) * 480 / rate
        nearby = np.abs(midpoint[jump, None] - source_times) <= .03
        result["source_pitch"] = {"voiced_observations": int(np.count_nonzero(source_valid)),
                                  "jumps": int(np.count_nonzero(source_jump)),
                                  "waveform_jumps_with_voiced_source": int(np.count_nonzero(nearby[:, source_valid].any(axis=1))),
                                  "waveform_jumps_near_source_jump": int(np.count_nonzero(nearby[:, source_jump].any(axis=1)))}
    return result


def main(source, pin, out):
    receipt = read_pinned(source, pin)
    cases = []
    for row in receipt["rows"]:
        joins = np.asarray(row["joins_samples"], dtype=np.int64)
        if not len(joins) or np.any(np.diff(joins) <= 0) or joins[0] <= 0 or joins[-1] >= row["samples"]:
            raise ValueError(f"Unexpected native packet joins in {row['id']}")
        f0 = None
        if "source_f0" in row:
            item = row["source_f0"]
            path = source.parent / item["file"]
            if path.name != item["file"] or item["sha256"] != digest(path):
                raise ValueError("Original HiFT pitch trace changed")
            f0 = np.load(path, allow_pickle=False)
            if f0.ndim != 1 or len(f0) * 480 != row["samples"] or not np.isfinite(f0).all():
                raise ValueError("Original HiFT pitch trace uses a different clock")
        arms = {}
        for key in ("scheduled", "single"):
            item = row[key]
            path = source.parent / item["file"]
            if path.name != item["file"]:
                raise ValueError("Vocoder evidence must use a local WAV")
            arms[key] = measure(path, item["sha256"], joins, row["samples"], f0)
        cases.append({"id": row["id"], "joins_samples": row["joins_samples"], "arms": arms})
    totals = {}
    for key in ("scheduled", "single"):
        arms = [row["arms"][key] for row in cases]
        ratios = [value for arm in arms for value in arm["join_edge_ratios"]]
        totals[key] = {"joins_with_full_edge_context": len(ratios),
                       "join_edges_above_local_p99": sum(value > 1. for value in ratios),
                       "join_edges_at_least_twice_local_p99": sum(value >= 2. for value in ratios),
                       **{region: {metric: sum(arm[region][metric] for arm in arms)
                                   for metric in ("jumps", "opportunities")} for region in ("near", "away")}}
        if arms and all("source_pitch" in arm for arm in arms):
            totals[key]["source_pitch"] = {metric: sum(arm["source_pitch"][metric] for arm in arms)
                                           for metric in arms[0]["source_pitch"]}
    write_json(out, {"scope": "Fixed mel and PCM clock. Near means within 25 ms of an actual native streaming join.",
                     "source_sha256": pin, "cases": cases, "totals": totals})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--source-sha256", required=True)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    main(args.source, args.source_sha256, args.out)
