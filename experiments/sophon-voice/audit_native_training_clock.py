"""Bind fractional timing traces to byte-exact original Talker training references."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json


def fractional_clock(row):
    """Return the observed progress at each emitted frame boundary."""
    cursors = row["text_alignment"]["pre_step_cursors"]
    steps = np.asarray(row["advance_dynamics"][:len(cursors)], dtype=np.float64)
    if (steps.shape != (len(cursors), 8) or not len(steps) or not np.isfinite(steps).all()
            or not np.array_equal(steps[:, 0], np.arange(len(steps)))
            or not np.array_equal(steps[:, 1], cursors)
            or not np.array_equal(steps[1:, 2], steps[:-1, 5])):
        raise ValueError(f"Invalid fractional cadence trace for {row['id']}")
    progress = np.r_[steps[0, 2], steps[:, 5]]
    if (np.diff(progress) < 0).any():
        raise ValueError(f"Original fractional clock moved backward for {row['id']}")
    return progress


def run(args):
    original = read_pinned(args.stock / "summary.json", args.stock_sha256)
    stock_source = read_pinned(args.stock / "source.json", args.stock_source_sha256)
    summary_path, source_path = args.trace / "summary.json", args.trace / "source.json"
    summary_pin, source_pin = digest(summary_path), digest(source_path)
    traced, trace_source = read_pinned(summary_path, summary_pin), read_pinned(source_path, source_pin)
    keys = ("arm", "training_arm", "model", "upstream_commit", "voice_sha256", "seed", "decoder_steps", "panel_sha256")
    if any(stock_source[key] != trace_source[key] for key in keys):
        raise ValueError("Fractional tracer differs from the original rendering configuration")
    before, after = ({row["id"]: row for row in source["rows"]} for source in (original, traced))
    if before.keys() != after.keys() or any(source["completed"] != len(before) for source in (original, traced)):
        raise ValueError("Fractional tracer did not cover all original training prompts")
    rows = []
    for done, (key, prior) in enumerate(before.items(), 1):
        row = after[key]
        checks = {item: prior[item] == row[item] for item in ("waveform_sha256", "latent_sha256", "text_alignment",
                                                               "native_adapter_plans", "native_decoder_batches", "tagged_text")}
        for field, suffix in (("waveform_sha256", ".wav"), ("latent_sha256", ".safetensors")):
            checks[field] &= all(digest(folder / f"{key}{suffix}") == value[field]
                                 for folder, value in ((args.stock, prior), (args.trace, row)))
        frames = fractional_clock(row)
        checks["exact_native_replay"] = prior["native_replay_exact"] and row["native_replay_exact"]
        rows.append({"id": key, "frames": len(frames) - 1, "checks": checks, "compatible": all(checks.values())})
        print(f"progress {done}/{len(before)} {key}", flush=True)
    count = sum(row["compatible"] for row in rows)
    write_json(args.out, {"trace_summary_sha256": summary_pin, "trace_source_sha256": source_pin,
                         "trace_summary_file": str(summary_path.resolve()), "stock_sha256": args.stock_sha256,
                         "stock_source_sha256": args.stock_source_sha256, "voice_sha256": trace_source["voice_sha256"],
                         "compatible": count == len(rows), "matches": count, "cases": len(rows),
                         "emitted_frames": sum(row["frames"] for row in rows), "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("stock", "trace", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("stock", "stock-source"):
        cli.add_argument(f"--{name}-sha256", required=True)
    run(cli.parse_args())
