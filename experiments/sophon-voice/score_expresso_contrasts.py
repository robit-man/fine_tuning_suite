"""Measure retained acoustic contrasts on publisher-directed same-text pairs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np
import soundfile as sf

from hift_reference_oracle import SAMPLE_RATE, sha256, verify


def describe(path, digest):
    verify(path, digest)
    audio, rate = sf.read(path, dtype="float32")
    if rate != SAMPLE_RATE or audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError(f"invalid waveform geometry for {path.name}")
    hop = rate // 50
    windows = audio[:len(audio) // hop * hop].reshape(-1, hop).astype(np.float64)
    energy = np.mean(windows ** 2, axis=1)
    return {"seconds": len(audio) / rate,
            "p90_rms_dbfs": float(10 * np.log10(max(np.quantile(energy, .9), 1e-12)))}


def load_render(folder):
    if not (folder / "completed").is_file():
        raise ValueError(f"render did not complete: {folder}")
    plan = json.loads((folder / "run.json").read_bytes())
    ledger = folder / "waveforms.jsonl"
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    if [row["id"] for row in rows] != plan["cases"]:
        raise ValueError(f"render does not match its registered sample list: {folder}")
    return {row["id"]: row for row in rows}, sha256(ledger)


def run(args):
    verify(args.pairs, args.pairs_sha256)
    pairs = [row for row in json.loads(args.pairs.read_bytes()) if row["split"] == "dev"]
    human, human_sha = load_render(args.hift)
    transfer, transfer_sha = load_render(args.transfer)
    measurements = {}
    paths = {"measured_feature_resynthesis": args.hift, "native_code_transfer": args.transfer}
    for key in sorted({pair[side] for pair in pairs for side in ("neutral", "directed")}):
        original = human[key]
        measurements[key] = {"source": describe(Path(original["source"]), original["source_sha256"])}
        if key not in transfer:
            continue
        replay = transfer[key]
        if replay["source_sha256"] != original["source_sha256"]:
            raise ValueError(f"reconstruction source differs across arms: {key}")
        for name, row, arm in (("measured_feature_resynthesis", original, "source_24k_mels"),
                               ("native_code_transfer", replay, "default_voice_native_codes")):
            item = row["arms"][arm]
            if Path(item["file"]).name != item["file"]:
                raise ValueError(f"unexpected filename for {key}/{arm}")
            measurements[key][name] = describe(paths[name] / item["file"], item["sha256"])

    retained, missing = defaultdict(list), []
    for pair in pairs:
        plain, marked = (measurements[pair[key]] for key in ("neutral", "directed"))
        if any(arm not in plain or arm not in marked for arm in paths):
            missing.append(pair)
            continue
        change = {arm: {metric: marked[arm][metric] - value for metric, value in summary.items()}
                  for arm, summary in plain.items()}
        retained[pair["style"]].append({**pair, "directed_minus_neutral": change})
    summary = {}
    for style, rows in retained.items():
        summary[style] = {}
        for arm in ("source", *paths):
            summary[style][arm] = {}
            for metric in ("seconds", "p90_rms_dbfs"):
                source = [row["directed_minus_neutral"]["source"][metric] for row in rows]
                observed = [row["directed_minus_neutral"][arm][metric] for row in rows]
                directional = [(a, b) for a, b in zip(source, observed, strict=True) if a != 0]
                summary[style][arm][metric] = {
                    "median_directed_minus_neutral": median(observed),
                    "nonzero_source_differences": len(directional),
                    "same_direction": sum(a * b > 0 for a, b in directional),
                }
    payload = {"scope": "Paired acoustic duration and level measurements. Duration largely follows the decoder frame count.",
               "pairs_sha256": args.pairs_sha256, "hift_ledger_sha256": human_sha, "transfer_ledger_sha256": transfer_sha,
               "pairs": len(pairs), "missing": missing, "by_style": summary, "rows": retained}
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"pairs": len(pairs), "missing": len(missing), "by_style": summary}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pairs", "hift", "transfer", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--pairs-sha256", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
