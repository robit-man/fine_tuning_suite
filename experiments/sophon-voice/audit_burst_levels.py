"""Compare 4–10 kHz peaks and sustained power to surrounding speech on matched training words."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from compare_eleven_word_boundaries import read_rows
from label_transition_context import checked_audio, index_by
from package_eleven_bursts import high_power, locate

KEYS = ("reference_dbfs", "peak_relative_db", "profile_relative_db", "peak_minus_profile_db")


def level(audio, event, span):
    center = round(span["ctc"]["start_s"] * 24000)
    piece = audio[max(center - 2400, 0) : center + 2400].astype(np.float64)
    if len(piece) < 2400:
        raise ValueError("Insufficient local context")
    window = np.hanning(len(piece))
    freq = np.fft.rfftfreq(len(piece), d=1 / 24000)
    power = abs(np.fft.rfft(piece * window)) ** 2
    band = 2 * power[(freq >= 250) & (freq < 4000)].sum() / (len(piece) * window.dot(window))
    if band <= 1e-15:
        raise ValueError("Missing local speech-band power")
    reference = float(10 * np.log10(band))
    profile = float(10 * np.log10(np.mean(10 ** (np.array(event["profile_dbfs"]) / 10))))
    return {
        "samples": len(piece),
        "reference_dbfs": reference,
        "peak_relative_db": event["peak_dbfs"] - reference,
        "profile_relative_db": profile - reference,
        "peak_minus_profile_db": event["peak_dbfs"] - profile,
    }


def summarize(rows):
    if not rows:
        raise ValueError("Missing observations")
    result = {"count": len(rows), "positions": len({(r["family"], r["index"]) for r in rows})}
    for key in KEYS:
        groups = defaultdict(list)
        for r in rows:
            groups[r["family"]].append(r["native"][key] - r["provider"][key])
        delta = [np.median(g) for g in groups.values()]
        result[key] = {
            "families": len(delta),
            "native_higher": int(np.count_nonzero(np.array(delta) > 0)),
            "delta": float(np.median(delta)),
        }
    return result


def run(args):
    audit = read_pinned(args.measurements, args.measurements_sha256)
    pairs = index_by(read_rows(args.paired, "paired.jsonl", audit["paired_manifest_sha256"]), "id")
    takes = index_by(read_rows(args.corpus, "takes.jsonl", audit["manifest_sha256"]), "id")
    rows, cache, keys = [], {}, set()
    for row in audit["observations"]:
        i = row["index"]
        pair = pairs[row["pair"]]
        take = takes[pair["provider"]["id"]]
        item = pair["words"][i]
        key = (row["pair"], i)
        if (
            key in keys
            or item["index"] != i
            or not item["lexical_eligible"]
            or item["word"] != row["word"]
            or pair["family"] != row["family"]
            or pair["split"] != "train"
            or take["split"] != "train"
            or take["sha256"] != pair["provider"]["sha256"]
            or not take["synthetic"]
        ):
            raise ValueError("Unexpected training word")
        keys.add(key)
        result = {k: row[k] for k in ("pair", "index", "word", "family", "initial")}
        for name, source, root in (("provider", take, args.corpus), ("native", pair["native"], args.paired)):
            pin = source["sha256"]
            if pin not in cache:
                audio = checked_audio(root, source["file"], pin)
                cache[pin] = audio, high_power(audio)
            audio, features = cache[pin]
            span = item[name + "_span"]
            event, error = locate(features, span)
            if error or event != row[name]:
                raise ValueError("Cannot reproduce peak measurement")
            result[name] = level(audio, event, span)
        rows.append(result)
    if len(rows) + len(audit["missing"]) != sum(w["lexical_eligible"] for p in pairs.values() for w in p["words"]):
        raise ValueError("Changed denominator")
    internal = [r for r in rows if r["index"]]
    write_json(
        args.out,
        {
            "scope": "Native minus provider, paired within each training observation, median within family then across families. A 200 ms Hann reference centered on the CTC onset is shortened only at recording edges.",
            "code_sha256": digest(Path(__file__)),
            "measurements_sha256": args.measurements_sha256,
            "missing": audit["missing"],
            "first": summarize([r for r in rows if not r["index"]]),
            "internal": summarize(internal),
            "internal_by_initial": {
                k: summarize([r for r in internal if r["initial"] == k])
                for k in sorted({r["initial"] for r in internal})
            },
            "observations": rows,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("paired", "corpus", "measurements", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--measurements-sha256", required=True)
    run(cli.parse_args())
