"""Measure quiet PCM inside discrepant clock intervals without changing either clock."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import numpy as np
import soundfile

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_segment_pause import keyed_word_spans


THRESHOLDS_DB = (-25, -30, -35)


def quiet_run(signal, rate, lo, hi):
    step = rate // 100
    complete = len(signal) // step
    if not complete:
        raise ValueError("The original recording lacks complete 10 ms samples")
    rms = np.sqrt(np.mean(signal[:complete * step].reshape(complete, step) ** 2, axis=1))
    reference = float(np.quantile(rms, .9))
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("The original recording lacks measurable active speech")
    start, end = max(0, int(np.ceil(lo * rate / step))), min(complete, int(np.floor(hi * rate / step)))
    result = {}
    for threshold in THRESHOLDS_DB:
        mask = rms[start:end] <= reference * 10 ** (threshold / 20)
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        result[str(threshold)] = int(max(edges[1::2] - edges[::2], default=0)) * step * 1000 / rate
    return result


def audit(args):
    manifest, ctc, whisper = (read_pinned(getattr(args, name), getattr(args, f"{name}_sha256"))
                              for name in ("manifest", "ctc", "whisper"))
    clocks = keyed_word_spans(manifest, ctc, whisper)
    rows = []
    for source in manifest["review"]:
        key = source["parent"]
        path = args.manifest.parent / source["playback"]["file"]
        if digest(path) != source["playback"]["sha256"]:
            raise ValueError("The measured audio changed after recognition")
        signal, rate = soundfile.read(path, dtype="float64")
        if signal.ndim != 1:
            raise ValueError("Expected monaural waveform")
        for cut in source["boundaries"]:
            index = cut["right_word"]
            times = {}
            for name, anchors in clocks[key].items():
                if index - 1 in anchors and index in anchors:
                    times[name] = (anchors[index - 1]["end_s"], anchors[index]["start_s"])
            if times.keys() != {"ctc", "whisper"}:
                continue
            lo, hi = times["ctc"]
            wlo, whi = times["whisper"]
            if hi - lo >= .250 and abs(whi - wlo) <= .001:
                rows.append({"source": key, "boundary": cut, "clock_intervals_s": times,
                             "quiet_inside_ctc_interval_ms": quiet_run(signal, rate, lo, hi)})
    summary = {}
    for threshold in map(str, THRESHOLDS_DB):
        durations = [row["quiet_inside_ctc_interval_ms"][threshold] for row in rows]
        summary[threshold] = {"quiet_at_least_250_ms": sum(value >= 250 for value in durations),
                              "median_quiet_ms": median(durations) if durations else None}
    write_json(args.out, {
        "scope": "Acoustic evidence inside the original CTC interval when Whisper reports adjacent timestamps. This does not replace either word clock.",
        "inputs": {name: getattr(args, f"{name}_sha256") for name in ("manifest", "ctc", "whisper")},
        "registered_boundaries": sum(len(row["boundaries"]) for row in manifest["review"]),
        "disagreements": len(rows), "threshold_summary": summary, "cases": rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("manifest", "ctc", "whisper"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    audit(parser.parse_args())
