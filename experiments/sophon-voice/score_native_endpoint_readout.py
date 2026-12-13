"""Check frozen endpoint readouts on archived speech with two independent word clocks."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import numpy as np
from scipy.special import expit

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_native_endpoint_readout import lexical_end, native_history
from training_suite.sophon_speech import MARKUP


def probability(history, weights, view):
    _, cursor, frames, previous = history
    def weight(name):
        return weights[f"{view}_{name}"]

    features = cursor
    if view == "cursor_and_frames":
        basis = weight("pca_components").T
        center = weight("pca_mean") @ basis
        scale = np.sqrt(weight("pca_variance"))
        acoustic = (frames @ basis - center) / scale
        past = (previous @ basis - center) / scale
        features = np.column_stack((cursor, acoustic, acoustic - past))
    normalized = (features - weight("mean")) / weight("scale")
    return expit(normalized @ weight("weight").T + weight("bias")).ravel()


def test_prediction(history, stock, lexical_limit, terminal_cue, weights, view, threshold):
    ticks = history[0]
    crossings = np.flatnonzero(probability(history, weights, view) >= threshold)
    endpoint = float(ticks[crossings[0]]) if len(crossings) else stock
    earlier = endpoint < stock
    return {"endpoint_s": endpoint, "shortening_s": stock - endpoint,
            "before_last_word": lexical_limit is not None and endpoint < lexical_limit,
            "unverified_earlier": lexical_limit is None and earlier,
            "terminal_cue_earlier": terminal_cue and earlier}


def run(args):
    source = read_pinned(args.input, args.input_sha256)
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    if ctc["input_sha256"] != args.input_sha256:
        raise ValueError("The independent CTC clock must bind the complete frozen inventory")
    reserve = Path(source["reserve"])
    stock = reserve / "comparison/stock"
    voices = read_pinned(stock / "summary.json", source["native_summary_sha256"])
    scores = read_pinned(reserve / "scores/summary.json", source["score_sha256"])
    voice_sha256 = scores["voice_sha256"]
    native = {row["id"]: row for row in voices["rows"]}
    clocks = {row["parent"]: row for row in ctc["rows"]}
    whisper = {row["id"]: row["arms"]["stock"] for row in scores["rows"]}
    if (len(source["review"]) != len(clocks) or clocks.keys() != native.keys() or native.keys() != whisper.keys()):
        raise ValueError("The endpoint check must preserve every original reserve case")

    candidates = {}
    for receipt, pin in args.readout:
        receipt = Path(receipt)
        readout = read_pinned(receipt, pin)
        if (readout["plan_sha256"] != source["endpoint_plan_sha256"] or readout["voice_sha256"] != voice_sha256):
            raise ValueError("The readout does not match the pinned endpoint training source and conditioning voice")
        path = receipt.parent / "endpoint-readouts.npz"
        if digest(path) != readout["checkpoint_sha256"]:
            raise ValueError("Endpoint readout weights changed after calibration")
        mode = "tail_calibrated" if readout.get("preserve_calibration_tail") else "word_calibrated"
        if mode in candidates:
            raise ValueError(f"Duplicate endpoint readout mode: {mode}")
        with np.load(path, allow_pickle=False) as weight:
            candidates[mode] = (readout, dict(weight))
    if len({report["lookahead"] for report, _ in candidates.values()}) != 1:
        raise ValueError("Readouts must use the same native observation window")
    lookahead = next(iter(candidates.values()))[0]["lookahead"]

    rows = []
    for item in source["review"]:
        key = item["parent"]
        utterance = native[key]
        if len({utterance["waveform_sha256"], item["playback"]["sha256"], clocks[key]["hash"],
                whisper[key]["waveform_sha256"]}) != 1:
            raise ValueError(f"Independent word clocks do not refer to the same original waveform for {key}")
        expected = words(MARKUP.sub("", item["annotation"]))
        limits = [lexical_end(clocks[key], expected), lexical_end({"word_spans": whisper[key]["words"]}, expected)]
        lexical_limit = max(limits) if None not in limits else None
        terminal_text = utterance["tagged_text"]
        terminal_cue = any(mark.group().startswith("[") and not words(MARKUP.sub("", terminal_text[mark.end():]))
                           for mark in MARKUP.finditer(terminal_text))
        history = native_history(utterance, stock / f"{key}.safetensors", lookahead)
        stock_end = utterance["replay_samples"] / 24_000
        outputs = {mode: {view: test_prediction(history, stock_end, lexical_limit, terminal_cue, weight,
                                                 view, metrics["threshold"])
                          for view, metrics in report["views"].items()}
                   for mode, (report, weight) in candidates.items()}
        rows.append({"id": key, "stock_s": stock_end, "word_clock_s": limits, "terminal_cue": terminal_cue, "modes": outputs})

    summary = {}
    for mode, (report, _) in candidates.items():
        summary[mode] = {}
        for view in report["views"]:
            decisions = [row["modes"][mode][view] for row in rows]
            shorter = [row["shortening_s"] for row in decisions if row["shortening_s"] > 0]
            summary[mode][view] = {
                "earlier": len(shorter), "median_shortening_s": median(shorter) if shorter else None,
                **{name: sum(row[name] for row in decisions)
                   for name in ("before_last_word", "unverified_earlier", "terminal_cue_earlier")},
            }
    write_json(args.out, {"scope": "Component endpoint forecasts on independent archive frames and untouched PCM",
                          "inputs_sha256": args.input_sha256, "ctc_sha256": args.ctc_sha256,
                          "readouts_sha256": {str(path): pin for path, pin in args.readout}, "clips": len(rows),
                          "two_clock_clips": sum(None not in row["word_clock_s"] for row in rows),
                          "terminal_cue_clips": sum(row["terminal_cue"] for row in rows), "summary": summary, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("input", "ctc", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("input-sha256", "ctc-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--readout", nargs=2, action="append", metavar=("REPORT", "SHA256"), required=True)
    run(parser.parse_args())
