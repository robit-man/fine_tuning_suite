"""Locate training contrasts on fixed 20 ms intervals relative to each side's CTC start."""

from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

import audit_burst_contrasts as contrasts
import label_transition_context as context
import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from compare_eleven_word_boundaries import read_rows

CLOCK = range(-60, 80, 20)
MEASURES = ("high_over_context", "high_over_frame")


def intervals(audio, span, reference):
    a, b = (round(span["ctc"][k] * 24000) for k in ("start_s", "end_s"))
    if not 0 <= a < b:
        raise ValueError("Invalid span")
    result = {}
    window = np.hanning(480)
    for ms in CLOCK:
        start = a + ms * 24
        end = start + 480
        if start < 0 or end > min(b, len(audio)):
            result[ms] = None
            continue
        power = 2 * np.abs(np.fft.rfft(audio[start:end] * window)) ** 2 / (480 * window.dot(window))
        # 50 Hz bin centers. Keep the 4 kHz bin on the high side.
        high, speech = power[80:201].sum(), power[5:80].sum()
        if min(high, speech) <= 1e-15:
            result[ms] = None
            continue
        result[ms] = {
            "high_over_context": float(10 * np.log10(high) - reference),
            "high_over_frame": float(10 * np.log10(high / speech)),
        }
    return result


def human_reader(root, pin):
    labels = read_pinned(root / "labels.json", pin)
    plan = read_pinned(root / "plan.json", labels["plan_sha256"])
    inputs = read_pinned(root / "inputs.json", plan["inputs_sha256"])

    def load(name):
        spec = inputs[name]
        return read_pinned(Path(spec["path"]), spec["sha256"])

    scripts = load("plan")["references"]
    ctc = {k: context.index_by(load(k + "_ctc")["rows"], "parent") for k in ("native", "human")}
    asr = {
        "native": context.index_by([r for r in load("native_whisper")["rows"] if r["role"] == "ordinary"], "id"),
        "human": context.index_by(load("human_whisper")["rows"], "parent"),
    }

    @lru_cache(maxsize=8)
    def item(role, take, family):
        entry = ctc[role][take]
        spans = context.admitted(scripts[family]["text"], entry, asr[role][take])
        wave, _ = context.from_clock(inputs, role, entry)
        return wave, spans

    def read(row, role):
        family = row["family"]
        wave, spans = item(role, family if role == "native" else row["pair"], family)
        return wave, spans[row["index"]]

    return read


def provider_reader(corpus, archive, parent):
    pairs = context.index_by(read_rows(archive, "paired.jsonl", parent["paired_manifest_sha256"]), "id")
    takes = context.index_by(read_rows(corpus, "takes.jsonl", parent["manifest_sha256"]), "id")

    @lru_cache(maxsize=8)
    def item(key, role):
        pair = pairs[key]
        source = pair["native"] if role == "native" else takes[pair["provider"]["id"]]
        return context.checked_audio(archive if role == "native" else corpus, source["file"], source["sha256"])

    def read(row, role):
        key = row["pair"]
        return item(key, role), pairs[key]["words"][row["index"]][role + "_span"]

    return read


def analyze(rows, reference, read):
    output = []
    for i, row in enumerate(rows, 1):
        built = {k: row[k] for k in ("pair", "index", "word", "initial", "family")}
        for role in ("native", reference):
            audio, span = read(row, role)
            built[role] = intervals(audio, span, row[role]["reference_dbfs"])
        output.append(built)
        if i % 50 == 0 or i == len(rows):
            print(f"{reference} {i}/{len(rows)}", flush=True)
    summaries = {}
    for ms in CLOCK:
        valid = [
            {**r, reference: r[reference][ms], "native": r["native"][ms]}
            for r in output
            if r[reference][ms] and r["native"][ms]
        ]
        info = contrasts.compare(valid, reference, MEASURES)
        info["unmeasured"] = len(rows) - len(valid)
        summaries[ms] = info
    return {"observations": output, "summary": summaries}


def run(args):
    root = args.root
    pins = read_pinned(root / "controls.json", args.controls_sha256)
    human = read_pinned(root / "human.json", pins["human_sha256"])
    provider = read_pinned(root / "levels.json", pins["provider_sha256"])
    sources = read_pinned(root / "pairs.json", provider["measurements_sha256"])
    data = {
        "provider": analyze(
            provider["observations"], "provider", provider_reader(root / "extracted", args.paired, sources)
        ),
        "human": analyze(human["observations"], "human", human_reader(args.context, human["labels_sha256"])),
    }
    write_json(
        args.out,
        {
            "code_sha256": digest(Path(__file__)),
            "comparison_code_sha256": digest(Path(contrasts.__file__)),
            "controls_sha256": args.controls_sha256,
            "metrics": MEASURES,
            "scope": "Training only. Nonoverlapping 20 ms Hann windows on each CTC clock, ending no later than the CTC word end. Use the within-take vowel versus consonant contrast at +20 to +40 ms as primary. Full intervals only.",
            "groups": data,
            "supports_followup": all(v["summary"][20]["majority"] for v in data.values()),
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("root", "paired", "context", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--controls-sha256", required=True)
    run(cli.parse_args())
