"""Check whether recognizer disagreements coincide with changed PCM. Keep every original verdict."""

import re
from argparse import ArgumentParser
from difflib import SequenceMatcher
from pathlib import Path

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from label_transition_context import index_by
from score_e2_content import compare

RATE = 24000
GUARD = RATE // 10


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def trace(row, clock, case):
    spans = row["words" if clock == "whisper" else "word_spans"]
    if row["input_sha256" if clock == "whisper" else "hash"] != case["waveform_sha256"]:
        raise ValueError("Mismatched recognizer audio")
    timed = []
    for span in spans:
        a, b = [round(span[k] * RATE) for k in ("start_s", "end_s")]
        if a < 0 or b < a:
            raise ValueError("Invalid times")
        timed.extend((token, a, b) for token in tokens(span["word"]))
    if [t[0] for t in timed] != tokens(case["results"][clock]["transcript"]):
        raise ValueError("Unaccounted transcript tokens")
    return timed


def locate(left, right, changed):
    edits = []
    matcher = SequenceMatcher(None, [x[0] for x in left], [x[0] for x in right], autojunk=False)
    for kind, i, j, k, n in matcher.get_opcodes():
        if kind == "equal":
            continue
        spans = left[i:j] + right[k:n]
        start = min(x[1] for x in spans)
        stop = max(x[2] for x in spans)
        if not 0 <= start < stop <= len(changed):
            raise ValueError("Unscorable disagreement interval")
        edits.append(
            {
                "before": [x[0] for x in left[i:j]],
                "after": [x[0] for x in right[k:n]],
                "start": start,
                "stop": stop,
                "samples_changed": int(changed[start:stop].sum()),
                "guarded_changed": int(changed[max(0, start - GUARD) : stop + GUARD].sum()),
            }
        )
    return edits


def run(root, split, pin):
    summary = read_pinned(root / (split + "-summary.json"), pin)
    p = root / split
    evidence = {}
    clocks = {}
    for arm in ("stock", "low", "wide"):
        directory = p / ("native-" + arm)
        data = read_pinned(directory / "content-score.json", summary["word_pins"][arm])
        if data["source_sha256"] != summary["recognition_sha256"] or data["arm"] != arm or len(data["cases"]) != 32:
            raise ValueError("Wrong comparison")
        evidence[arm] = data
        clocks[arm] = {}
        for name, source, key in (("ctc", "ctc/summary.json", "parent"), ("whisper", "whisper.json", "id")):
            clocks[arm][name] = index_by(read_pinned(directory / source, data[name + "_sha256"])["rows"], key)
    results = []
    for arm in ("low", "wide"):
        if compare(evidence["stock"], evidence[arm]) != summary["arms"][arm]["words"]:
            raise ValueError("Changed verdict")
        for left, right in zip(evidence["stock"]["cases"], evidence[arm]["cases"], strict=True):
            key = left["id"]
            if Path(key).name != key:
                raise ValueError("Unsafe key")
            before = pcm16(p / f"{key}-stock.wav", left["waveform_sha256"])
            after = pcm16(p / f"{key}-{arm}.wav", right["waveform_sha256"])
            if len(before) != len(after) or len(before) != left["samples"]:
                raise ValueError("Clock drift")
            changed = before != after
            for clock in ("ctc", "whisper"):
                a = trace(clocks["stock"][clock][key], clock, left)
                b = trace(clocks[arm][clock][key], clock, right)
                edits = locate(a, b, changed)
                if edits:
                    results.append(
                        {
                            "id": key,
                            "arm": arm,
                            "recognizer": clock,
                            "changes": edits,
                            "edit_delta": right["results"][clock]["edits"] - left["results"][clock]["edits"],
                            "changed_samples": int(changed.sum()),
                        }
                    )
    write_json(
        root / (split + "-locality.json"),
        {
            "summary_sha256": pin,
            "code_sha256": digest(Path(__file__)),
            "rate": RATE,
            "guard": GUARD,
            "comparisons": 128,
            "differences": results,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--split", choices=("validation", "held"), required=True)
    cli.add_argument("--summary-sha256", required=True)
    args = cli.parse_args()
    run(args.root, args.split, args.summary_sha256)
