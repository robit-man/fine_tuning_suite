"""Build digest-bound recognizer inputs and score native lexical target reconstructions."""

import argparse
from collections import Counter
from pathlib import Path

from audit_guarded_openings import opening
from audit_opening_breath import digest, read_pinned, words, write_json
from inspect_talker_lexical_edits import min_edits


def stage(args, selection, manifest):
    w, c = [], []
    for row in manifest["rows"]:
        case = selection[row["id"]]
        human = case["human_wav"]
        source = args.corpus / human["path"]
        if digest(source) != human["sha256"]:
            raise ValueError(f"human waveform changed for {row['id']}")
        name = f"{row['id']}-human.wav"
        (args.audio / name).hardlink_to(source)
        for arm, audio in {**row["arms"], "human": {**human, "file": name, "samples": human["frames"]}}.items():
            key = f"{row['id']}-{arm}"
            path = args.audio / audio["file"]
            if digest(path) != audio["sha256"]:
                raise ValueError(f"waveform differs from its native capture for {key}")
            w.append({"id": key, "file": audio["file"], "text": row["reference"], "language": "en",
                      "waveform_sha256": audio["sha256"], "samples": audio["samples"], "max_arrival_gap_ms": None})
            c.append({"parent": key, "review_stratum": arm, "speaker": case["speaker"],
                      "annotation": row["reference"], "playback": {"file": audio["file"], "sha256": audio["sha256"]}})
    write_json(args.audio / "whisper-catalog.json", {"cases": w})
    write_json(args.audio / "ctc-catalog.json", {"review": c})


def summarize(args, selection, manifest):
    whisper = read_pinned(args.whisper, args.whisper_sha256)
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    fit = read_pinned(args.fit, manifest["fit_summary_sha256"])
    if (whisper["catalog_sha256"] != digest(args.audio / "whisper-catalog.json")
            or ctc["input_sha256"] != digest(args.audio / "ctc-catalog.json")):
        raise ValueError("lexical scores came from a different waveform catalog")
    w = {row["id"]: row for row in whisper["rows"]}
    c = {row["parent"]: row for row in ctc["rows"]}
    targets = {item["id"]: item["arms"] for item in fit["rows"]}
    records = []
    totals = {}
    for row in manifest["rows"]:
        case = selection[row["id"]]
        reference = words(row["reference"])
        result = {"id": row["id"], "split": row["split"], "role": row["role"],
                  "speaker": case["speaker"], "pair": case["pair_id"], "arms": {}}
        for arm, audio in {**row["arms"], "human": case["human_wav"]}.items():
            key = f"{row['id']}-{arm}"
            if audio["sha256"] != w[key]["input_sha256"] or audio["sha256"] != c[key]["hash"]:
                raise ValueError(f"recognizer waveform identity changed for {key}")
            if reference != words(w[key]["reference"]) or reference[:2] != c[key]["expected_prefix"]:
                raise ValueError(f"recognizer changed the expected lexical target for {key}")
            wr, cr = w[key]["transcript"], c[key]["decoded"]
            wt, ct = words(wr), words(cr)
            opening_results = [opening(reference, observed) for observed in (wr, cr)]
            record = {"both_first_word": all(check["status"] == "first_word" for check in opening_results),
                      "neither_recovers_reference_words": not any(check["any_reference_word"] for check in opening_results),
                      "neither_emits_words": not (wt or ct),
                      "whisper": wr, "ctc": cr, "reference_words": len(reference),
                      "whisper_edits": len(min_edits(reference, wt)),
                      "ctc_edits": len(min_edits(reference, ct))}
            native = targets[row["id"]].get(arm)
            if native:
                record.update({name: native[name] for name in (
                    "first_word_codes", "first_word_code_exact", "codes", "code_exact")})
            result["arms"][arm] = record
            for subset in ("all", row["split"], row["role"]):
                counts = totals.setdefault(subset, {}).setdefault(arm, Counter())
                counts["clips"] += 1
                counts.update({name: int(value) for name, value in record.items() if type(value) in {int, bool}})
        records.append(result)
    write_json(args.out, {
        "scope": "Human-code inverse fitting on each original utterance. Reconstructed speech is an oracle, not free generation.",
        "totals": totals, "cases": records,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("stage", "score"))
    for name in ("selection", "audio", "corpus"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("selection-sha256", "audio-sha256"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("whisper", "ctc", "fit", "out"):
        parser.add_argument(f"--{name}", type=Path)
    for name in ("whisper-sha256", "ctc-sha256"):
        parser.add_argument(f"--{name}")
    inputs = parser.parse_args()
    selected = read_pinned(inputs.selection, inputs.selection_sha256)
    rendered = read_pinned(inputs.audio / "manifest.json", inputs.audio_sha256)
    lookup = {row["id"]: row for row in selected["cases"]}
    if lookup.keys() != {row["id"] for row in rendered["rows"]}:
        raise ValueError("rendered clips and original target panel differ")
    (stage if inputs.phase == "stage" else summarize)(inputs, lookup, rendered)
