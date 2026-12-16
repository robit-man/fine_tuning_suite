"""Compare matched word starts after fixed-schedule native component swaps."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from admit_whisper_word_pairs import supported_words
from audit_chunk_seams import pcm16
from audit_generated_grade_onsets import MEASUREMENTS
from audit_opening_breath import digest, read_pinned, write_json
from audit_word_onset_texture import local_band_power, measure
from compare_native_expression import read_clocks


ARMS = ("guard", "candidate", "code", "residual")


def hybrid_onsets(text, path, checksum, ctc, whisper):
    if not checksum == ctc["hash"] == whisper["input_sha256"]:
        raise ValueError("Hybrid word clocks point to different original PCM")
    audio = pcm16(path, checksum)
    bands = local_band_power(audio)
    result = {}
    for index, span in supported_words(text, ctc, whisper).items():
        metrics = measure(audio, span["ctc"]["start_s"], span["ctc"]["end_s"], *bands)
        if metrics is not None:
            result[index] = metrics
    return result


def compare(root, transfer_path, output):
    capture = root / "codec-probe"
    work = root / "codec-word-clocks"
    aliases = read_pinned(work / "aliases.json", digest(work / "aliases.json"))
    probe = read_pinned(capture / "summary.json", aliases["probe_sha256"])
    transfer = read_pinned(transfer_path, digest(transfer_path))
    lexical = read_pinned(root / "codec-probe-verdict.json", digest(root / "codec-probe-verdict.json"))
    if lexical["probe_sha256"] != aliases["probe_sha256"]:
        raise ValueError("Lexical and acoustic comparisons use different component probes")
    cases = read_pinned(work / "whisper-input.json", digest(work / "whisper-input.json"))["cases"]
    ctc, whisper = read_clocks(work, {case["id"]: case for case in cases}) if cases else ({}, {})
    originals = {row["id"]: row for row in transfer["rows"] if not row["clock_changes"]}
    edits = {row["id"]: row["edits"] for row in lexical["rows"]}
    results = []
    for row in probe["rows"]:
        original = originals[row["script"].removesuffix("-current-high")]
        if (row["arms"]["failed"]["sha256"] != original["candidate_waveform_sha256"]
                or row["arms"]["retained"]["sha256"] != original["guard_waveform_sha256"]):
            raise ValueError("The untouched probe controls changed original PCM")
        measured = {arm: {word["word_index"]: word[arm] for word in original["windows"]}
                    for arm in ("guard", "candidate")}
        for arm in ("code", "residual"):
            alias = aliases["aliases"][f"{row['id']}-{arm}"]
            item = row["arms"][arm]
            pin = item["sha256"]
            if alias["sha256"] != pin or digest(capture / item["file"]) != pin:
                raise ValueError("The hybrid waveform changed")
            if alias["source"] == "previous-exact-pcm":
                matching = [name for name in ("guard", "candidate") if pin == original[f"{name}_waveform_sha256"]]
                if not matching:
                    raise ValueError("The reused clocks must belong to a paired original control")
                measured[arm] = measured[matching[0]]
            else:
                key = alias["clock_id"]
                measured[arm] = hybrid_onsets(row["text"], capture / item["file"], pin, ctc[key], whisper[key])
        common = sorted(set.intersection(*(set(measured[arm]) for arm in ARMS)))
        results.append({"script": original["id"], "style": original["style"], "different_codes": row["different_codes"],
                        "word_edits": edits[row["id"]], "windows": [
                            {"word_index": index, **{arm: measured[arm][index] for arm in ARMS}} for index in common
                        ]})
    if len(results) != len(originals):
        raise ValueError("The probe must account for every matching training schedule")
    summary = {}
    for field in MEASUREMENTS:
        common = [[word[arm][field] for arm in ARMS] for row in results for word in row["windows"]
                  if all(word[arm][field] is not None for arm in ARMS)]
        if common:
            summary[field] = {"paired": len(common), "p95": dict(zip(ARMS, np.quantile(common, .95, axis=0).tolist()))}
    write_json(output, {
        "scope": "Fitting scripts only, with an identical native schedule and byte-exact original control replays.",
        "transfer_sha256": digest(transfer_path), "probe_sha256": aliases["probe_sha256"], "cases": len(results),
        "unchanged_emitted_codes": sum(row["different_codes"] == 0 for row in results), "peaks": summary, "rows": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("root", "transfer", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    compare(args.root, args.transfer, args.out)
