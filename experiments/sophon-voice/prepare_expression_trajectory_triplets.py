"""Join existing prosody labels into same-speaker neutral, light and strong triples."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from tarfile import open as open_tar

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.training.sophon_voice.data import transcript_digest


def read_archive(path, token):
    if digest(path) != token:
        raise ValueError(f"Archived expression corpus changed: {path}")
    with open_tar(path, "r:*") as archive:
        takes = [json.loads(line) for line in archive.extractfile("takes.jsonl")]
        marks = defaultdict(dict)
        for line in archive.extractfile("prosody.jsonl"):
            item = json.loads(line)
            if item["index"] in marks[item["id"]]:
                raise ValueError("Duplicate word trajectory label")
            marks[item["id"]][item["index"]] = item
        pending = {take["file"]: take for take in takes}
        if len(pending) != len(takes):
            raise ValueError("Multiple labels reference one original waveform")
        for member in archive:
            take = pending.pop(member.name, None)
            if take is None:
                continue
            source = archive.extractfile(member) if member.isfile() else None
            if (
                not take["synthetic"] or take["split"] != "train" or source is None
                or hashlib.sha256(source.read()).hexdigest() != take["sha256"]
            ):
                raise ValueError(f"Changed source waveform or training split for {take['id']}")
            take["archive"] = str(path)
            take["archive_sha256"] = token
        if pending:
            raise ValueError(f"Original audio is missing from {path}")
    return takes, marks


def duration_ms(take, index, clock):
    label = take["words"][index]
    if label["index"] != index:
        raise ValueError("Invalid original token duration index")
    bounds = label.get("alignment")
    if bounds is None:
        return None
    if clock == "ctc":
        start, stop = bounds[clock]["start_s"], bounds[clock]["end_s"]
    else:
        start, stop = bounds[clock]
    return (stop - start) * 1000


def duration_changes(neutral, light, strong, index, clock):
    zero, first, last = (duration_ms(take, index, clock) for take in (neutral, light, strong))
    if zero is None:
        return [None, None, None]
    return [0., round(first - zero, 2) if first is not None else None,
            round(last - zero, 2) if last is not None else None]


def voiced_targets(light, strong, neutral, marks):
    low, high = marks[light["id"]], marks[strong["id"]]
    selected = []
    for index in sorted(low.keys() & high.keys()):
        a, b = low[index], high[index]
        if (a["plain"] != neutral["id"] or b["plain"] != neutral["id"]
                or a["word"] != b["word"] or a["relative_word"] != b["relative_word"]):
            raise ValueError("Graded word and plain-source registration do not match")
        if a["excluded"] or b["excluded"] or a["paired_weight"] <= 0 or b["paired_weight"] <= 0:
            continue
        selected.append({
            "index": index, "word": a["word"], "relative_word": a["relative_word"],
            "pitch_change_st": [0., a["pitch_delta_st"], b["pitch_delta_st"]],
            "periodicity_change_db": [0., a["hnr_delta_db"], b["hnr_delta_db"]],
            "duration_change_ms": {
                clock: duration_changes(neutral, light, strong, index, clock)
                for clock in ("ctc", "whisper")
            },
        })
    return selected


def package(archives, panel, excluded):
    takes, marks = {}, {}
    audio = set()
    for path, checksum in archives:
        local_takes, local_words = read_archive(path, checksum)
        for row in local_takes:
            if row["id"] in takes or row["sha256"] in audio:
                raise ValueError("Duplicate source clip across graded expression archives")
            takes[row["id"]] = row
            audio.add(row["sha256"])
        if marks.keys() & local_words.keys():
            raise ValueError("Duplicate word labels across expression archives")
        marks.update(local_words)
    if not takes:
        raise ValueError("No verified expression audio")
    by_script = defaultdict(list)
    for item in takes.values():
        by_script[item["script_family"], item["speaker"]].append(item)
    records = []
    for (family, speaker), group in sorted(by_script.items()):
        plain = [row for row in group if not row["requested_strength"]]
        controls = sorted((row for row in group if row["requested_strength"]), key=lambda row: row["requested_strength"])
        if len(plain) != 1 or len(controls) != 2 or len({row["text"] for row in group}) != 1:
            raise ValueError(f"Expected one plain and two same-text directed controls for {family}/{speaker}")
        neutral, light, strong = plain[0], *controls
        if light["requested_style"] != strong["requested_style"] or not 0 < light["requested_strength"] < strong["requested_strength"]:
            raise ValueError("Expected two ordered strengths of the same requested direction")
        text_digest = transcript_digest(neutral["text"])
        reason = (
            "registered_evaluation_text" if text_digest in excluded else
            "transcript_disagreement" if not all(row["lexical_exact_both"] for row in group) else None
        )
        words = [] if reason else voiced_targets(light, strong, neutral, marks)
        if not reason and not words:
            reason = "no_word_supported_at_both_strengths"
        records.append({
            "family": family, "speaker": speaker, "style": light["requested_style"],
            "text": neutral["text"], "text_sha256": text_digest, "excluded_reason": reason,
            "takes": [
                {key: row[key] for key in ("id", "archive", "archive_sha256", "file", "sha256",
                                          "lexical_exact_both", "requested_strength", "listening")}
                for row in (neutral, light, strong)
            ],
            "word_targets": words, "weight": 0.,
        })
    eligible = [row for row in records if row["excluded_reason"] is None]
    speaker_support = Counter((row["style"], row["speaker"]) for row in eligible)
    style_speakers = Counter(style for style, _ in speaker_support)
    if not eligible:
        raise ValueError("No source triplet passed joint lexical and voiced-word admission")
    for row in eligible:
        style = row["style"]
        row["weight"] = 1 / (len(style_speakers) * style_speakers[style] * speaker_support[style, row["speaker"]])
    return {
        "scope": "Synthetic training only. Requested intensity remains separate from listener evidence and measured motion.",
        "evaluation_panel_sha256": panel, "takes": len(takes), "triplets": len(records),
        "eligible_triplets": len(eligible), "excluded": dict(Counter(
            row["excluded_reason"] for row in records if row["excluded_reason"]
        )),
        "styles": dict(Counter(row["style"] for row in eligible)),
        "eligible_words": sum(len(row["word_targets"]) for row in eligible),
        "rows": records,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="append", nargs=2, required=True, metavar=("PATH", "SHA256"))
    parser.add_argument("--excluded-panel", type=Path, required=True)
    parser.add_argument("--excluded-panel-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    panel = read_pinned(args.excluded_panel, args.excluded_panel_sha256)
    excluded = {transcript_digest(row["text"]) for row in panel["cases"].values()}
    result = package([(Path(path).resolve(), sha) for path, sha in args.archive], args.excluded_panel_sha256, excluded)
    write_json(args.out, result)
