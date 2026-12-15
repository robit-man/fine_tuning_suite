"""Compare spoken content on exact English/Mandarin replays, including individual regressions."""

import unicodedata
from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from confirm_four_affect_strength import clock_transcripts

from training_suite.evals.transcription import word_error_counts
from training_suite.sophon_speech import MARKUP


def stage(source, pin, root, arm):
    renders = read_pinned(source, pin)
    if arm not in renders["arms"] or not all(arm in row["arms"] for row in renders["rows"]):
        raise ValueError("The requested arm must be present throughout the pinned render manifest")
    root.mkdir(mode=0o700)
    (root / "audio").mkdir()
    cases = []
    for row in renders["rows"]:
        entry = row["arms"][arm]
        key = row["id"]
        if (
            Path(entry["file"]).name != entry["file"]
            or Path(key).name != key
            or row["language"] not in {"en", "zh"}
            or row["stock_sha256"] != row["arms"]["stock"]["sha256"]
        ):
            raise ValueError("Expected registered scheduled captures")
        wav = source.parent / entry["file"]
        if digest(wav) != entry["sha256"]:
            raise ValueError("Changed scheduled WAV")
        file = "audio/" + entry["file"]
        (root / file).hardlink_to(wav)
        cases.append(
            {
                "id": key,
                "file": file,
                "text": " ".join(MARKUP.sub("", row["text"]).split()),
                "language": row["language"],
                "samples": row["samples"],
                "waveform_sha256": entry["sha256"],
                "stock_sha256": row["stock_sha256"],
                "width": row["width"],
                "max_arrival_gap_ms": None,
            }
        )
    if not cases or len({r["id"] for r in cases}) != len(cases):
        raise ValueError("Empty panel or repeated utterance")
    write_json(root / "whisper-input.json", {"source_sha256": pin, "arm": arm, "cases": cases})
    write_json(
        root / "ctc-input.json",
        {
            "source_sha256": pin,
            "review": [
                {
                    "parent": r["id"],
                    "speaker": "default-clone",
                    "review_stratum": "native-content",
                    "annotation": r["text"],
                    "playback": {"file": r["file"], "sha256": r["waveform_sha256"]},
                }
                for r in cases
                if r["language"] == "en"
            ],
        },
    )


def lexical(text, transcript, language):
    if language == "zh":

        def characters(s):
            return " ".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())

        text, transcript = characters(text), characters(transcript)
    elif language != "en":
        raise ValueError("Unsupported language")
    return word_error_counts(text, transcript)


def score(args):
    root = args.root
    ctc = read_pinned(root / "ctc/summary.json", args.ctc_sha256)
    whisper = read_pinned(root / "whisper.json", args.whisper_sha256)
    path = root / "whisper-input.json"
    if (
        whisper["catalog_sha256"] != digest(path)
        or ctc["input_sha256"] != digest(root / "ctc-input.json")
        or ctc["aligner_sha256"] != args.aligner_sha256
        or whisper["asr_model_sha256"] != args.asr_sha256
        or whisper["temperature_fallback"]
        or whisper["compute_type"] != "int8"
        or ctc["device"] != "cpu"
        or whisper["device"] != "cpu"
    ):
        raise ValueError("Require exact frozen CPU transcription evidence")
    catalog = read_pinned(path, whisper["catalog_sha256"])
    clips = {r["id"]: r for r in catalog["cases"]}
    if len(clips) != len(catalog["cases"]) or not clips:
        raise ValueError("Duplicate or missing catalog entries")
    clocks = {
        "whisper": clock_transcripts(whisper, clips, "whisper"),
        "ctc": clock_transcripts(ctc, {k: v for k, v in clips.items() if v["language"] == "en"}, "ctc"),
    }
    for key, clip in clips.items():
        clip["results"] = {}
        for name, transcripts in clocks.items():
            if key in transcripts:
                text = transcripts[key]
                edits, total = lexical(clip["text"], text, clip["language"])
                clip["results"][name] = {"transcript": text, "edits": edits, "reference": total}
    write_json(
        root / "content-score.json",
        {
            "arm": catalog["arm"],
            "source_sha256": catalog["source_sha256"],
            "ctc_sha256": args.ctc_sha256,
            "whisper_sha256": args.whisper_sha256,
            "aligner_sha256": args.aligner_sha256,
            "asr_sha256": args.asr_sha256,
            "cases": list(clips.values()),
        },
    )


def compare(a, b):
    if any(a[k] != b[k] for k in ("aligner_sha256", "asr_sha256")):
        raise ValueError("Recognizer changed")
    summary = {}
    seen = set()
    for left, right in zip(a["cases"], b["cases"], strict=True):
        key = left["id"]
        if (
            key in seen
            or any(left[k] != right[k] for k in ("id", "language", "text", "stock_sha256", "width", "samples"))
            or left["results"].keys() != right["results"].keys()
        ):
            raise ValueError("Different panel, reference or stock waveform")
        seen.add(key)
        lang = left["language"]
        for name, result in left["results"].items():
            other = right["results"][name]
            for entry in (result, other):
                if lexical(left["text"], entry["transcript"], lang) != (entry["edits"], entry["reference"]):
                    raise ValueError("Unreproducible lexical edits")
            group = "readings" if key.startswith("matched-human-") else "cues"
            totals = summary.setdefault(
                f"{lang}-{group}-{name}",
                {"takes": 0, "reference": 0, "before": 0, "after": 0, "worse": [], "better": []},
            )
            totals["takes"] += 1
            totals["reference"] += result["reference"]
            totals["before"] += result["edits"]
            totals["after"] += other["edits"]
            if result["edits"] != other["edits"]:
                totals["worse" if result["edits"] < other["edits"] else "better"].append(key)
    if not seen:
        raise ValueError("Empty comparison")
    return summary


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    prep = actions.add_parser("stage")
    prep.add_argument("--arm", required=True)
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--source-sha256", required=True)
    judge = actions.add_parser("score")
    for p in (prep, judge):
        p.add_argument("--root", type=Path, required=True)
    for key in ("ctc", "whisper", "aligner", "asr"):
        judge.add_argument("--" + key + "-sha256", required=True)
    pair = actions.add_parser("compare")
    for name in ("before", "after"):
        pair.add_argument("--" + name, type=Path, required=True)
        pair.add_argument("--" + name + "-sha256", required=True)
    pair.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "stage":
        stage(args.source, args.source_sha256, args.root, args.arm)
    elif args.action == "score":
        score(args)
    else:
        summary = compare(read_pinned(args.before, args.before_sha256), read_pinned(args.after, args.after_sha256))
        write_json(
            args.out,
            {
                "before_sha256": args.before_sha256,
                "after_sha256": args.after_sha256,
                "scope": "English word edits and Mandarin character edits. Repeated cue versions share script families.",
                "summary": summary,
            },
        )
