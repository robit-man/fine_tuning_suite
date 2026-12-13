"""Score complete directed lab captures against the frozen spoken text."""

from argparse import ArgumentParser
from collections import Counter
from datetime import date
from math import ceil
from pathlib import Path
import re
from statistics import median
import wave

from audit_opening_breath import digest, read_pinned, words, write_json
from training_suite.evals.transcription import word_error_rate
from training_suite.sophon_speech import MARKUP
from voice_parity_requests import phosphor_requests


OPENING_DESCRIPTION = re.compile(r"^\s*(?:\*(?!\*)\s*\(?([^*]+?)\)?\s*\*(?!\*)|\(([^()]+)\))")


def load_capture(args):
    panel = read_pinned(args.registration, args.registration_sha256)
    capture = read_pinned(args.capture, args.capture_sha256)
    if capture["registration_sha256"] != args.registration_sha256 or capture["capture_scope"] != "registered-directed":
        raise ValueError("The directed capture must bind the frozen parity registration")
    plan = read_pinned(args.capture.parent / "request-plan.json", capture["request_plan_sha256"])
    if plan != phosphor_requests(panel, args.registration_sha256, capture["comparison_route"]):
        raise ValueError("The capture used a different directed request")
    if [take["case"] for take in capture["attempts"]] != [item["case"] for item in plan["requests"]]:
        raise ValueError("Keep one indexed attempt for every registered case, including failures")
    for take, item in zip(capture["attempts"], plan["requests"], strict=True):
        if take["text"] != item["text"] or take["controls"]["registered_request"] != item["payload"]:
            raise ValueError(f"Attempt changed the frozen request for {take['case']}")
    return panel, capture


def stage(args):
    _, capture = load_capture(args)
    args.out.mkdir(mode=0o700)
    ctc, whisper = [], []
    for take in capture["attempts"]:
        if "error" in take:
            continue
        key = take["case"]
        origin = (args.capture.parent / take["file"]).resolve()
        if not origin.is_relative_to(args.capture.parent.resolve()) or digest(origin) != take["sha256"]:
            raise ValueError(f"Original PCM changed for {key}")
        with wave.open(str(origin), "rb") as stream:
            if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth(), stream.getnframes()) != (
                    24000, 1, 2, take["samples"]):
                raise ValueError(f"Capture geometry changed for {key}")
        destination = args.out / origin.name
        destination.hardlink_to(origin)
        ctc.append({"parent": key, "speaker": capture["voice_id"], "review_stratum": "directed",
                    "annotation": take["text"], "playback": {"file": destination.name, "sha256": take["sha256"]}})
        whisper.append({"id": key, "file": destination.name, "waveform_sha256": take["sha256"], "text": take["text"],
                        "samples": take["samples"], "language": "en", "max_arrival_gap_ms": None})
    write_json(args.out / "ctc.json", {"review": ctc, "capture_sha256": args.capture_sha256})
    write_json(args.out / "whisper.json", {"cases": whisper, "capture_sha256": args.capture_sha256})


def transcript(expected, heard):
    expected = MARKUP.sub("", expected)
    heard = MARKUP.sub("", heard)
    count = len(re.findall(r"\w+", expected.casefold()))
    edits = round(word_error_rate(expected, heard) * count)
    return {"text": heard.strip(), "word_edits": edits, "reference_words": count, "exact": edits == 0}


def opening_description(reply, reference, decoded):
    """Count at least two matching description words before the opening line on both clocks."""
    match = OPENING_DESCRIPTION.match(reply)
    if match is None:
        return {"present": False, "heard_on_both": False}
    phrase = next(group for group in match.groups() if group is not None)
    description = words(phrase)
    prefix = words(reference)[:2]
    suffix = description[-2:]
    matched = {}
    for recognizer, text in decoded.items():
        heard = words(text)
        boundaries = [index for index in range(len(heard)) if heard[index:index + len(prefix)] == prefix]
        matched[recognizer] = (len(boundaries) == 1 and boundaries[0] >= 2 and len(suffix) == 2
                               and heard[boundaries[0] - 2:boundaries[0]] == suffix)
    return {"present": True, "text": phrase.strip(), "matches": matched, "heard_on_both": all(matched.values())}


def score(args):
    panel, capture = load_capture(args)
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    whisper = read_pinned(args.whisper, args.whisper_sha256)
    a = {row["parent"]: row for row in ctc["rows"]}
    b = {row["id"]: row for row in whisper["rows"]}
    captured = {row["case"] for row in capture["attempts"] if "error" not in row}
    if not a.keys() == b.keys() == captured:
        raise ValueError("Both recognizers must account for every completed capture")
    rows = []
    for take in capture["attempts"]:
        key = take["case"]
        case = panel["cases"][key]
        row = {"id": key, "family": case["family"], "reference": case["text"], "direction": case["direction"],
               "queue_text": take["controls"]["registered_request"]["prompt"]}
        if "error" in take:
            rows.append(row | {"status": "capture_failed", "error": take["error"], "milestones": take["milestones"]})
            continue
        if not a[key]["hash"] == b[key]["input_sha256"] == take["sha256"]:
            raise ValueError(f"Both word clocks must use the same original waveform for {key}")
        engine = {"ctc": transcript(case["text"], a[key]["decoded"]), "whisper": transcript(case["text"], b[key]["transcript"]),
                  "response_text": transcript(case["text"], take["reply_text"])}
        description = opening_description(take["reply_text"], case["text"],
                                          {"ctc": a[key]["decoded"], "whisper": b[key]["transcript"]})
        rows.append(row | {"status": "scored", "file": take["file"], "sha256": take["sha256"],
                           "first_pcm_ms": take["request_to_first_pcm_ms"], "request_done_ms": take["request_to_done_ms"],
                           "transcripts": engine, "opening_description": description,
                           "both_exact": engine["ctc"]["exact"] and engine["whisper"]["exact"]})

    complete = [row for row in rows if row["status"] == "scored"]
    both = sum(row["both_exact"] for row in complete)
    metrics = {name: {key: sum(row["transcripts"][name][key] for row in complete)
                      for key in ("exact", "word_edits", "reference_words")}
               for name in ("ctc", "whisper", "response_text")}
    arrivals = sorted(row["first_pcm_ms"] for row in complete)
    write_json(args.out, {"capture_sha256": args.capture_sha256, "registration_sha256": args.registration_sha256,
                          "ctc_sha256": args.ctc_sha256, "whisper_sha256": args.whisper_sha256,
                          "route": capture["route"], "model": capture["model_id"], "voice": capture["voice_id"],
                          "registered": len(rows), "complete": len(complete), "both_exact": both, "recognizers": metrics,
                          "written_opening_descriptions": sum(row["opening_description"]["present"] for row in complete),
                          "opening_descriptions_recognized_by_both": sum(row["opening_description"]["heard_on_both"]
                                                                         for row in complete),
                          "first_pcm_median_ms": median(arrivals) if arrivals else None,
                          "first_pcm_p95_ms": arrivals[ceil(.95 * len(arrivals)) - 1] if arrivals else None,
                          "by_family": dict(Counter(row["family"] for row in rows)), "rows": rows})


def report_manifest(args):
    results = read_pinned(args.summary, args.summary_sha256)
    clip_root = args.audio_root.relative_to(args.input_root)
    proof = args.summary.relative_to(args.input_root)
    samples = {}
    for row in results["rows"]:
        # Fixed order: take the first registered case in every family, including capture misses.
        samples.setdefault(row["family"], row)
    audio = []
    for item in samples.values():
        tracks = []
        if item["status"] == "scored":
            tracks.append({"label": "Directed lab reply", "path": str(clip_root / item["file"]), "sha256": item["sha256"],
                           "transcript": item["transcripts"]["whisper"]["text"] or "(No words recognized)",
                           "transcript_source": "Automatic Whisper transcript"})
        if tracks:
            audio.append({"id": item["id"], "reference": item["reference"], "direction": item["direction"],
                          "queue_text": item["queue_text"], "tracks": tracks})
    metrics = []
    for title, key in (("Complete PCM replies", "/complete"), ("Exact words on both clocks", "/both_exact"),
                       ("Exact words · CTC", "/recognizers/ctc/exact"), ("Exact words · Whisper", "/recognizers/whisper/exact"),
                       ("Exact words · Reply text", "/recognizers/response_text/exact")):
        metrics.append({"group": "Directed lab capture", "name": title,
                        "detail": "All registered prompts remain in the denominator.",
                        "candidate": {"value": {"source": "score", "pointer": key},
                                      "denominator": {"source": "score", "pointer": "/registered"}}})
    for name, clock in (("CTC", "ctc"), ("Whisper", "whisper")):
        if results["recognizers"][clock]["reference_words"]:
            metrics.append({"group": "Lexical errors", "name": f"Word edits · {name}",
                            "detail": "Total normalized word edits over reference words from completed captures.",
                            "candidate": {"value": {"source": "score", "pointer": f"/recognizers/{clock}/word_edits"},
                                          "denominator": {"source": "score", "pointer": f"/recognizers/{clock}/reference_words"}}})
    for name, key in (("Written opening stage descriptions", "written_opening_descriptions"),
                      ("Stage descriptions heard by both word clocks", "opening_descriptions_recognized_by_both")):
        metrics.append({"group": "Cue handling", "name": name,
                        "detail": "Agreement requires two recognized description words before the registered opening.",
                        "candidate": {"value": {"source": "score", "pointer": f"/{key}"},
                                      "denominator": {"source": "score", "pointer": "/registered"}}})
    if results["first_pcm_median_ms"] is not None:
        for statistic in ("median", "p95"):
            metrics.append({"group": "Playback transport", "name": f"Time to first PCM · {statistic}",
                            "detail": "Opening the local queued conversation to receiving the first PCM packet.",
                            "unit": "ms", "candidate": {"value": {"source": "score", "pointer": f"/first_pcm_{statistic}_ms"}}})
    missing = [row["id"] for row in samples.values() if row["status"] != "scored"]
    write_json(args.out, {"schema": 1, "title": "Directed Phosphor voice baseline", "date": date.today().isoformat(),
                         "scope": "Registered queued text through the local response model and original Talker.",
                         "summary": f"Both recognizers matched {results['both_exact']} of {results['registered']} lines.",
                         "arms": {"baseline": "Registered words", "candidate": "Directed lab"},
                         "setup": [{"label": "Response model", "value": results["model"]},
                                   {"label": "Voice", "value": results["voice"]},
                                   {"label": "Clock", "value": "Conversation request to client receipt of original PCM"}],
                         "sources": {"score": {"label": "Word clocks and full attempt ledger", "path": str(proof),
                                               "sha256": args.summary_sha256}},
                         "metrics": metrics,
                         "audio": {"selection": "First registered case in each delivery family. "
                                   + (f"Capture misses in that selection: {', '.join(missing)}." if missing else
                                      "All selected cases have original PCM."), "examples": audio},
                         "method": ["Compare the registered line and independent transcripts after stripping supported markup. "
                                    "Count incomplete replies in the denominator of exact readings."],
                         "qualifications": [{"name": "Independent provider comparison",
                                             "detail": "Reference capture, blinded listener judgments and physical voice timing remain open."}]})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    staging = commands.add_parser("stage")
    scoring = commands.add_parser("score")
    presentation = commands.add_parser("manifest")
    for command in (staging, scoring):
        for name in ("registration", "capture"):
            command.add_argument(f"--{name}", type=Path, required=True)
            command.add_argument(f"--{name}-sha256", required=True)
    for name in ("ctc", "whisper"):
        scoring.add_argument(f"--{name}", type=Path, required=True)
        scoring.add_argument(f"--{name}-sha256", required=True)
    presentation.add_argument("--summary-sha256", required=True)
    for name in ("summary", "audio-root", "input-root"):
        presentation.add_argument(f"--{name}", type=Path, required=True)
    for command, handler in ((staging, stage), (scoring, score), (presentation, report_manifest)):
        command.add_argument("--out", type=Path, required=True)
        command.set_defaults(run=handler)
    args = parser.parse_args()
    args.run(args)
