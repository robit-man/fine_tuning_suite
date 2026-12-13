"""Prepare intact contextual audio for independent cue annotation and import reviewer judgments."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path
from shutil import copyfile

import soundfile

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.observatory.client import report


ASSETS = Path(__file__).resolve().parent / "presentation"
STAGE = "expression-context-vox-cues"
EVENTS = ("laughter", "sigh", "other", "none", "unclear")
OVERLAP = ("yes", "no", "unclear")
FIELDS = ("packet", "case", "event", "start_s", "end_s", "overlaps_speech", "notes")
AGREEMENT_SECONDS = .10
REVIEW_PROTOCOL = "voice-cue-boundaries-2"


def options(choices):
    return '<option value="">Choose</option>' + "".join(f'<option value="{value}">{value.title()}</option>' for value in choices)


def controls(case):
    return f"""
      <details class="card example" data-case="{case['id']}">
        <summary>{case['id']}</summary>
        <audio controls preload="none" src="{case['file']}" aria-label="Original recording {case['id']}"></audio>
        <div class="controls">
          <label>Audible event <select name="event">{options(EVENTS)}</select></label>
          <label>Onset (s) <input name="start_s" type="number" min="0" max="{case['duration_s']}" step=".001"></label>
          <button type="button" data-time="start_s">Mark onset</button>
          <label>Offset (s) <input name="end_s" type="number" min="0" max="{case['duration_s']}" step=".001"></label>
          <button type="button" data-time="end_s">Mark offset</button>
          <label>Overlaps speech <select name="overlaps_speech">{options(OVERLAP)}</select></label>
        </div>
        <label>Notes <textarea name="notes" rows="2"></textarea></label>
      </details>"""


def prepare(args):
    panel = read_pinned(args.registration, args.registration_sha256)["review"]
    proposals = read_pinned(args.proposals, args.proposals_sha256)
    if proposals["registration_sha256"] != args.registration_sha256:
        raise ValueError("The word-guard proposals do not match the audio registration")
    recordings = {row["parent"]: row for row in panel}
    selected = [row for row in proposals["rows"] if row["fold"] == args.fold and row["status"] == "listening_candidate"]
    if not selected or args.key.resolve().is_relative_to(args.out.resolve()):
        raise ValueError("Require a nonempty listening cohort and a private key outside the reviewer packet")
    packet = sha256(f"{args.registration_sha256}/{args.proposals_sha256}/{args.fold}/{REVIEW_PROTOCOL}".encode()).hexdigest()
    args.out.mkdir(mode=0o700)
    (args.out / "audio").mkdir()
    workflow = args.workflow or f"phosphor-voice-point-cue-boundary-packet-{args.fold}"
    scope = {"curriculum": "phosphor-voice", "stage": args.stage, "kind": "dataset", "total": len(selected), "unit": "cues",
             "title": f"Prepare intact contextual cue audio for {args.fold} listening", "resources": [f"path:{args.out}"]}
    report(workflow, **scope, status="running", done=0, log="Verifying original PCM files for the timestamp worksheet.")
    cases = []
    try:
        for index, cue in enumerate(selected, 1):
            source = recordings[cue["recording"]]
            playback = source["playback"]
            if source["fold"] != args.fold or playback["sha256"] != cue["audio_sha256"]:
                raise ValueError("Cue proposal audio differs from the recorded source or fold")
            original = (args.registration.parent / playback["file"]).read_bytes()
            if sha256(original).hexdigest() != playback["sha256"]:
                raise ValueError("Original conversational audio changed")
            info = soundfile.info(BytesIO(original))
            if info.format != "WAV" or info.subtype != "PCM_16":
                raise ValueError("The contextual packet requires original PCM16 WAVs")
            identifier = f"cue-{index:02d}"
            filename = f"audio/{identifier}.wav"
            (args.out / filename).write_bytes(original)
            cases.append({"id": identifier, "file": filename, "duration_s": info.duration, "sha256": playback["sha256"],
                          "speaker": source["speaker"], "sample_rate_hz": info.samplerate, "source": source["parent"],
                          "channels": info.channels, "text": source["annotation"], "expected_cue": cue["cue"],
                          "protected_gap_s": cue["word_protected_gap_s"], "word_index": cue["word_index"]})
        links = ["point-cue-review.js", "report.css"]
        for name in links:
            copyfile(ASSETS / name, args.out / name)
        copyfile(ASSETS.parents[2] / "training_suite/observatory/static/style.css", args.out / "observatory.css")
        cards = "\n".join(controls(case) for case in cases)
        (args.out / "index.html").write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Phosphor contextual cue review</title><link rel="stylesheet" href="observatory.css"><link rel="stylesheet" href="report.css">
<link rel="stylesheet" href="point-cue-review.css"><script defer src="point-cue-review.js"></script>
<main data-packet="{packet}"><h1>Contextual cue review</h1>
<p>Listen to the intact recording at a fixed volume. Choose the audible event and mark its first and last sound.
Choose <strong>Unclear</strong> when you cannot isolate the event, and record when it overlaps a word.</p>
<p><button id="export" type="button">Download ratings CSV</button> <a href="ratings.csv">Download blank worksheet</a></p>
<p id="status" role="status"></p>{cards}</main></html>""")
        (args.out / "point-cue-review.css").write_text(
            ".controls{display:flex;align-items:end;gap:.75rem;flex-wrap:wrap;margin:.75rem 0}"
            ".controls label,main>details>label{display:grid;gap:.25rem}"
            "audio,textarea{width:100%}details.example{margin-bottom:1.25rem}"
        )
        with (args.out / "ratings.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows({"packet": packet, "case": case["id"]} for case in cases)
        write_json(args.key, {"packet": packet, "protocol": REVIEW_PROTOCOL, "fold": args.fold, "cases": cases,
                              "agreement_seconds": AGREEMENT_SECONDS,
                              "registration_sha256": args.registration_sha256, "proposals_sha256": args.proposals_sha256})
    except Exception as exc:
        report(workflow, **scope, status="failed", done=len(cases), log=str(exc))
        raise
    report(workflow, **scope, status="done", done=len(cases), log="Prepared byte-verified original WAVs and a local timing worksheet.")


def read_reviews(path, packet, cases):
    reviews = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(FIELDS):
            raise ValueError("Unexpected boundary worksheet columns")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Worksheet rows must match the registered columns")
            key = row["case"]
            if row["packet"] != packet or key not in cases or key in reviews:
                raise ValueError("Wrong packet, unknown cue, or duplicate worksheet row")
            event, overlap = row["event"].strip().lower(), row["overlaps_speech"].strip().lower()
            times = row["start_s"].strip(), row["end_s"].strip()
            review = {"event": event or None, "overlap": overlap or None, "notes": row["notes"].strip()}
            if (event and event not in EVENTS) or (overlap and overlap not in OVERLAP):
                raise ValueError(f"Invalid event or overlap judgment for {key}")
            if any(times):
                start, end = map(float, times)
                valid_bounds = all(map(isfinite, (start, end))) and 0 <= start < end <= cases[key]["duration_s"]
                if event not in ("laughter", "sigh", "other") or not valid_bounds:
                    raise ValueError(f"Invalid audible interval for {key}")
                review["interval_s"] = [start, end]
            reviews[key] = review
    return reviews


def adjudicate(case, assessments, tolerance):
    if len(assessments) < 2 or any(not entry or not entry["event"] for entry in assessments):
        return {"status": "pending_independent_judgments"}
    if case["expected_cue"] == "none" and all(row["event"] == "none" for row in assessments):
        return {"status": "agreed_no_event"}
    if any(row["event"] != case["expected_cue"] or row["overlap"] != "no" or "interval_s" not in row for row in assessments):
        return {"status": "review_identity_overlap_or_extent"}
    starts, ends = zip(*(row["interval_s"] for row in assessments))
    if max(starts) - min(starts) > tolerance or max(ends) - min(ends) > tolerance:
        return {"status": "review_boundary_disagreement"}
    center = [sum(starts) / len(starts), sum(ends) / len(ends)]
    return {"status": "agreed_nonoverlapping_interval", "interval_s": center, "duration_s": center[1] - center[0]}


def reconcile(args):
    key = read_pinned(args.key, args.key_sha256)
    if key.get("protocol") != REVIEW_PROTOCOL:
        raise ValueError("Independent cue targets require the blinded boundary worksheet. Regenerate the reviewer packet.")
    cases = {case["id"]: case for case in key["cases"]}
    if len(args.review) < 2 or len({tag for tag, _ in args.review}) != len(args.review):
        raise ValueError("Use at least two distinct reviewer identifiers")
    evidence = [{"tag": tag, "path": Path(path), "sha256": digest(Path(path))} for tag, path in args.review]
    if len({item["sha256"] for item in evidence}) != len(evidence):
        raise ValueError("The same ratings file cannot count as more than one reviewer")
    reviews = {item["tag"]: read_reviews(item["path"], key["packet"], cases) for item in evidence}
    rows = []
    for case_id, case in cases.items():
        tied = {tag: review.get(case_id) for tag, review in reviews.items()}
        result = adjudicate(case, list(tied.values()), key["agreement_seconds"])
        rows.append({"id": case_id, "source_audio_sha256": case["sha256"], **result, "reviews": tied})
    write_json(args.out, {"packet": key["packet"], "protocol": REVIEW_PROTOCOL, "fold": key["fold"], "key_sha256": args.key_sha256,
                          "reviewers": [{"tag": row["tag"], "sha256": row["sha256"]} for row in evidence], "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    stage = commands.add_parser("prepare")
    for name in ("registration", "proposals"):
        stage.add_argument(f"--{name}", required=True, type=Path)
        stage.add_argument(f"--{name}-sha256", required=True)
    stage.add_argument("--fold", required=True, choices=("development", "development_check", "train", "validation", "heldout"))
    stage.add_argument("--stage", default=STAGE)
    stage.add_argument("--workflow")
    verify = commands.add_parser("reconcile")
    verify.add_argument("--key-sha256", required=True)
    verify.add_argument("--review", required=True, nargs=2, action="append", metavar=("REVIEWER", "CSV"))
    for command, handler in ((stage, prepare), (verify, reconcile)):
        command.add_argument("--key", required=True, type=Path)
        command.add_argument("--out", required=True, type=Path)
        command.set_defaults(run=handler)
    args = cli.parse_args()
    args.run(args)
