"""Assign native speech samples for blinded transcription and score reviewer returns."""

from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from random import Random
from secrets import randbits, token_hex
from shutil import copyfile
from string import Template
import wave

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.evals.transcription import word_error_counts


ASSETS = Path(__file__).resolve().parent / "presentation"
OBSERVATORY_CSS = ASSETS.parents[2] / "training_suite/observatory/static/style.css"
FIELDS = ("packet", "clip", "judgment", "transcript")
JUDGMENTS = ("heard", "unclear", "no_words")
REVIEWERS_PER_CLIP = 2


def registered_tracks(run, score_sha256):
    score = read_pinned(run / "prompted-decision.json", score_sha256)
    render = read_pinned(run / "rendered.json", score["render_sha256"])
    arms = tuple(score["totals"])
    cases = {row["id"]: row for row in score["rows"]}
    tracks = {row["id"]: row for row in render["rows"]}
    if (score["cohort"] != "independent" or len(arms) < 2 or "stock" not in arms or not cases
            or len(cases) != score["prompts"] or len(cases) != len(score["rows"])
            or len(tracks) != len(render["rows"]) or tracks.keys() != cases.keys()):
        raise ValueError("Use the complete original independent prompted comparison")
    for case, row in cases.items():
        original = tracks[case]
        words = word_error_counts(row["text"], row["text"])[1]
        if (row["text"] != original["text"] or row["words"] != words
                or row["arms"].keys() != set(arms) or original["arms"].keys() != set(arms)):
            raise ValueError(f"The complete registered text and arms are required for {case}")
        for arm, take in row["arms"].items():
            if any(take[field] != original["arms"][arm][field] for field in ("sha256", "file")):
                raise ValueError(f"Score does not use the registered waveform for {case}/{arm}")
    return cases, tracks, arms


def write_clip(run, packet_dir, clip, take):
    path = (run / take["file"]).resolve(strict=True)
    if not path.is_relative_to(run):
        raise ValueError("The sealed waveform must reside in the replay receipt")
    audio = path.read_bytes()
    if sha256(audio).hexdigest() != take["sha256"]:
        raise ValueError(f"Original waveform digest changed for {clip}")
    with wave.open(BytesIO(audio), "rb") as sample:
        if (sample.getframerate(), sample.getsampwidth(), sample.getnchannels(), sample.getnframes()) != (
                24000, 2, 1, take["samples"]):
            raise ValueError("The review requires the same original PCM16 waveform and duration")
    (packet_dir / "audio" / f"{clip}.wav").write_bytes(audio)


def clip_card(clip, number):
    return f"""
      <article class="example lab-card" data-clip="{clip}">
        <h2 class="cur-title">Clip {number}</h2>
        <audio controls preload="none" src="audio/{clip}.wav" aria-label="Clip {number}"></audio>
        <label>Words heard <textarea name="transcript" rows="2" spellcheck="false" autocomplete="off"></textarea></label>
        <label>Judgment <select name="judgment">
          <option value="">Unanswered</option>
          <option value="heard">Words transcribed</option>
          <option value="unclear">Partly or wholly unclear</option>
          <option value="no_words">No words heard</option>
        </select></label>
      </article>"""


def prepare(args):
    run, out, key = (path.resolve() for path in (args.run, args.out, args.key))
    if key.is_relative_to(out) or key.exists() or out.exists():
        raise ValueError("Use new paths and keep the organizer key outside the public packet directory")
    cases, tracks, arms = registered_tracks(run, args.score_sha256)
    seed = randbits(128)
    random = Random(seed)
    cases_in_order = list(cases)
    random.shuffle(cases_in_order)
    order = list(arms)
    random.shuffle(order)
    out.mkdir(mode=0o700)
    key.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    template = Template((ASSETS / "transcription-review.html").read_text(encoding="utf-8"))
    packets, reviews = {}, []
    for offset in range(len(arms)):
        name = f"transcription-packet-{offset + 1}"
        packet_id = token_hex(16)
        directory = out / name
        (directory / "audio").mkdir(parents=True)
        assignment = [(case, order[(position + offset) % len(arms)]) for position, case in enumerate(cases_in_order)]
        random.shuffle(assignment)
        items, cards = {}, []
        for number, (case, arm) in enumerate(assignment, 1):
            clip = f"clip-{number:03d}"
            take = tracks[case]["arms"][arm]
            write_clip(run, directory, clip, take)
            items[clip] = {"script": case, "arm": arm, "reference": cases[case]["text"], "sha256": take["sha256"]}
            cards.append(clip_card(clip, number))
        packets[packet_id] = {"name": name, "clips": items}
        (directory / "index.html").write_text(template.substitute(packet=packet_id, cards="".join(cards)), encoding="utf-8")
        copyfile(ASSETS / "transcription-review.js", directory / "transcription-review.js")
        copyfile(ASSETS / "report.css", directory / "report.css")
        copyfile(OBSERVATORY_CSS, directory / "observatory.css")
        with (directory / "ratings.csv").open("x", newline="", encoding="utf-8") as blank:
            writer = csv.DictWriter(blank, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows({"packet": packet_id, "clip": clip} for clip in items)
        files = {str(path.relative_to(directory)): digest(path) for path in sorted(directory.rglob("*")) if path.is_file()}
        receipt = out / f"{name}.json"
        write_json(receipt, {"packet": packet_id, "clips": len(items), "files": files})
        reviews.append({"id": name, "title": f"Transcription packet {offset + 1}",
                        "description": "Open only the packet assigned by the organizer.",
                        "directory": str(directory.relative_to(out.parent)),
                        "receipt": {"path": str(receipt.relative_to(out.parent)), "sha256": digest(receipt)}})
    descriptor = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as private:
        json.dump({"schema": 1, "score_sha256": args.score_sha256, "render_sha256": digest(run / "rendered.json"),
                   "seed": seed, "arms": arms, "reviewers_per_clip": REVIEWERS_PER_CLIP, "packets": packets}, private, indent=2)
        private.write("\n")
    write_json(out / "transcription-plan.json", {"schema": 1, "score_sha256": args.score_sha256, "cases": len(cases),
               "tracks": len(cases) * len(arms), "reviewers_per_clip": REVIEWERS_PER_CLIP, "reviews": reviews})


def read_return(path, packets):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(FIELDS):
            raise ValueError("Unexpected transcription worksheet columns")
        rows = list(reader)
    if not rows or any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError("Return the complete, packet-bound worksheet")
    packet = rows[0]["packet"]
    if packet not in packets or any(row["packet"] != packet for row in rows):
        raise ValueError("A reviewer must return a single registered packet")
    items = packets[packet]["clips"]
    if len(rows) != len(items) or {row["clip"] for row in rows} != items.keys():
        raise ValueError("Include every assigned clip exactly once, including unanswered clips")
    for row in rows:
        judgment, transcript = row["judgment"], row["transcript"].strip()
        if (judgment not in ("", *JUDGMENTS) or (judgment == "heard" and not transcript)
                or (judgment in ("", "no_words") and transcript)):
            raise ValueError(f"Judgment and transcript disagree for {row['clip']}")
        if judgment:
            item = items[row["clip"]]
            edits, words = word_error_counts(item["reference"], transcript)
            yield {**item, "packet": packet, "clip": row["clip"], "judgment": judgment,
                   "transcript": transcript, "edits": edits, "words": words}


def score(args):
    key = read_pinned(args.key, args.key_sha256)
    reviewers = {name for name, _ in args.review}
    if key["schema"] != 1 or len(reviewers) != len(args.review) or any(not name.strip() for name in reviewers):
        raise ValueError("Register each independent reviewer once")
    evidence, responses = {}, []
    for name, file in args.review:
        path = Path(file)
        pin = digest(path)
        if pin in evidence.values():
            raise ValueError("Identical returns cannot count as two reviewer judgments")
        evidence[name] = pin
        responses.extend({**row, "reviewer": name} for row in read_return(path, key["packets"]))
    expected = {(item["script"], item["arm"]) for packet in key["packets"].values() for item in packet["clips"].values()}
    received = Counter((row["script"], row["arm"]) for row in responses)
    minimum = int(key["reviewers_per_clip"])
    results = {}
    for arm in key["arms"]:
        selected = [row for row in responses if row["arm"] == arm]
        coverage = [received[track] for track in expected if track[1] == arm]
        results[arm] = {
            "registered_clips": len(coverage), "clips_with_any_return": sum(count > 0 for count in coverage),
            "clips_with_required_returns": sum(count >= minimum for count in coverage),
            "remaining_clip_judgments": sum(max(0, minimum - count) for count in coverage),
            "judgments": dict(Counter(row["judgment"] for row in selected)), "words": sum(row["words"] for row in selected),
            "edits": sum(row["edits"] for row in selected),
        }
    write_json(args.out, {"scope": "Human transcription diagnostic alongside the frozen ASR gate",
                          "key_sha256": args.key_sha256, "reviewers_per_clip": minimum, "reviewer_files": evidence,
                          "registered_clips": len(expected), "summary": results, "responses": responses})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(required=True)
    stage = subcommands.add_parser("prepare")
    stage.add_argument("--run", required=True, type=Path)
    stage.add_argument("--score-sha256", required=True)
    collect = subcommands.add_parser("score")
    collect.add_argument("--key-sha256", required=True)
    collect.add_argument("--review", required=True, action="append", nargs=2, metavar=("REVIEWER", "CSV"))
    for command, action in ((stage, prepare), (collect, score)):
        command.add_argument("--out", required=True, type=Path)
        command.add_argument("--key", required=True, type=Path)
        command.set_defaults(run_command=action)
    args = parser.parse_args()
    args.run_command(args)
