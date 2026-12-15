"""Freeze a cross-provider voice panel, blind the audio, and score independent ratings."""

import argparse
from collections import defaultdict
import csv
from html import escape
import json
from pathlib import Path
from random import Random
from secrets import token_hex
from shutil import copyfile
from string import Template
import wave

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.training.sophon_voice.data import transcript_digest
from voice_parity_requests import OUTPUT_FORMAT, phosphor_requests, reference_requests, reference_text


CRITERIA = ("naturalness", "instruction_adherence")
ARMS = ("phosphor", "reference")
POINTS = {"phosphor": 1., "reference": 0.}
ASSETS = Path(__file__).with_name("presentation")
RATINGS_COLUMNS = ("case", *CRITERIA, "notes", "review_id")


def review_pair(case, item, clips):
    audio, unavailable = [], any("file" not in take for take in clips.values())
    for label, take in clips.items():
        if "file" not in take:
            audio.append(f"<p>Take {label} is unavailable.</p>")
            continue
        src = escape(take["file"], quote=True)
        audio.append(f'<div><h3>Take {label}</h3><audio aria-label="Take {label}" controls preload="none" src="{src}"></audio></div>')
    fields = []
    for criterion, label in zip(CRITERIA, ("Naturalness", "Instruction adherence"), strict=True):
        choices = []
        for value, name in (("A", "Take A"), ("B", "Take B"), ("TIE", "Tie"), ("", "Unrated")):
            checked = "" if value else " checked"
            choices.append(
                f'<label><input type="radio" name="{case}-{criterion}" value="{value}"{checked}> {name}</label>'
            )
        fields.append(f'<fieldset data-criterion="{criterion}"><legend>{label}</legend>'
                      f'<div class="review-choices">{"".join(choices)}</div></fieldset>')
    details = "".join(f"<p>{label} {escape(item[key])}</p>" for key, label in (
        ("focus", "Target span"), ("target_pronunciation", "Requested pronunciation"),
    ) if item.get(key))
    return (f'<article class="card review-pair" data-case="{case}" tabindex="-1">'
            f'<h2>{case.replace("-", " ").capitalize()}</h2><p>{escape(item["direction"])}</p>{details}'
            f'<p class="utterance">{escape(item["text"])}</p><div class="review-takes">{"".join(audio)}</div>'
            f'<fieldset class="review-ratings" aria-label="Ratings" {"disabled" if unavailable else ""}>'
            f'{"".join(fields)}</fieldset>'
            f'<label class="review-note">Notes (optional)<textarea name="notes" rows="2"></textarea></label></article>')


def write_review_page(out, review_id, pairs, *, title="Voice listening review", criteria=CRITERIA, item="pair",
                      instructions="Play both takes at the same volume. Choose the more natural take and the "
                                   "take that better follows the direction. Leave a rating blank if you cannot judge it."):
    page = Template((ASSETS / "blind-review.html").read_text(encoding="utf-8"))
    (out / "index.html").write_text(page.substitute(review_id=escape(review_id), pairs="\n".join(pairs),
                                                  title=escape(title), criteria=escape(" ".join(criteria)),
                                                  item=escape(item), items=escape(item + "s"),
                                                  instructions=escape(instructions)), encoding="utf-8")
    for name in ("blind-review.js", "report.css"):
        copyfile(ASSETS / name, out / name)
    copyfile(ASSETS.parents[2] / "training_suite/observatory/static/style.css", out / "observatory.css")


def register(panel_path, exclusions):
    panel = json.loads(panel_path.read_bytes())
    if panel["schema"] != "phosphor-voice-parity-panel-v1":
        raise ValueError("unexpected voice parity panel schema")
    excluded = set()
    for path in exclusions:
        payload = json.loads(path.read_bytes())
        excluded.update(payload.get("text_sha256", []))
        excluded.update(transcript_digest(item["text_verbatim"]) for item in payload.get("samples", []))
    rows = {}
    known = set(excluded)
    families = set()
    for family in panel["families"]:
        name = family["id"]
        if name in families or not family["cases"]:
            raise ValueError(f"duplicate or empty authorial family: {name}")
        families.add(name)
        for number, item in enumerate(family["cases"], 1):
            item = {"text": item} if isinstance(item, str) else item
            text = item["text"]
            signature = transcript_digest(text)
            if signature in known:
                raise ValueError(f"evaluation text is repeated or previously registered: {name}/{number}")
            known.add(signature)
            if "focus" in item and text.count(item["focus"]) != 1:
                raise ValueError(f"ambiguous target speech span: {name}/{number}")
            row = {**item, "family": name, "slice": family["slice"], "direction": family["direction"],
                   "text_sha256": signature}
            if "reference_cues" in family:
                row["reference_cues"] = family["reference_cues"]
            reference_text(row)
            rows[f"{name}-{number:02d}"] = row
    if len(rows) < 120:
        raise ValueError("voice parity requires at least 120 independently registered comparisons")
    return {"schema": "phosphor-voice-parity-registration-v1", "panel_sha256": digest(panel_path),
            "exclusion_sha256": [digest(path) for path in exclusions], "language": panel["language"],
            "reference_models": panel["reference_models"], "cases": rows}


def read_audio_index(path, pin, registration, registration_pin, route, *, reference=False, allow_partial_reference=False):
    index = read_pinned(path, pin)
    if (index["registration_sha256"] != registration_pin or not index["model_id"] or not index["voice_id"]
            or index.get("output_format") != OUTPUT_FORMAT):
        raise ValueError("audio index does not bind the registered panel, model, voice and PCM format")
    plan_pin = index.get("request_plan_sha256")
    if not plan_pin:
        raise ValueError("audio index does not bind a pinned request plan")
    saved = read_pinned(path.with_name("request-plan.json"), plan_pin)
    if reference:
        plan = reference_requests(registration, registration_pin, route,
                                  pronunciation_bindings=saved.get("pronunciation_bindings"))
        if any(index.get(field) != plan[field] for field in ("route", "model_id", "transport", "endpoint")):
            raise ValueError("reference audio index does not bind the registered dialogue route")
    else:
        plan = phosphor_requests(registration, registration_pin, route)
        if (index.get("comparison_route") != route or index.get("capture_scope") != "registered-directed"
                or not index.get("route")):
            raise ValueError("Phosphor comparison requires registered directed captures and their measured route")
    if saved != plan:
        raise ValueError("audio index does not bind the canonical directed request plan")
    expected_requests = {item["case"]: item["payload"] for item in plan["requests"]}
    rows = {item["case"]: item for item in index["attempts"]}
    registered = registration["cases"].keys()
    partial_reference = reference and allow_partial_reference and index.get("expected_attempts") == len(registered)
    if (len(rows) != len(index["attempts"]) or rows.keys() - registered
            or (rows.keys() != registered and not partial_reference)):
        raise ValueError("audio index must retain every registered attempt")
    for key, row in rows.items():
        controls = row.get("controls")
        if (row["text"] != registration["cases"][key]["text"] or not row["captured_at"]
                or not isinstance(controls, dict)):
            raise ValueError(f"missing fixed speech text or capture settings: {key}")
        recorded_request = controls if reference else controls.get("registered_request")
        if recorded_request != expected_requests[key]:
            raise ValueError(f"capture request changed the registered delivery or speech content: {key}")
        if "error" in row:
            continue
        audio = (path.parent / row["file"]).resolve(strict=True)
        if digest(audio) != row["sha256"]:
            raise ValueError(f"review audio digest changed: {key}")
        with wave.open(str(audio), "rb") as stream:
            if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (24000, 1, 2):
                raise ValueError(f"use original level in 24 kHz mono PCM16 for comparable playback: {key}")
        row["path"] = audio
    return index, rows


def write_preference_packet(out, items, takes, seed, *, title="Voice listening review", arms=ARMS, instructions=None):
    out.mkdir(mode=0o700)
    (out / "audio").mkdir()
    rng = Random(seed)
    review_id = token_hex(16)
    cases = list(items)
    rng.shuffle(cases)
    rows = {}
    html = []
    with (out / "ratings.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(RATINGS_COLUMNS)
        for number, key in enumerate(cases, 1):
            opaque = f"pair-{number:03d}"
            order = list(arms)
            rng.shuffle(order)
            item = items[key]
            rows[opaque] = {"original_case": key, "family": item["family"], "slice": item["slice"], "audio": {}}
            for label, arm in zip("AB", order, strict=True):
                row = takes[arm][key]
                audio = rows[opaque]["audio"]
                audio[label] = {"arm": arm}
                if "error" in row:
                    audio[label]["error"] = row["error"]
                    continue
                relative = f"audio/{opaque}-{label}.wav"
                copyfile(row["path"], out / relative)
                audio[label].update(file=relative, sha256=row["sha256"])
            writer.writerow([opaque, "", "", "", review_id])
            html.append(review_pair(opaque, item, rows[opaque]["audio"]))
    page_options = {"instructions": instructions} if instructions is not None else {}
    write_review_page(out, review_id, html, title=title, **page_options)
    return review_id, rows


def prepare(args):
    panel = read_pinned(args.registration, args.registration_sha256)
    candidate_index, candidate = read_audio_index(args.phosphor, args.phosphor_sha256, panel,
                                                  args.registration_sha256, args.route)
    reference_index, other = read_audio_index(args.reference, args.reference_sha256, panel,
                                               args.registration_sha256, args.route, reference=True,
                                               allow_partial_reference=getattr(args, "allow_partial_reference", False))
    partial = other.keys() != panel["cases"].keys()
    packet_options = {}
    if partial:
        # Omit both recordings for an unavailable pair so a single take cannot reveal its arm.
        unavailable = {name: {arm: row.get("error", "not captured") for arm, row in
                             (("phosphor", candidate[name]), ("reference", other.get(name, {}))) if "path" not in row}
                       for name in panel["cases"]}
        unavailable = {name: reasons for name, reasons in unavailable.items() if reasons}
        blocked = {name: {"error": "Matched pair unavailable"} for name in unavailable}
        candidate, other = candidate | blocked, other | blocked
        available = len(panel["cases"]) - len(unavailable)
        packet_options = {"title": "Interim blind voice listening review",
                          "instructions": f"{available} of {len(panel['cases'])} registered pairs are available. Play both takes at "
                                          "the same volume and rate naturalness and how well each follows the direction. "
                                          "Leave a rating blank if you cannot judge it."}
    if args.key.resolve().is_relative_to(args.out.resolve()):
        raise ValueError("keep the key outside the reviewer directory")
    if args.key.exists():
        raise FileExistsError(args.key)
    review_id, rows = write_preference_packet(args.out, panel["cases"], {"phosphor": candidate, "reference": other},
                                              args.seed, **packet_options)
    write_json(args.key, {"scope": panel.get("scope", "cross-provider blind preference at original playback gain"),
                          "review_id": review_id,
                          "route": args.route, "registration_sha256": args.registration_sha256,
                          "phosphor_index_sha256": args.phosphor_sha256,
                          "reference_index_sha256": args.reference_sha256,
                          "phosphor_request_plan_sha256": candidate_index["request_plan_sha256"],
                          "reference_request_plan_sha256": reference_index["request_plan_sha256"],
                          "phosphor_capture_route": candidate_index["route"],
                          "reference_capture_route": reference_index["transport"],
                          "phosphor_model_id": candidate_index["model_id"],
                          "phosphor_voice_id": candidate_index["voice_id"],
                          "reference_model_id": reference_index["model_id"],
                          "reference_voice_id": reference_index["voice_id"], "seed": args.seed, "cases": rows,
                          **({"partial_reference": True, "unavailable_pairs": unavailable} if partial else {})})
    args.key.chmod(0o600)


def preference(rows, values):
    # Equal weight per case, including cases that were missing or could not be judged.
    families = defaultdict(list)
    missing = []
    for case, item in rows.items():
        attempts = values[case]
        if not attempts:
            missing.append(case)
        families[item["family"]].append(float(np.mean(attempts)) if attempts else 0.)
    total = np.array([(sum(group), len(group)) for group in families.values()])
    simulations = np.random.default_rng(20261211).integers(0, len(families), size=(10000, len(families)))
    samples = total[simulations].sum(axis=1)
    lower = float(np.quantile(samples[:, 0] / samples[:, 1], .05))
    return {"cases": len(rows), "families": len(families), "rated_cases": len(rows) - len(missing),
            "missing_cases": missing, "phosphor_preference": float(total[:, 0].sum() / len(rows)),
            "lower_95": lower, "meets_registered_threshold": len(rows) >= 120 and not missing and lower >= .5}


def score(args):
    key = read_pinned(args.key, args.key_sha256)
    rows = key["cases"]
    for case in rows.values():
        for audio in case["audio"].values():
            if "file" in audio and digest(args.listening / audio["file"]) != audio["sha256"]:
                raise ValueError("listener playback file differs from the blind key")
    values = {criterion: defaultdict(list) for criterion in CRITERIA}
    review_id = key.get("review_id")
    ratings_pins = [digest(path) for path in args.ratings]
    if len(set(ratings_pins)) != len(ratings_pins):
        raise ValueError("a returned ratings CSV was included more than once")
    for path in args.ratings:
        seen = set()
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                case = row["case"]
                if case not in rows or case in seen:
                    raise ValueError(f"unknown or duplicate case in {path}: {case}")
                if review_id is not None and row.get("review_id") != review_id:
                    raise ValueError(f"rating is from a different blind review packet in {path}: {case}")
                seen.add(case)
                audio = rows[case]["audio"]
                for criterion in CRITERIA:
                    vote = row[criterion].strip().upper()
                    if not vote:
                        continue
                    if vote not in {"A", "B", "TIE"} or any("error" in clip for clip in audio.values()):
                        raise ValueError(f"invalid or unjudgeable vote in {path}: {case}")
                    points = .5 if vote == "TIE" else POINTS[audio[vote]["arm"]]
                    values[criterion][case].append(points)
    directed = bool(key.get("phosphor_request_plan_sha256") and key.get("reference_request_plan_sha256"))
    criteria = {name: preference(rows, values[name]) for name in CRITERIA}
    if not directed or key.get("partial_reference"):
        for result in criteria.values():
            result["meets_registered_threshold"] = False
    write_json(args.out, {"scope": "blinded voice preference; independent release gates remain separate",
                          "comparison_scope": key.get("scope"),
                          "key_sha256": args.key_sha256, "rating_sha256": ratings_pins,
                          "registered_directed_inputs": directed,
                          "partial_reference": bool(key.get("partial_reference")),
                          "route": key["route"], "reference_model_id": key["reference_model_id"],
                          "criteria": criteria})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("register")
    verify.add_argument("--panel", required=True, type=Path)
    verify.add_argument("--exclude", nargs="*", default=[], type=Path)
    plan_cli = commands.add_parser("plan-phosphor")
    plan_cli.add_argument("--registration", type=Path, required=True)
    plan_cli.add_argument("--registration-sha256", required=True)
    plan_cli.add_argument("--route", choices=("synthesis", "real_time_speech"), required=True)
    prepare_cli = commands.add_parser("prepare")
    prepare_cli.add_argument("--route", choices=("synthesis", "real_time_speech"), required=True)
    prepare_cli.add_argument("--seed", required=True, type=int)
    prepare_cli.add_argument("--allow-partial-reference", action="store_true",
                             help="Prepare an interim worksheet while retaining the full denominator")
    for name in ("registration", "phosphor", "reference", "key"):
        prepare_cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("registration-sha256", "phosphor-sha256", "reference-sha256"):
        prepare_cli.add_argument(f"--{name}", required=True)
    score_cli = commands.add_parser("score")
    score_cli.add_argument("--key", required=True, type=Path)
    score_cli.add_argument("--key-sha256", required=True)
    score_cli.add_argument("--listening", required=True, type=Path)
    score_cli.add_argument("--ratings", required=True, nargs="+", type=Path)
    for command in (verify, plan_cli, prepare_cli, score_cli):
        command.add_argument("--out", required=True, type=Path)
    options = cli.parse_args()
    if options.command == "register":
        write_json(options.out, register(options.panel, options.exclude))
    elif options.command == "plan-phosphor":
        panel = read_pinned(options.registration, options.registration_sha256)
        write_json(options.out, phosphor_requests(panel, options.registration_sha256, options.route))
    elif options.command == "prepare":
        prepare(options)
    else:
        score(options)
