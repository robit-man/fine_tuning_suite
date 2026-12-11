"""Freeze a cross-provider voice panel, blind the audio, and score independent ratings."""

import argparse
from collections import defaultdict
import csv
from html import escape
import json
from pathlib import Path
from random import Random
from shutil import copyfile
import wave

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.training.sophon_voice.data import transcript_digest


CRITERIA = ("naturalness", "instruction_adherence")
ARMS = ("phosphor", "reference")
POINTS = {"phosphor": 1., "reference": 0.}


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
            rows[f"{name}-{number:02d}"] = {**item, "family": name, "slice": family["slice"],
                                             "direction": family["direction"], "text_sha256": signature}
    if len(rows) < 120:
        raise ValueError("voice parity requires at least 120 independently registered comparisons")
    return {"schema": "phosphor-voice-parity-registration-v1", "panel_sha256": digest(panel_path),
            "exclusion_sha256": [digest(path) for path in exclusions], "language": panel["language"],
            "reference_models": panel["reference_models"], "cases": rows}


def read_audio_index(path, pin, registration, registration_pin, model=None):
    index = read_pinned(path, pin)
    if (index["registration_sha256"] != registration_pin or not index["model_id"] or not index["voice_id"]
            or (model is not None and index["model_id"] != model)):
        raise ValueError("audio index does not bind the registered panel, model and voice")
    rows = {item["case"]: item for item in index["attempts"]}
    if len(rows) != len(index["attempts"]) or set(rows) != set(registration["cases"]):
        raise ValueError("audio index must retain every registered attempt")
    for key, row in rows.items():
        if row["text"] != registration["cases"][key]["text"] or not row["captured_at"] or "controls" not in row:
            raise ValueError(f"missing fixed speech text or capture settings: {key}")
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


def prepare(args):
    panel = read_pinned(args.registration, args.registration_sha256)
    reference = panel["reference_models"][args.route]
    candidate_index, candidate = read_audio_index(args.phosphor, args.phosphor_sha256, panel, args.registration_sha256)
    reference_index, other = read_audio_index(args.reference, args.reference_sha256, panel,
                                               args.registration_sha256, reference)
    if args.key.resolve().is_relative_to(args.out.resolve()):
        raise ValueError("keep the key outside the reviewer directory")
    args.out.mkdir(mode=0o700)
    (args.out / "audio").mkdir()
    rng = Random(args.seed)
    cases = list(panel["cases"])
    rng.shuffle(cases)
    rows = {}
    html = ['<!doctype html><meta charset="utf-8"><title>Voice comparison</title>',
            '<style>body{max-width:48rem;margin:2rem auto;font:1rem system-ui;padding:1rem}'
            'audio{display:block;width:100%;margin:.3rem 0 1rem}article{margin:2rem 0}</style>',
            '<h1>Voice comparison</h1><p>Keep the player volume fixed. For each row in the '
            '<a href="ratings.csv">ratings file</a>, enter A, B, or tie for naturalness and instruction adherence. '
            'Leave a rating blank if you could not judge that comparison.</p>']
    with (args.out / "ratings.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("case", *CRITERIA, "notes"))
        for number, key in enumerate(cases, 1):
            opaque = f"pair-{number:03d}"
            order = list(ARMS)
            rng.shuffle(order)
            item = panel["cases"][key]
            html.append(f'<article><h2>{opaque}</h2><p>{escape(item["direction"])}</p>')
            if item.get("focus"):
                html.append(f'<p>Target span {escape(item["focus"])}</p>')
            if item.get("target_pronunciation"):
                html.append(f'<p>Requested pronunciation {escape(item["target_pronunciation"])}</p>')
            html.append(f'<p>{escape(item["text"])}</p>')
            rows[opaque] = {"original_case": key, "family": item["family"], "slice": item["slice"], "audio": {}}
            for label, arm in zip("AB", order, strict=True):
                row = candidate[key] if arm == "phosphor" else other[key]
                audio = rows[opaque]["audio"]
                audio[label] = {"arm": arm}
                if "error" in row:
                    html.append(f'<p>Take {label} is unavailable.</p>')
                    audio[label]["error"] = row["error"]
                    continue
                relative = f"audio/{opaque}-{label}.wav"
                copyfile(row["path"], args.out / relative)
                audio[label].update(file=relative, sha256=row["sha256"])
                html.append(f'<label>Take {label}<audio controls preload="none" src="{relative}"></audio></label>')
            writer.writerow([opaque, "", "", ""])
            html.append("</article>")
    (args.out / "index.html").write_text("\n".join(html) + "\n", encoding="utf-8")
    write_json(args.key, {"scope": "cross-provider blind preference at original playback gain",
                          "route": args.route, "registration_sha256": args.registration_sha256,
                          "phosphor_index_sha256": args.phosphor_sha256,
                          "reference_index_sha256": args.reference_sha256,
                          "phosphor_model_id": candidate_index["model_id"],
                          "phosphor_voice_id": candidate_index["voice_id"],
                          "reference_model_id": reference_index["model_id"],
                          "reference_voice_id": reference_index["voice_id"], "seed": args.seed, "cases": rows})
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
    for path in args.ratings:
        seen = set()
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                case = row["case"]
                if case not in rows or case in seen:
                    raise ValueError(f"unknown or duplicate case in {path}: {case}")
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
    write_json(args.out, {"scope": "blinded voice preference; independent release gates remain separate",
                          "key_sha256": args.key_sha256, "rating_sha256": [digest(path) for path in args.ratings],
                          "route": key["route"], "reference_model_id": key["reference_model_id"],
                          "criteria": {name: preference(rows, values[name]) for name in CRITERIA}})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("register")
    verify.add_argument("--panel", required=True, type=Path)
    verify.add_argument("--exclude", nargs="*", default=[], type=Path)
    prepare_cli = commands.add_parser("prepare")
    prepare_cli.add_argument("--route", choices=("synthesis", "real_time_speech"), required=True)
    prepare_cli.add_argument("--seed", required=True, type=int)
    for name in ("registration", "phosphor", "reference", "key"):
        prepare_cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("registration-sha256", "phosphor-sha256", "reference-sha256"):
        prepare_cli.add_argument(f"--{name}", required=True)
    score_cli = commands.add_parser("score")
    score_cli.add_argument("--key", required=True, type=Path)
    score_cli.add_argument("--key-sha256", required=True)
    score_cli.add_argument("--listening", required=True, type=Path)
    score_cli.add_argument("--ratings", required=True, nargs="+", type=Path)
    for command in (verify, prepare_cli, score_cli):
        command.add_argument("--out", required=True, type=Path)
    options = cli.parse_args()
    if options.command == "register":
        write_json(options.out, register(options.panel, options.exclude))
    elif options.command == "prepare":
        prepare(options)
    else:
        score(options)
