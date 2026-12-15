"""Align newly collected native training and held speech to the shared phone inventory."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import torch
from admit_whisper_word_pairs import supported_words
from align_attack_phones import evidence
from audit_opening_breath import digest, read_pinned, words, write_json
from label_transition_context import checked_audio, index_by
from package_eleven_consonants import transition
from score_paired_mel import encoder


def sources(args):
    root = args.root
    reg = read_pinned(root / "registration.json", args.registration_sha256)
    source = read_pinned(root / "capture/source.json", args.source_sha256)
    capture = read_pinned(root / "capture/summary.json", args.summary_sha256)
    if (
        source["registration_sha256"] != args.registration_sha256
        or source["panel_sha256"] != reg["panel_sha256"]
        or source["arm"] != "stock"
        or source["seed"] != reg["seed"]
        or not len(reg["rows"]) == capture["completed"] == capture["replay_exact"]
    ):
        raise ValueError("Changed native speech registration")
    rows = []
    for r, n in zip(reg["rows"], capture["rows"], strict=True):
        if (
            r["text"] != n["tagged_text"]
            or r["id"] != n["id"]
            or Path(r["id"]).name != r["id"]
            or not n["native_replay_exact"]
            or n["waveform_sha256"] != n["replay_sha256"]
        ):
            raise ValueError("Missing or different native speech")
        rows.append({**r, "sha256": n["waveform_sha256"]})
    return rows


@torch.no_grad()
def align(args, rows):
    torch.set_num_threads(2)
    plan, spec = evidence(args.reference, args.capture_sha256)
    measure = encoder(plan, spec)
    output = []
    for i, row in enumerate(rows):
        x = checked_audio(args.root / "capture", row["id"] + ".wav", row["sha256"])
        labels, status = measure(x, row["text"])
        path = labels[0]["phones"] if labels else []
        if path and path[0]["symbol"] != row["phone"]:
            raise ValueError("Unexpected dictionary pronunciation")
        onset = dict(
            id=row["id"],
            index=0,
            word=words(row["text"])[0],
            family=row["id"],
            sha256=row["sha256"],
            first_phone=path[0] if path else None,
            excluded=[] if path else [status],
            speech_weight=float(bool(path)),
        )
        item = transition(x, path, onset)
        output.append({**row, **item, "alignment": status})
        print(f"{i + 1}/{len(rows)} {row['id']} {status}", flush=True)
    return output


def eligibility(row, first):
    reasons = list(row["excluded"])
    if not first:
        reasons.append("no_shared_first_word")
    if row["curve"] is not None:
        if (
            row["curve"]["start_sample_24k"] < 960
            or row["path"][-1]["sample_24k"] + 240 > 11520
        ):
            reasons.append("outside_decoder_window")
        if (
            first
            and abs(row["path"][0]["sample_24k"] - first["ctc"]["start_s"] * 24000)
            > 2400
        ):
            reasons.append("different_first_sound")
    if not row["transition_weight"] and not reasons:
        raise ValueError("Missing acoustic exclusion")
    return reasons


def combine(args, rows):
    phones = read_pinned(args.root / "phones.json", args.phones_sha256)
    clocks = read_pinned(args.root / "ctc/summary.json", args.ctc_sha256)
    whisper = read_pinned(args.root / "whisper.json", args.whisper_sha256)
    if (
        clocks["device"] != "cpu"
        or whisper["device"] != "cpu"
        or whisper["temperature_fallback"]
        or phones["summary_sha256"] != args.summary_sha256
        or phones["code_sha256"] != digest(Path(__file__))
    ):
        raise ValueError("Changed alignment evidence")
    a, b = index_by(clocks["rows"], "parent"), index_by(whisper["rows"], "id")
    output = []
    for r, item in zip(rows, phones["rows"], strict=True):
        c, w = a.pop(r["id"]), b.pop(r["id"])
        if (
            any(item[key] != value for key, value in r.items())
            or r["sha256"] != c["hash"]
            or r["sha256"] != w["input_sha256"]
            or w["reference"] != r["text"]
        ):
            raise ValueError("Word clocks and speech disagree")
        first = supported_words(r["text"], c, w).get(0)
        reasons = eligibility(item, first)
        output.append({**item, "first": first, "unusable": reasons})
    if a or b:
        raise ValueError("Unpaired word clocks")
    return output


def summarize(rows):
    result = {}
    for split in ("train", "holdout"):
        group = [r for r in rows if r["split"] == split]
        good = [r for r in group if not r.get("unusable", r["excluded"])]
        result[split] = {
            "recordings": len(group),
            "eligible": len(good),
            "by_sound": dict(Counter(r["phone"] for r in good)),
            "excluded": dict(
                Counter(
                    reason for r in group for reason in r.get("unusable", r["excluded"])
                )
            ),
        }
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("root", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    for k in ("registration", "source", "summary"):
        cli.add_argument("--" + k + "-sha256", required=True)
    sub = cli.add_subparsers(dest="mode", required=True)
    model = sub.add_parser("align")
    model.add_argument("--reference", type=Path, required=True)
    model.add_argument("--capture-sha256", required=True)
    score = sub.add_parser("combine")
    for k in ("ctc", "whisper", "phones"):
        score.add_argument("--" + k + "-sha256", required=True)
    args = cli.parse_args()
    rows = (align if args.mode == "align" else combine)(args, sources(args))
    pins = {k: v for k, v in vars(args).items() if k.endswith("_sha256")}
    write_json(
        args.out,
        {
            **pins,
            "code_sha256": digest(Path(__file__)),
            "summary": summarize(rows),
            "rows": rows,
        },
    )
