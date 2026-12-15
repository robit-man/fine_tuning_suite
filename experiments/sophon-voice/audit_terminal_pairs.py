"""Link the signed-duration corpus to independent recognition of the complete source recordings."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile

import numpy as np
from admit_whisper_word_pairs import supported_words
from audit_chunk_seams import pcm16
from audit_final_activity import activity
from audit_opening_breath import digest, read_pinned, words, write_json
from label_transition_context import index_by
from prepare_talker_codec_alignment import emitted_codes
from score_terminal_readiness import longest_hold
from tokenizers import Tokenizer

from training_suite.sophon_speech import MARKUP
from training_suite.training.sophon_voice.punctuation_advance import punctuation_suffix


def inventory(plan, fit):
    source = read_pinned(Path(plan["source"]), fit["source_plan_sha256"])
    entries = {}
    for group in source["sources"]:
        folder = Path(group["stock"])
        original = read_pinned(folder / "summary.json", group["summary_sha256"])
        ctc = read_pinned(folder.parent / "ctc/summary.json", group["ctc_sha256"])
        bank = {
            k: index_by([r for r in ctc["rows"] if r["label"] == k], "parent")
            for k in ("human", "native")
        }
        for r in original["rows"]:
            key = r["id"]
            if key in entries:
                raise ValueError("Overlapping native identity")
            if all(key in d for d in bank.values()):
                entries[key] = (
                    folder.parent / "staged",
                    folder.parent / "staged",
                    r,
                    bank["native"][key],
                    bank["human"][key],
                )
    folder = Path(plan["cadence"]).parent
    pins = fit["cadence_archive"]
    register = read_pinned(Path(plan["cadence"]), pins["registration_sha256"])
    capture = read_pinned(folder / "stock/summary.json", pins["capture_sha256"])
    bank = {
        k: index_by(
            read_pinned(
                folder / (k + "-clock") / "recognition/summary.json",
                register["input_sha256"][k],
            )["rows"],
            "parent",
        )
        for k in ("human", "native")
    }
    rows = index_by(capture["rows"], "id")
    targets = {}
    for item in register["qualified"]:
        k = item["native_reference"]
        if targets.setdefault(k, item["neutral"]) != item["neutral"]:
            raise ValueError("Nonunique neutral reference")
    for k, h in targets.items():
        if k in entries:
            raise ValueError("Overlapping delivery references")
        entries[k] = (
            folder / "native-clock",
            folder / "human-clock",
            rows[k],
            bank["native"][k],
            bank["human"][h],
        )
    return entries


def stage(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    fit = read_pinned(Path(plan["fit"]), plan["fit_sha256"])
    items = inventory(plan, fit)
    data, cases = [], []
    for split in ("train", "validation"):
        for previous in fit[split]["rows"]:
            key = previous["id"]
            if Path(key).name != key:
                raise ValueError("Invalid case id")
            base, reference, r, native, human = items.pop(key)
            text = " ".join(MARKUP.sub("", r["tagged_text"]).split())
            if (
                r["waveform_sha256"] != native["hash"]
                or not r["native_replay_exact"]
                or not words(text)
                or abs(native["seconds"] - previous["original_end_s"]) > 1e-5
                or human["speaker"] not in fit[split + "_speakers"]
            ):
                raise ValueError(f"Changed timing input {key}")
            row = {
                "id": key,
                "split": split,
                "text": text,
                "speaker": human["speaker"],
                "prior": previous,
                "dwell": longest_hold(r),
                "cursor": r["text_alignment"]["pre_step_cursors"],
            }
            for name, directory, ctc in (
                ("native", base, native),
                ("human", reference, human),
            ):
                source = (directory / ctc["file"]).resolve(strict=True)
                if not source.is_relative_to(Path(plan["fit"]).resolve().parent.parent):
                    raise ValueError("Unregistered waveform path")
                x = pcm16(source, ctc["hash"])
                if abs(len(x) / 24000 - ctc["seconds"]) > 1e-5:
                    raise ValueError("Inconsistent PCM clock")
                label = key + "-" + name
                row[name] = {"id": label, "ctc": ctc}
                cases.append(
                    (
                        source,
                        {
                            "file": "audio/" + label + ".wav",
                            "id": label,
                            "text": text,
                            "language": "en",
                            "waveform_sha256": ctc["hash"],
                            "samples": len(x),
                            "max_arrival_gap_ms": None,
                        },
                    )
                )
            data.append(row)
    if len(data) != 108 or len({r["id"] for r in data}) != len(data):
        raise ValueError("Changed inventory")
    (args.root / "audio").mkdir()
    for src, case in cases:
        dest = args.root / case["file"]
        copyfile(src, dest)
        if digest(dest) != case["waveform_sha256"]:
            raise ValueError("Copied source changed")
    write_json(args.root / "catalog.json", {"cases": [case for _, case in cases]})
    write_json(
        args.root / "pairs.json",
        {
            "plan_sha256": args.plan_sha256,
            "catalog_sha256": digest(args.root / "catalog.json"),
            "rows": data,
        },
    )
    print(f"Verified {len(data)} pairs with {len(cases)} tracks")


def hold_report(cursor, suffix, word_end):
    if not suffix or not cursor or sorted(cursor) != cursor:
        raise ValueError("Missing or invalid ending cursor")
    last = suffix[0] - 1
    spoken = sum(t == last for t in cursor)
    marks = sum(t in suffix for t in cursor)
    # These are frame allocation times. Acoustic output is delayed relative to text allocation.
    after = [t for i, t in enumerate(cursor) if emitted_codes(i) * 0.04 >= word_end]
    return {
        "last_token_steps": spoken,
        "punctuation_steps": marks,
        "late_steps": len(after),
        "late_spoken": sum(t <= last for t in after),
        "late_punctuation": sum(t in suffix for t in after),
        "late_stop": sum(t > suffix[-1] for t in after),
    }


def summarize(rows):
    paired = [r for r in rows if r["native"] is not None and r["human"] is not None]
    if not paired:
        raise ValueError("No supported pairs")
    result = {"pairs": len(rows), "supported": len(paired)}
    for k in ("human", "native"):
        result[k] = {
            "unsupported": [r["id"] for r in rows if r[k] is None],
            "median_tail_s": float(
                np.median([r[k]["duration_s"] - r[k]["last_end_s"] for r in paired])
            ),
            "active_s": round(sum(r[k]["active_s"] for r in paired), 3),
            "long": [r["id"] for r in paired if r[k]["active_s"] > 0.5],
        }
    result["native_long_without_paired_clock"] = [
        r["id"]
        for r in rows
        if r["human"] is None and r["native"] and r["native"]["active_s"] > 0.5
    ]
    result["held_speech_endings"] = {}
    for name, takes in (
        ("long", [r for r in paired if r["native"]["active_s"] > 0.5]),
        ("other", [r for r in paired if r["native"]["active_s"] <= 0.5]),
    ):
        result["held_speech_endings"][name] = {
            "n": len(takes),
            "triggered": sum(r["prior"]["exit_ready_s"] is not None for r in takes),
            **{
                k: sum(r["holds"][k] for r in takes)
                for k in ("late_spoken", "late_punctuation", "late_stop")
            },
        }
    return result


def score(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    fit = read_pinned(Path(plan["fit"]), plan["fit_sha256"])
    inputs = read_pinned(args.root / "pairs.json", args.pairs_sha256)
    if (
        digest(args.tokenizer) != fit["tokenizer_sha256"]
        or inputs["plan_sha256"] != args.plan_sha256
    ):
        raise ValueError("Changed training registration")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    catalog = read_pinned(args.root / "catalog.json", inputs["catalog_sha256"])
    asr = read_pinned(args.root / "whisper.json", args.whisper_sha256)
    if (
        asr["catalog_sha256"] != inputs["catalog_sha256"]
        or asr["temperature_fallback"]
        or asr["device"] != "cpu"
        or asr["asr_model_sha256"] != args.asr_sha256
        or asr["compute_type"] != "int8"
    ):
        raise ValueError("Changed independent recognition")
    cases = index_by(catalog["cases"], "id")
    identified = index_by(asr["rows"], "id")
    items = inventory(plan, fit)
    output = []
    previous = {
        name: index_by(fit[name]["rows"], "id") for name in ("train", "validation")
    }
    for item in inputs["rows"]:
        key = item["id"]
        _, _, original, native, human = items.pop(key)
        old = previous[item["split"]].pop(key)
        text = item["text"]
        cursor = original["text_alignment"]
        if (
            old != item["prior"]
            or item["cursor"] != cursor["pre_step_cursors"]
            or item["dwell"] != longest_hold(original)
            or text != " ".join(MARKUP.sub("", original["tagged_text"]).split())
        ):
            raise ValueError("Changed original trace")
        suffix = punctuation_suffix(cursor["token_ids"], tokenizer, fit["cue_token"])
        row = {k: item[k] for k in ("id", "text", "split", "speaker", "prior", "dwell")}
        for arm, registered in (("native", native), ("human", human)):
            k = item[arm]["id"]
            observed = identified.pop(k)
            file = cases.pop(k)
            if (
                k != key + "-" + arm
                or file["file"] != "audio/" + k + ".wav"
                or registered != item[arm]["ctc"]
                or registered["hash"] != observed["input_sha256"]
                or registered["hash"] != file["waveform_sha256"]
                or observed["reference"] != text
                or abs(registered["seconds"] - observed["duration_s"]) > 1e-5
            ):
                raise ValueError("Clock and source mismatch")
            pcm = pcm16(args.root / file["file"], registered["hash"])
            intervals = supported_words(text, registered, observed)
            stats = activity(pcm, text, intervals)
            if stats:
                stats["duration_s"] = len(pcm) / 24000
                stats["timing"] = intervals[len(words(text)) - 1]
            row[arm] = stats
        if row["native"] is not None:
            row["holds"] = hold_report(
                item["cursor"], suffix, row["native"]["last_end_s"]
            )
        output.append(row)
    if cases or identified or any(previous.values()):
        raise ValueError("Incomplete source pairing")
    summary = {
        name: summarize([r for r in output if r["split"] == name]) for name in previous
    }
    write_json(
        args.out,
        {
            "scope": plan["scope"],
            "code_sha256": digest(Path(__file__)),
            "pairs_sha256": args.pairs_sha256,
            "whisper_sha256": args.whisper_sha256,
            "plan_sha256": args.plan_sha256,
            "summary": summary,
            "rows": output,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--root", type=Path, required=True)
    subs = cli.add_subparsers(dest="action", required=True)
    subs.add_parser("stage")
    cmd = subs.add_parser("score")
    for name in ("pairs", "whisper", "asr"):
        cmd.add_argument("--" + name + "-sha256", required=True)
    cmd.add_argument("--tokenizer", type=Path, required=True)
    cmd.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    (score if args.action == "score" else stage)(args)
