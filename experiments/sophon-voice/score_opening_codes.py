"""Check archived controls, text retention and shared pickup in opening interventions."""

import re
import wave
from argparse import ArgumentParser
from pathlib import Path

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, write_json
from audit_opening_frames import describe, waveform
from evaluate_native_cue_contract import post_word_audio
from fit_opening_codes import tokenized
from score_e2_content import lexical

from training_suite.sophon_speech import MARKUP


def arm_measures(rows, name, folder, content, stock):
    ctc = read_pinned(folder / "ctc/summary.json", content["ctc_sha256"])
    whisper = read_pinned(folder / "whisper.json", content["whisper_sha256"])
    if (
        ctc["aligner_sha256"] != stock["aligner_sha256"]
        or whisper["asr_model_sha256"] != stock["asr_sha256"]
        or ctc["device"] != "cpu"
        or whisper["device"] != "cpu"
        or whisper["temperature_fallback"]
    ):
        raise ValueError("Word scorer changed")
    by_id = {row["parent"]: row for row in ctc["rows"]}
    asr = {row["id"]: row for row in whisper["rows"]}
    if not len(by_id) == len(ctc["rows"]) == len(asr) == len(whisper["rows"]) == len(rows):
        raise ValueError("Missing or duplicate word evidence")
    plain = []
    known = set()
    cases = {}
    for row, clip in zip(rows, content["cases"], strict=True):
        key = row["id"]
        take = row["arms"][name]
        reference = " ".join(MARKUP.sub("", row["text"]).split())
        source = folder.parent / "replay" / take["file"]
        a, b = by_id[key], asr[key]
        if (
            key != clip["id"]
            or row["language"] != clip["language"]
            or row["language"] != "en"
            or clip["text"] != reference
            or reference != b["reference"]
            or not take["sha256"] == a["hash"] == b["input_sha256"] == clip["waveform_sha256"] == digest(source)
            or row["samples"] != clip["samples"]
        ):
            raise ValueError("Recognition belongs to another sample")
        intervals = supported_words(reference, a, b)
        support = 0 in intervals
        after = post_word_audio(source, reference, intervals)
        results = {}
        for clock, text in (("ctc", a["decoded"]), ("whisper", b["transcript"])):
            errors, total = lexical(reference, text, "en")
            results[clock] = {"edits": errors, "words": total, "transcript": text}
        cases[key] = {
            "first": support,
            "last": len(tokenized(reference)) - 1 in intervals,
            "after": after["active_s"] if after is not None else None,
            "results": results,
        }
        # Choose the same original IDs for all arms, even if a candidate collapses two outputs.
        if not MARKUP.search(row["text"]) and row["stock_sha256"] not in known:
            plain.append({"id": key, "first": tokenized(reference)[0], "pcm": waveform(source, take["sha256"])})
            known.add(row["stock_sha256"])
    profile = describe(plain)
    opening = profile["windows"][0]
    return {
        "cases": cases,
        "profile": profile,
        "level_dbfs": opening["median_rms_dbfs"],
        "correlation": opening["pcm_40ms"]["median"],
        "first_support": sum(r["first"] for r in cases.values()),
        "endpoints": sum(r["after"] is not None for r in cases.values()),
        "words": sum(r["results"]["ctc"]["words"] for r in cases.values()),
        **{clock: sum(r["results"][clock]["edits"] for r in cases.values()) for clock in ("ctc", "whisper")},
    }


def contrast(stock, exp, plan, controls):
    if stock["words"] != exp["words"] or stock["profile"]["ids"] != exp["profile"]["ids"]:
        raise ValueError("Mismatched acoustic or lexical denominator")
    missed = []
    lost = []
    increased = []
    gained = []
    regressions = {"ctc": [], "whisper": []}
    paired = 0
    for key, row in stock["cases"].items():
        other = exp["cases"][key]
        if row["first"] and not other["first"]:
            missed.append(key)
        if not row["first"] and other["first"]:
            gained.append(key)
        if row["after"] is not None:
            if other["after"] is None:
                lost.append(key)
            else:
                paired += 1
                if other["after"] - row["after"] >= plan["active_increase_s"] - 1e-9:
                    increased.append(key)
        for clock, failures in regressions.items():
            if other["results"][clock]["edits"] > row["results"][clock]["edits"]:
                failures.append(key)
    level_drop = stock["level_dbfs"] - exp["level_dbfs"]
    gates = {
        **controls,
        "lower_opening_level": level_drop >= plan["minimum_level_drop_db"],
        "lower_shared_signal": stock["correlation"] > 0
        and exp["correlation"] <= stock["correlation"] * plan["signal_ratio"],
        "no_added_first_word_misses": not missed,
        "retain_word_accuracy": all(exp[k] <= stock[k] for k in regressions),
        "no_individual_word_regressions": not any(regressions.values()),
        "no_new_trailing_activity": paired > 0 and not increased,
    }
    if set(gates) != set(plan["gates"]):
        raise ValueError("Decision is incomplete")
    return {
        "gates": gates,
        "passed": sum(gates.values()),
        "total": len(gates),
        "passes": all(gates.values()),
        "drop_db": level_drop,
        "missed": missed,
        "gained": gained,
        "lost_endpoints": lost,
        "regressions": regressions,
        "paired": paired,
        "increased": increased,
    }


def check_source(root, row):
    """Recompute the tail from PCM bytes. Never infer identity from similar RMS."""
    batch = row["arms"]
    base = batch["stock"]
    for name in ("pitch_sha256", "source_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", base[name]) or any(take[name] != base[name] for take in batch.values()):
            raise ValueError("Original excitation was not preserved")

    def suffix(take):
        with wave.open(str(root / "replay" / take["file"])) as file:
            if (file.getnchannels(), file.getframerate(), file.getsampwidth(), file.getnframes()) != (
                1,
                24000,
                2,
                row["samples"],
            ):
                raise ValueError("Incorrect replay clock")
            if file.getnframes() <= 12000:
                raise ValueError("Missing the post-opening control interval")
            file.setpos(12000)
            pcm = file.readframes(file.getnframes() - 12000)
            if len(pcm) != 2 * (file.getnframes() - 12000):
                raise ValueError("Truncated audio")
            return pcm

    original = suffix(base)
    exact = {key: suffix(take) == original for key, take in batch.items()}
    if any(batch[k]["later_identical"] != v for k, v in exact.items()):
        raise ValueError("Excitation log and WAV disagree")
    return exact


def source_evidence(root, renders, plan):
    pin = renders["excitation_plan_sha256"]
    protocol = read_pinned(root / "excitation-plan.json", pin)
    original = read_pinned(root / "previous-renders.json", protocol["previous_render_sha256"])
    rise = plan.get("kind") in ("opening_rise_v1", "opening_distribution_v1", "opening_retention_v1", "opening_path_v1")
    expected_parent = renders
    if rise:
        if plan["parent_render"] != protocol["previous_render_sha256"]:
            raise ValueError("Different parent render")
        expected_parent = {"plan_sha256": plan["parent_plan"], "fit_sha256": plan["parent_fit"]}
    if (
        protocol["mode"] != "original_excitation"
        or protocol["preserve_after_ms"] != 500
        or protocol["primary"] != plan["primary"]
        or (not rise and plan.get("kind") != "opening_acoustics_v1")
        or any(
            protocol[k] != renders[k] or original[k] != expected_parent[k] for k in ("fit_sha256", "plan_sha256")
        )
        or original["voice_sha256"] != renders["voice_sha256"]
    ):
        raise ValueError("Changed original model or protocol")
    totals = {k: 0 for k in plan["arms"]}
    for row, previous in zip(renders["rows"], original["rows"], strict=True):
        if row["id"] != previous["id"] or row["stock_sha256"] != previous["stock_sha256"]:
            raise ValueError("Different original comparison")
        if rise and any(
            row["arms"]["stock"][k] != previous["arms"]["stock"][k]
            for k in ("pitch_sha256", "source_sha256", "sha256")
        ):
            raise ValueError("Original controls changed across fits")
        for arm, matched in check_source(root, row).items():
            totals[arm] += matched
    return {"pin": pin, "source_identity": len(renders["rows"]), "later_identity": totals}


def run(args):
    root = args.root
    plan = read_pinned(root / "plan.json", args.plan_sha256)
    renders = read_pinned(root / "replay/renders.json", args.render_sha256)
    fit = read_pinned(root / "fit/fit.json", renders["fit_sha256"])
    rise = plan.get("kind") in ("opening_rise_v1", "opening_distribution_v1", "opening_retention_v1", "opening_path_v1")
    if rise and not renders.get("excitation_plan_sha256"):
        raise ValueError("The rise fit requires original pitch evidence")
    expected = [
        "stock",
        "zero",
        *(("level", "joint") if rise or plan.get("kind") == "opening_acoustics_v1" else ("vector", "localized")),
    ]
    if (
        plan["arms"] != expected
        or plan["primary"] != expected[-1]
        or renders["plan_sha256"] != args.plan_sha256
        or fit["plan_sha256"] != args.plan_sha256
        or renders["arms"] != plan["arms"]
    ):
        raise ValueError("Changed experiment")
    original = read_pinned(Path(plan["panel"]["path"]) / "summary.json", plan["panel"]["summary"])
    rows = renders["rows"]
    if not rows or len({r["id"] for r in rows}) != len(rows) or not any(r["protected"] for r in rows):
        raise ValueError("Require a complete panel with explicit events")
    for row, old in zip(rows, original["rows"], strict=True):
        if (
            set(row["arms"]) != set(expected)
            or row["id"] != old["id"]
            or row["stock_sha256"] != old["waveform_sha256"]
            or row["text"] != old["tagged_text"]
            or row["samples"] != old["replay_samples"]
            or row["protected"] != row["text"].lstrip().startswith("[")
        ):
            raise ValueError("Different archive or event protection")
        for take in row["arms"].values():
            if Path(take["file"]).name != take["file"] or take["sha256"] != digest(root / "replay" / take["file"]):
                raise ValueError("Waveform changed")
    pins = dict(args.score)
    if len(pins) != len(args.score) or set(pins) != set(expected) - {"zero"}:
        raise ValueError("Need all three transcription receipts")
    scores = {key: read_pinned(root / f"native-{key}" / "content-score.json", pin) for key, pin in pins.items()}
    arms = {}
    for key, data in scores.items():
        if data["arm"] != key or data["source_sha256"] != args.render_sha256:
            raise ValueError("Scored wrong arm")
        arms[key] = arm_measures(rows, key, root / f"native-{key}", data, scores["stock"])

    def identical(arm, subset):
        return sum(r["stock_sha256"] == r["arms"][arm]["sha256"] for r in subset)

    events = [r for r in rows if r["protected"]]
    comparisons = {}
    extra = {}
    if "excitation_plan_sha256" in renders:
        extra["excitation"] = source_evidence(root, renders, plan)
        plan = {**plan, "gates": [*plan["gates"], "native_excitation", "later_pcm"]}
    for key in expected[2:]:
        controls = {
            "archived_pcm": identical("stock", rows) == len(rows),
            "zero_pcm": identical("zero", rows) == len(rows),
            "marked_events": identical(key, events) == len(events),
        }
        if extra:
            controls["native_excitation"] = extra["excitation"]["source_identity"] == len(rows)
            controls["later_pcm"] = extra["excitation"]["later_identity"][key] == len(rows)
        comparisons[key] = contrast(arms["stock"], arms[key], plan, controls)
        comparisons[key]["event_identity"] = identical(key, events)
    write_json(
        args.out,
        {
            "plan_sha256": args.plan_sha256,
            "render_sha256": args.render_sha256,
            "score_sha256": pins,
            **extra,
            "arms": arms,
            "decision": comparisons,
            "primary": plan["primary"],
            "passes": comparisons[plan["primary"]]["passes"],
            "count": len(rows),
            "events": len(events),
            "originals": identical("stock", rows),
            "zero": identical("zero", rows),
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for field in ("root", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    for field in ("plan-sha256", "render-sha256"):
        cli.add_argument("--" + field, required=True)
    cli.add_argument("--score", nargs=2, action="append", required=True)
    run(cli.parse_args())
