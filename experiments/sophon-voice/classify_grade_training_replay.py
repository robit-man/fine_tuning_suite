"""Register clean native donor takes for paired on-policy lexical rehearsal."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import read_clocks
from score_native_grade_response import blocks, registration
from training_suite.evals.transcription import word_error_counts


GRADES = ("low", "medium", "high")
CLOCK_FIELDS = ("text_alignment", "native_adapter_plans", "native_decoder_batches", "replay_samples")


def tail_words(expected, observed):
    expected = re.findall(r"\w+", expected.casefold())
    observed = re.findall(r"\w+", observed.casefold())
    if observed[:len(expected)] == expected:
        return observed[len(expected):]
    return []


def timeline_delta(bad, donor):
    failure, clean = bad["text_alignment"], donor["text_alignment"]
    if any(failure[key] != clean[key] for key in ("token_ids", "text_context_length", "register")):
        raise ValueError("Same-script captures diverged during text preparation")
    old = Counter(clean["pre_step_cursors"])
    new = Counter(failure["pre_step_cursors"])
    return {"samples_delta": bad["replay_samples"] - donor["replay_samples"],
            "last_cursors": [clean["pre_step_cursors"][-1], failure["pre_step_cursors"][-1]],
            "dwell_delta": {index: new[index] - old[index] for index in sorted(new.keys() | old.keys())
                            if new[index] != old[index]},
            "punctuation_advance": {"clean": donor["punctuation_advance_frames"], "bad": bad["punctuation_advance_frames"]}}


def choose_donor(bad, controls, edits, grade):
    """Prefer an exact-clock, same-grade reference before a neighboring grade."""
    clean = [arm for arm in controls if edits[arm] == [0, 0]]

    def priority(arm):
        different_clock = any(controls[arm][field] != bad[field] for field in CLOCK_FIELDS)
        if arm == "stock":
            return different_clock, len(GRADES), arm
        return different_clock, abs(GRADES.index(arm.removeprefix("reference-")) - GRADES.index(grade)), arm

    if not clean:
        return None, False
    best = min(clean, key=priority)
    return best, not priority(best)[0]


def run(args):
    plan, scripts, arms = registration(args)
    capture = args.root / "capture-train"
    native = read_pinned(capture / "summary.json", digest(capture / "summary.json"))
    source_path = capture / "source.json"
    source = read_pinned(source_path, digest(source_path))
    expected = {f"{case['id']}-{arm}" for case in scripts for arm in arms}
    takes = {row["id"]: row for row in native["rows"]}
    if (source["response_plan_sha256"] != args.plan_sha256 or source["response_split"] != "train"
            or source["punctuation_fit_sha256"] != plan["punctuation_fit_sha256"] or not source.get("text_memory")
            or not native["planned"] == native["completed"] == native["replay_exact"] == len(expected)
            or takes.keys() != expected or len(takes) != len(native["rows"])):
        raise ValueError("Expected the complete training-only generated cohort and both captured clocks")
    ctc, whisper = {}, {}
    for index, block in enumerate(blocks(scripts)):
        reads = {f"{case['id']}-{arm}": takes[f"{case['id']}-{arm}"] for case in block for arm in arms}
        ctc_rows, whisper_rows = read_clocks(args.root / f"clock-train/block-{index:02d}", reads)
        ctc.update(ctc_rows)
        whisper.update(whisper_rows)
    pairs, timing, gains, stable, unmatched, all_rows = [], [], [], [], [], []
    for script in scripts:
        key, text = script["id"], script["text"]
        examples, edits, recognized, intervals = {}, {}, {}, {}
        for arm in arms:
            identifier = f"{key}-{arm}"
            a, b = ctc[identifier], whisper[identifier]
            example = takes[identifier]
            if (example["tagged_text"] != text or not example["native_replay_exact"]
                    or not example["waveform_sha256"] == a["hash"] == b["input_sha256"]):
                raise ValueError(f"Different clocks, audio or wording on {identifier}")
            examples[arm] = example
            recognized[arm] = [a["decoded"], b["transcript"]]
            edits[arm] = [word_error_counts(text, transcript)[0] for transcript in recognized[arm]]
            intervals[arm] = supported_words(text, a, b)
        controls = {arm: row for arm, row in examples.items() if not arm.startswith("current-")}
        for grade in GRADES:
            reference, current = f"reference-{grade}", f"current-{grade}"
            first, second = edits[reference], edits[current]
            worsening = [right > left for left, right in zip(first, second, strict=True)]
            improving = [right < left for left, right in zip(first, second, strict=True)]
            case = {"script": key, "style": script["style"], "grade": grade, "condition": current,
                    "reference_edits": first, "current_edits": second}
            all_rows.append(case)
            if second == [0, 0]:
                stable.append({**case, "id": examples[current]["id"], "latent_sha256": examples[current]["latent_sha256"],
                               "pcm_sha256": examples[current]["waveform_sha256"]})
                if any(improving):
                    gains.append(case)
            if not any(worsening):
                continue
            donor, matched = choose_donor(examples[current], controls, edits, grade)
            contrast = {**case, "id": examples[current]["id"], "bad_latent_sha256": examples[current]["latent_sha256"],
                        "bad_pcm_sha256": examples[current]["waveform_sha256"], "transcripts": recognized[current],
                        "new_tail_words": [tail_words(text, speech) for speech in recognized[current]],
                        "improvements_on_other_clock": any(improving)}
            if donor is None:
                unmatched.append(contrast)
                continue
            clean, bad = examples[donor], examples[current]
            contrast.update({"retained_condition": donor, "donor_id": clean["id"],
                             "retained_latent_sha256": clean["latent_sha256"], "retained_pcm_sha256": clean["waveform_sha256"],
                             "new_unconfirmed_words": sorted(intervals[donor].keys() - intervals[current].keys()),
                             "timeline": timeline_delta(bad, clean)})
            if matched:
                pairs.append(contrast)
            else:
                timing.append(contrast)
    write_json(args.root / "contrasts.json", {
        "scope": "Matched same-script original Talker training takes. No protected speech included. Word clocks propose supervision and do not establish an audible error by themselves.",
        "plan_sha256": args.plan_sha256, "capture_sha256": digest(capture / "summary.json"),
        "capture_source_sha256": digest(source_path), "source_sha256": digest(Path(__file__)),
        "clock_evidence_sha256": digest(args.root / "clock-evidence.sha256"), "scripts": len(scripts),
        "takes": len(expected), "matched_donors": len(pairs), "timing_regressions": len(timing),
        "regressions": len(pairs) + len(timing) + len(unmatched), "reciprocals": len(gains),
        "stable_current_takes": len(stable), "pairs": pairs, "timing_pairs": timing,
        "no_clean_donor": unmatched, "clean_current_rehearsal": stable, "gains": gains, "grade_checks": all_rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.set_defaults(split="train")
    run(parser.parse_args())
