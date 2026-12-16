"""Register training-only waveform contrasts for native decoder component replay."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from classify_grade_training_replay import CLOCK_FIELDS


ARMS = ("stock", "zero", "light", "strong")


def exact_donor(candidate, alternatives, takes, edits):
    """Prefer a clean conditioned recording when the native schedules match."""
    clean = [arm for arm in alternatives if edits[arm] == [0, 0]]
    donor = next((arm for arm in clean if all(
        takes[candidate][field] == takes[arm][field] for field in CLOCK_FIELDS
    )), None)
    if donor is not None:
        return donor, "same-timeline"
    return None, "changed-timeline" if clean else "no-clean-donor"


def prepare(args):
    plan = read_pinned(args.registration, args.registration_sha256)
    score = read_pinned(args.score, args.score_sha256)
    if score.get("split") != "train" or score["registration_sha256"] != args.registration_sha256:
        raise ValueError("Use independent word scores on the registered fitting split")
    native = read_pinned(args.capture / "summary.json", score["capture_sha256"])
    source = read_pinned(args.capture / "source.json", score["capture_source_sha256"])
    if (source.get("graded_split") != "train" or source.get("script_registration_sha256") != args.registration_sha256
            or source["grading_fit_sha256"] != args.fit_sha256):
        raise ValueError("The capture must bind the fitting split and sealed graded weights")
    registered = {row["id"]: row for row in plan["rows"] if row["split"] == "train"}
    scored = {row["id"]: row for row in score["rows"]}
    takes = {row["id"]: row for row in native["rows"]}
    expected = {f"{key}-{arm}" for key in registered for arm in ARMS}
    if (registered.keys() != scored.keys() or takes.keys() != expected or len(score["rows"]) != len(scored)
            or not native["planned"] == native["completed"] == native["replay_exact"] == len(expected)):
        raise ValueError("The scored and byte-exact native cohorts must cover all registered fitting takes")
    zeros = {row["id"]: row for row in score["zero_identity"]}
    if zeros.keys() != registered.keys() or any(
        not (row["zero_pcm_exact"] and row["zero_frames_exact"]) for row in zeros.values()
    ):
        raise ValueError("Exact zero-strength controls are required for the component comparison")

    regressions, pairs = [], []
    for key, case in registered.items():
        scored_case = scored[key]
        by_arm = {arm: takes[f"{key}-{arm}"] for arm in ARMS}
        for arm, take in by_arm.items():
            if (take["tagged_text"] != case["text"] or not take["native_replay_exact"]
                    or take["waveform_sha256"] != scored_case["arms"][arm]["sha256"]
                    or take["waveform_sha256"] != take["replay_sha256"]):
                raise ValueError(f"The scoring audio or native timeline changed for {key}-{arm}")
        if by_arm["zero"]["waveform_sha256"] != by_arm["stock"]["waveform_sha256"]:
            raise ValueError(f"Zero-strength audio changed for {key}")
        edits = {arm: scored_case["arms"][arm]["edit_counts"] for arm in ARMS}
        for active, other in (("light", "strong"), ("strong", "light")):
            if args.stock_factorial:
                same_clock = all(by_arm[active][field] == by_arm["stock"][field] for field in CLOCK_FIELDS)
                row = {"script": key, "style": case["style"], "condition": active,
                       "retained_condition": "stock" if same_clock else None,
                       "status": "same-timeline" if same_clock else "changed-timeline", "word_edits": edits}
                (pairs if same_clock else regressions).append(row)
                continue
            if not any(current > stock for current, stock in zip(edits[active], edits["stock"], strict=True)):
                continue
            donor, status = exact_donor(active, (other, "stock"), by_arm, edits)
            row = {"script": key, "style": case["style"], "condition": active,
                   "retained_condition": donor, "status": status,
                   "word_edits": edits}
            regressions.append(row)
            if donor is not None:
                pairs.append(row)

    output = {
        "scope": "Fitting-only generated word regressions relative to stock with an exactly timed clean donor",
        "plan_sha256": args.registration_sha256, "score_sha256": args.score_sha256,
        "capture_sha256": score["capture_sha256"], "capture_source_sha256": score["capture_source_sha256"],
        "grading_fit_sha256": args.fit_sha256, "registered_cases": len(registered),
        "conditioned_takes": 2 * len(registered), "pairs": pairs,
    }
    if args.stock_factorial:
        output.update(scope="Fitting-only stock and directed audio with matching native timelines",
                      comparison="stock-factorial", unmatched=regressions)
    else:
        output.update(regression_counts=dict(Counter(row["status"] for row in regressions)), regressions=regressions)
    write_json(args.out, output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "score", "capture", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("registration-sha256", "score-sha256", "fit-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--stock-factorial", action="store_true",
                        help="Register all stock/grade pairs with the same native timeline")
    prepare(parser.parse_args())
