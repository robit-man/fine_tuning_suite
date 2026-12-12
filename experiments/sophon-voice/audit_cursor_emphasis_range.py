"""Bound emphasis ordering with observed native waveforms, using training examples only."""

import argparse
from collections import Counter
from itertools import pairwise, product
import math
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_native_emphasis_strength import local_word_observation
from training_suite.evals.transcription import word_error_rate


ARMS = ("cursor-low", "stock", "cursor-high")
RECOGNIZERS = {"ctc": "ctc/summary.json", "whisper": "whisper.json"}
TOLERANCE = 1e-7


def ordering(responses, sequence):
    return tuple(
        left in responses and right in responses and responses[right] - responses[left] > TOLERANCE
        for left, right in pairwise(sequence)
    )


def best_order(responses, eligible, anchors):
    return max(sum(ordering(responses, sequence)) for sequence in product(eligible, anchors, eligible))


def lexical_score(folder, recognized, text, link):
    expected, spoken = words(text), words(recognized["decoded"])
    observation = local_word_observation(
        folder, recognized, link["matched_context"], min(link["word_indices"][0], 1)
    )
    return {
        "edits": round(word_error_rate(" ".join(expected), " ".join(spoken)) * len(expected)),
        "opening": expected[:1] == spoken[:1],
        "context": observation is not None,
    }, observation


def main(args):
    run = args.capture
    original = read_pinned(run / "comparison.json", args.comparison_sha256)
    registration = read_pinned(run / "registration.json", original["registration_sha256"])
    contract = read_pinned(args.contract, registration["contract"])
    links = contract["case_links"]
    if registration["held_out_opened"] or any(link["split"] != "train" for link in links.values()):
        raise ValueError("The diagnostic requires exclusively training scripts")
    human = read_pinned(args.human, args.human_sha256)
    scale_source = read_pinned(args.scales, args.scales_sha256)
    if human["contract_sha256"] != registration["contract"]:
        raise ValueError("Human targets do not match the registered training contract")
    scales = scale_source["loss_scale"]
    contrast = {row["case"]: row["human_contrast"] for row in human["rows"]}
    manifest = read_pinned(run / "ctc-input.json", original["input_sha256"])
    registered = {row["parent"]: row for row in manifest["review"]}
    graph = read_pinned(run / "graph-check.json", original["graph_sha256"])
    by_arm = {arm: {row["id"]: row for row in evidence["marked"]} for arm, evidence in graph["arms"].items()}
    recognitions = {}
    for engine, source in RECOGNIZERS.items():
        result = read_pinned(run / source, original["recognition_sha256"][engine])
        if result["input_sha256"] != original["input_sha256"]:
            raise ValueError(f"Mismatched input for {engine}")
        rows = {row["parent"]: row for row in result["rows"]}
        if rows.keys() != registered.keys() or len(rows) != len(result["rows"]):
            raise ValueError(f"Incomplete matched recognition for {engine}")
        recognitions[engine] = rows
    for name, item in registered.items():
        source = item["playback"]
        checksum = digest(run / source["file"])
        if item["review_stratum"] != "training" or checksum != source["sha256"] or any(
            rows[name]["hash"] != checksum or rows[name]["file"] != source["file"] for rows in recognitions.values()
        ):
            raise ValueError(f"Invalid training waveform linkage for {name}")

    archived = {row["id"]: row for row in original["graded_response_diagnostic"]["rows"]}
    totals = Counter()
    failures = Counter()
    report = []
    for case, link in links.items():
        metrics, responses = {}, {}
        target = contrast[case]
        for arm in ARMS:
            name = f"{arm}/{case}"
            text = registered[name]["annotation"]
            scores = {engine: lexical_score(run, rows[name], text, link) for engine, rows in recognitions.items()}
            metrics[arm] = {engine: score for engine, (score, _) in scores.items()}
            observation = scores["ctc"][1]
            if target is not None and observation is not None:
                responses[arm] = sum(observation[key] * target[key] / scale**2 for key, scale in scales.items())

        # The same paired neutral observation cancels in the difference of the normalized projections.
        if case in archived:
            low, stock, high = (responses[arm] for arm in ARMS)
            reference = archived[case]
            if not (math.isclose(stock - low, reference["lower_to_stock"], abs_tol=1e-9)
                    and math.isclose(high - stock, reference["stock_to_higher"], abs_tol=1e-9)):
                raise ValueError(f"Archived acoustic ordering could not be reproduced for {case}")

        retained, exact_opening = ["stock"], ["stock"]
        reasons = {}
        for arm in ("cursor-low", "cursor-high"):
            safety = by_arm[arm][case]
            reasons[arm] = []
            if not safety["pre_marker_exact"]:
                reasons[arm].append("pre_marker_latents")
            for engine, score in metrics[arm].items():
                stock = metrics["stock"][engine]
                if score["edits"] > stock["edits"]:
                    reasons[arm].append(f"{engine}_word_edits")
                for check in ("opening", "context"):
                    if stock[check] and not score[check]:
                        reasons[arm].append(f"{engine}_{check}")
            failures.update(reasons[arm])
            if not reasons[arm]:
                retained.append(arm)
                if safety["timed_opening"] and safety["first_word_pcm_exact"]:
                    exact_opening.append(arm)

        orders = {
            "gain_order_on_archived_complete_cases": sum(ordering(responses, ARMS)) if case in archived else 0,
            "gain_order_including_partial_cases": sum(ordering(responses, ARMS)),
            "stock_anchored_without_lexical_constraints": best_order(responses, ARMS, ("stock",)),
            "stock_anchored_with_lexical_retention": best_order(responses, retained, ("stock",)),
            "stock_anchored_with_exact_opening_pcm": best_order(responses, exact_opening, ("stock",)),
            "any_anchor_with_lexical_retention": best_order(responses, retained, retained),
        }
        totals.update(orders)
        report.append({"case": case, "script_sha256": link["text_sha256"], "scores": metrics,
                       "projection": responses, "rejections": reasons, "orders": orders})

    registered_edges = 2 * len(report)
    result = {
        "scope": "Training-only post-hoc upper bound using pinned native audio and archived recognition",
        "policy_fit": False,
        "comparison_sha256": args.comparison_sha256,
        "human_sha256": args.human_sha256,
        "scales_sha256": args.scales_sha256,
        "cases": len(report),
        "scripts": len({row["script_sha256"] for row in report}),
        "registered_edges": registered_edges,
        "edges_at_75_percent": math.ceil(.75 * registered_edges),
        "order_counts": dict(totals),
        "rejection_counts": dict(failures),
        "rows": report,
    }
    write_json(args.output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("contract", type=Path)
    parser.add_argument("human", type=Path)
    parser.add_argument("scales", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--comparison-sha256", required=True)
    parser.add_argument("--human-sha256", required=True)
    parser.add_argument("--scales-sha256", required=True)
    main(parser.parse_args())
