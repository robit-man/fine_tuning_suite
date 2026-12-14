"""Create a shareable, aggregate-only report from sealed native reply evidence."""

import argparse
import json
from pathlib import Path

from build_report import build, pinned


ARMS = ("frozen", "adapted")


def measure(source, pointer, denominator, denominator_source):
    result = {"value": {"source": source, "pointer": pointer}}
    if denominator:
        result["denominator"] = {"source": denominator_source or source, "pointer": denominator}
    return result


def manifest(args):
    attribution = json.loads(pinned(args.attribution, args.attribution_sha256))
    decision = json.loads(pinned(args.decision, args.decision_sha256))
    counts = attribution["counts_by_task"]
    pairs = attribution["matched_pairs"]
    if (pairs <= 0 or len(attribution["attempts"]) != 2 * pairs
            or attribution["source_sha256"]["registration"] != decision["registration_sha256"]
            or attribution["source_sha256"]["report"] != decision["report_sha256"]
            or attribution["source_sha256"]["journal"] != decision["audio_log_sha256"]
            or attribution["checkpoint_sha256"]["adapted"] != decision["adapter_sha256"]
            or any(sum(task["attempts"] for task in counts[arm].values()) != pairs for arm in ARMS)):
        raise ValueError("The text attribution and native qualification must bind the same paired checkpoint and attempts")

    metrics = []

    def row(group, name, detail, source, path, *, denominator_source=None, gate=None):
        result = {"group": group, "name": name, "detail": detail,
                  **{label: measure(source, *path(arm), denominator_source)
                     for label, arm in zip(("baseline", "candidate"), ARMS, strict=True)}}
        if gate:
            result["gate"] = gate
        metrics.append(result)

    for name, key, detail in (
        ("Contiguous system copy", "original_contiguous_instruction_copy", "The unchanged registered instruction-copy audit."),
        ("Fragmented system spans", "fragmented_instruction_attempts", "Additional disjoint instruction spans totaling at least the original copy length."),
        ("Caller-only wording spans", "caller_only_span_attempts", "Exact wording present in the request after excluding the intended reply and system instructions."),
        ("Empty replies", "empty_attempts", "Retained in the full conversational denominator."),
        ("Unrequested tool attempts", "unrequested_tool_attempts", "Conversational replies that attempted at least one unrequested tool."),
    ):
        row("Conversational replies", name, detail, "attribution", lambda arm: (
            f"/counts_by_task/{arm}/conversational_reply/{key}", f"/counts_by_task/{arm}/conversational_reply/attempts",
        ))
    row("Original qualification", "Verbatim quotations", "Verbatim output with valid cues on performance requests.",
        "decision", lambda arm: (f"/acoustic/{arm}/verbatim_performances", f"/acoustic/{arm}/perform_cases"),
        gate={"operator": "=", "target": 1, "display": "All registered quotations"})
    fixed_parent = decision["acoustic"]["frozen"]["fixed_exact_words_and_cue_positions"] / counts["frozen"]["fixed_reading"]["attempts"]
    row("Original qualification", "Exact words and cue positions", "Preserved words and registered cue placement on fixed readings.",
        "decision", lambda arm: (f"/acoustic/{arm}/fixed_exact_words_and_cue_positions", f"/counts_by_task/{arm}/fixed_reading/attempts"),
        denominator_source="attribution", gate={"operator": ">=", "target": fixed_parent, "display": "At least the parent rate"})
    row("Original qualification", "Typed tools passed", "The unchanged paired typed tool cases.", "decision",
        lambda arm: (f"/typed_passed/{arm}", "/typed_cases"),
        gate={"operator": ">=", "target": decision["typed_passed"]["frozen"] / decision["typed_cases"],
              "display": "At least the parent rate"})

    baseline, candidate = (counts[arm]["conversational_reply"] for arm in ARMS)
    outcome = "missed its gates" if decision["screen"] == "miss" else "advanced to gateway replay"
    return {
        "schema": 1, "title": args.title, "date": args.date,
        "scope": "Native acoustic inputs and generated reply text from the registered Phosphor Prism comparison.",
        "summary": (f"System instruction copying occurred in {baseline['original_contiguous_instruction_copy']} of "
                    f"{baseline['attempts']} parent replies and {candidate['original_contiguous_instruction_copy']} of "
                    f"{candidate['attempts']} adapted replies. The original native screen {outcome}."),
        "arms": {"baseline": "Parent checkpoint", "candidate": "Adapted checkpoint"},
        "setup": [{"label": "Acoustic attempts", "value": f"{pairs} matched caller cases in each arm"},
                  {"label": "Typed attempts", "value": f"{decision['typed_cases']} registered cases in each arm"},
                  {"label": "Selected update", "value": str(decision["selected_update"])}],
        "sources": {
            "attribution": {"label": "Sealed native reply attribution", "path": str(args.attribution.resolve()), "sha256": args.attribution_sha256},
            "decision": {"label": "Original qualification decision", "path": str(args.decision.resolve()), "sha256": args.decision_sha256},
        },
        "metrics": metrics,
        "audio": {"selection": "This evaluation scores the decoder's reply text before Talker synthesis. Audio examples are unavailable for this comparison.",
                  "examples": []},
        "method": ["Use the same registered acoustic requests, tool schemas and release checks for both checkpoints.",
                   "Match exact source spans of at least eight words. Exclude wording licensed by the registered caller request or expected reply when attributing system instructions.",
                   "Keep fragmented-copy and caller-span results diagnostic. The original native decision and its denominators remain authoritative."],
        "qualifications": [{"name": "Audible reply and live conversation", "detail": "Original Talker playback, independent listening and the physical interruption path require separate receipts."}],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("attribution", "decision", "manifest", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("attribution-sha256", "decision-sha256", "title", "date"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    spec = manifest(args)
    with args.manifest.open("x") as stream:
        json.dump(spec, stream, indent=2)
        stream.write("\n")
    build(args.manifest, args.out, args.manifest.parent)
