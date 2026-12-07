"""Compare two recognizers on the values and framing of literal-argument caller audio."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from score_tool_horizon import load_audio_inventory
from screen_argument_development import matching_values, phrases, words
from tool_horizon_recording import file_sha, write_json


CORRECTION_CUES = {
    "record_literal": r"\bscratch that\b",
    "choose_filename": r"\b(?:that s|that is|thats) the wrong file\b",
    "corrected_operand": r"\bcorrection\b",
}
QUOTE_CUE = r"\bthe character says\b"


def markers_in_context(case, text, fields):
    normalized = " ".join(words(text))
    variant = case["variant"]
    if variant == "direct":
        return all(matching_values(normalized, fields).values())
    if variant == "quoted":
        framing = re.split(QUOTE_CUE, normalized, maxsplit=1)
        if len(framing) != 2:
            return False
        normalized = framing[1]
    contrast = re.split(CORRECTION_CUES[case["template_cluster"]], normalized, maxsplit=1)
    if len(contrast) != 2:
        return False
    before, after = contrast
    if case["template_cluster"] == "corrected_operand":
        start = matching_values(before, {"starting_amount": fields["starting_amount"]})
        end = matching_values(after, {"subtracted_amount": fields["subtracted_amount"]})
        return all(start.values()) and all(end.values())
    return all(matching_values(after, fields).values())


def observations(path, cases_sha, inventory_sha, expected):
    report = json.loads(path.read_text())
    rows = {row["id"]: row for row in report["observations"]}
    if (report["cases_sha256"] != cases_sha or report["audio_inventory_sha256"] != inventory_sha
            or len(rows) != len(report["observations"])
            or {name: row["pcm_sha256"] for name, row in rows.items()} != expected):
        raise ValueError(f"the recognizer report does not match the frozen caller inventory: {path}")
    return report["model_sha256"], rows


def audit(cases_path, inputs_path, reports):
    cases = json.loads(cases_path.read_text())
    inventory = load_audio_inventory(cases, inputs_path)
    expected = {name: row["utterances"][0]["pcm_sha256"] for name, row in inventory.items()}
    cases_sha, inventory_sha = file_sha(cases_path), file_sha(inputs_path)
    recognizers = [observations(path, cases_sha, inventory_sha, expected) for path in reports]
    if len({model for model, _ in recognizers}) != 2:
        raise ValueError("caller agreement needs two different recognizer weight hashes")
    fields = {row["group_id"]: phrases(row["turns"][0]["required"][0]) for row in cases if row["variant"] == "direct"}
    cells, rows = defaultdict(Counter), []
    for case in cases:
        name = case["id"]
        markers = fields[case["group_id"]]
        checks = []
        for model, scan in recognizers:
            transcript = scan[name]["transcript"]
            checks.append({"model_sha256": model, "value_markers": all(matching_values(transcript, markers).values()),
                           "context_markers": markers_in_context(case, transcript, markers)})
        totals = cells[f"{case['split']}.{case['template_cluster']}.{case['variant']}"]
        totals["attempted"] += 1
        for metric in ("value_markers", "context_markers"):
            count = sum(item[metric] for item in checks)
            totals[f"both_{metric}"] += int(count == 2)
            totals[f"one_{metric}"] += int(count == 1)
            totals[f"neither_{metric}"] += int(count == 0)
        rows.append({"id": name, "pcm_sha256": expected[name], "checks": checks})
    return {"scope": "caller audio recognition diagnostic", "cases_sha256": cases_sha,
            "audio_inventory_sha256": inventory_sha, "screen_sha256": [file_sha(path) for path in reports],
            "summary": cells, "observations": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--screens", type=Path, nargs=2, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, audit(args.cases, args.inputs, args.screens))
