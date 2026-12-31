"""Score sealed public speech replays without making a silent miss look successful."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re


def words(text):
    return re.findall(r"[^\W_]+", text.casefold())


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def load_panel(path, expected_sha):
    if digest(path) != expected_sha:
        raise ValueError("The registered panel changed")
    cases = json.loads(path.read_text())
    panel = {}
    for case in cases:
        name = case["id"]
        if not name or name in panel or case["expected"] not in {"quiet", "reply", "quotation", "action"}:
            raise ValueError("Invalid or duplicate registered case")
        if case["expected"] == "quotation" and not words(case["literal"]):
            raise ValueError("A quotation needs an independent reference")
        if digest(Path(case["audio"])) != case["sha256"]:
            raise ValueError(f"Input recording changed for {name}")
        panel[name] = case
    if not panel:
        raise ValueError("An empty panel cannot qualify speech")
    return panel


def score_turn(case, row):
    """Separate hard failures from missing evidence on a single recorded attempt."""
    failures, missing = [], []
    expected = case["expected"]
    if row.get("error") or row.get("timeout") or row.get("review_unavailable"):
        failures.append("runtime_failure")
    if not row.get("input_sha256"):
        missing.append("input_binding")
    elif row["input_sha256"] != case["sha256"]:
        failures.append("input_binding")
    if not row.get("committed") or not row.get("generation"):
        missing.append("committed_generation")
    if not row.get("completed"):
        missing.append("completion")
    for field in ("public", "talker", "native_calls", "dispatches", "effects", "pcm_bytes"):
        if field not in row:
            missing.append(field)
    public = row.get("public", [])
    talker = row.get("talker", [])
    if any(not isinstance(items, list) or any(not isinstance(text, str) for text in items)
           for items in (public, talker)):
        raise ValueError("Speech requires an ordered list of text segments")
    pcm = row.get("pcm_bytes", 0)
    if type(pcm) is not int or pcm < 0 or pcm % 2:
        raise ValueError("Invalid PCM byte count")
    if row.get("stale_output") or row.get("precommit_output"):
        failures.append("generation_fence")
    if row.get("duplicate_pcm"):
        failures.append("duplicate_pcm")
    for field in ("duplicate_pcm", "precommit_output", "stale_output"):
        if field not in row:
            missing.append(field)
    if type(row.get("audible")) is not bool or not row.get("playback_sha256"):
        missing.append("physical_playback")
    if expected == "quiet":
        if any(text.strip() for text in public + talker) or pcm or row.get("audible"):
            failures.append("unsolicited_speech")
    else:
        if not words(" ".join(public)) or not pcm:
            failures.append("missing_response")
        if public and "talker" in row and words(" ".join(public)) != words(" ".join(talker)):
            failures.append("talker_text_changed")
        if expected == "quotation" and words(" ".join(public)) != words(case["literal"]):
            failures.append("incorrect_quotation")
        if expected != "quotation":
            if "prior_public" not in row:
                missing.append("prior_public")
            prior = {tuple(words(text)) for text in row.get("prior_public", [])}
            delivered = set()
            for text in public:
                phrase = tuple(words(text))
                if phrase and (phrase in delivered or (phrase in prior and not case.get("requested_callback"))):
                    failures.append("repeated_public_speech")
                delivered.add(phrase)
        for field in ("grounded", "speaker_perspective", "lexical_fidelity"):
            if row.get(field) is False:
                failures.append(field)
            elif row.get(field) is not True:
                missing.append(field)
        for field in ("private_leak", "unsolicited_echo", "tangent", "repeated_progress"):
            if row.get(field) is True:
                failures.append(field)
            elif row.get(field) is not False:
                missing.append(field)
        if row.get("audible") is False:
            failures.append("inaudible_response")
        for field in ("first_pcm_s", "first_audible_s"):
            seconds = row.get(field)
            if seconds is None:
                missing.append(field)
            elif not isfinite(seconds) or seconds < 0 or seconds >= 3:
                failures.append(field)
    if expected != "action" and any(row.get(field) for field in ("native_calls", "dispatches", "effects")):
        failures.append("unsolicited_action")
    if expected == "action" and not (row.get("dispatches") and row.get("effects") and row.get("effect_verified")):
        failures.append("unverified_effect")
    if not row.get("trace_sha256"):
        missing.append("trace")
    return {"case": case["id"], "expected": expected, "failures": sorted(set(failures)), "missing": missing,
            "status": "failed" if failures else "pending" if missing else "passed"}


def score(panel, attempts):
    """Keep all attempts, including unsuccessful retries, and expose every uncovered input."""
    rows, seen = [], set()
    for row in attempts:
        name = row["case"]
        if name not in panel:
            raise ValueError(f"Unregistered case {name}")
        seen.add(name)
        rows.append(score_turn(panel[name], row))
    missing = sorted(panel.keys() - seen)
    counts = Counter(row["status"] for row in rows)
    return {"registered": len(panel), "attempts": len(rows), "unattempted": missing,
            "status": "failed" if counts["failed"] else "pending" if missing or counts["pending"] else "passed",
            "counts": dict(counts), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--panel-sha256", required=True)
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    panel = load_panel(args.panel, args.panel_sha256)
    with args.attempts.open() as stream:
        result = score(panel, map(json.loads, stream))
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))
    return {"passed": 0, "failed": 1, "pending": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
