"""Link Ornith prepared expression and playback phases to sealed gate cases."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from score_tool_horizon import verify_artifacts
from tool_horizon_recording import file_sha, write_json
from training_suite.sophon_speech import MARKUP, POINT_TAGS, SPAN_TAGS, validate_speech_text


def prepared_text(text):
    tags = [match.group() for match in MARKUP.finditer(text)]
    opens = {f"<{tag}>" for tag in SPAN_TAGS}
    try:
        validate_speech_text(text)
        accepted = True
    except ValueError:
        accepted = False
    return {"text_sha256": sha256(text.encode()).hexdigest(),
            "words_without_markup": len(MARKUP.sub(" ", text).split()), "markup_valid": accepted,
            "native_cue_tags": [tag for tag in tags if tag in POINT_TAGS or tag in opens]}


def phases(turn, events):
    first = turn["injection_ns"]
    end = turn.get("end_ns") or turn.get("observation_end_ns")
    in_window = [event for event in events if first <= event["monotonic_us"] * 1000 <= end]
    commits = [row for row in in_window if row["event"] == "turn_committed"]
    generations = {row["generation"] for row in commits}
    if len(commits) != turn["commit_count"] or len(generations) != len(commits):
        raise ValueError("the expression receipt does not match the committed event stream")
    target = turn.get("generation")
    if target not in generations and generations:
        raise ValueError("the recorded target expression generation was not committed")
    committed_ns = next((row["monotonic_us"] for row in commits if row["generation"] == target), None)
    related = [row for row in in_window if row.get("generation") == target and committed_ns is not None
               and row["monotonic_us"] >= committed_ns]
    texts = [prepared_text(row["text"]) for row in related if row["event"] == "voice_reply_prepared"]
    pcm = any(row["event"] == "first_non_silent_pcm" for row in related)
    failures = [{key: row[key] for key in ("event", "error_type", "failure_stage", "speaker_exit_code") if key in row}
                for row in related if row["event"] in {"speech_failed", "turn_failed"}]
    if not commits:
        state = "no_commit"
    elif len(commits) > 1:
        state = "multiple_commits"
    elif turn.get("completed_playback"):
        state = "completed_playback"
    elif pcm:
        state = "pcm_without_completed_playback"
    elif texts:
        state = "prepared_without_pcm"
    else:
        state = "commit_without_prepared_text"
    return {"phase": state, "committed_generation": target, "commits": len(commits), "prepared": texts,
            "detected_nonzero_pcm": pcm, "failure_events": failures,
            "route_restores": sum(row["event"] == "microphone_route_restored" for row in in_window)}


def analyze(score, capture):
    model, = score["models"]
    identity = json.loads((capture / "capture-identity.json").read_text())
    if (identity != model["capture_identity"] or score["panel_sha256"] != identity["panel_sha256"]
            or score["inputs_sha256"] != identity["inputs_sha256"]):
        raise ValueError("the Ornith expression score differs from its sealed capture")
    rows, groups = [], defaultdict(list)
    for scored in model["rows"]:
        if not scored["recorded"]:
            continue
        root = capture / scored["case"]
        path = root / "receipt.json"
        receipt = json.loads(path.read_text())
        if file_sha(path) != scored["receipt_sha256"] or not verify_artifacts(root, receipt):
            raise ValueError(f"changed expression trace evidence: {path}")
        turn, = receipt["turns"]
        if turn.get("not_attempted") or not turn.get("client_session"):
            trace = {"phase": "no_client_session", "prepared": [], "failure_events": []}
        else:
            trace = phases(turn, json.loads((root / turn["events_artifact"]).read_text()))
        if (trace["phase"] == "completed_playback") != scored["playback_complete"]:
            raise ValueError(f"the generation trace does not reproduce the playback score: {path}")
        rows.append({"case": scored["case"], "affect": scored["affect"], "receipt_sha256": scored["receipt_sha256"],
                     "unrequested_actions": scored["unrequested_actions"], **trace})
        groups[scored["affect"]].append(rows[-1])
    groups["overall"] = rows
    summaries = {}
    for affect, cohort in groups.items():
        prepared = [row for row in cohort if row["prepared"]]
        phase_lengths = defaultdict(list)
        for row in prepared:
            phase_lengths[row["phase"]].append(row["prepared"][-1]["words_without_markup"])
        summaries[affect] = {"recorded": len(cohort), "phase_counts": dict(Counter(row["phase"] for row in cohort)),
                             "prepared_cases": len(prepared),
                             "prepared_word_median_by_phase": {phase: median(lengths) for phase, lengths in phase_lengths.items()},
                             "cases_with_explicit_cues": sum(any(text["native_cue_tags"] for text in row["prepared"])
                                                             for row in prepared),
                             "cases_with_invalid_markup": sum(any(not text["markup_valid"] for text in row["prepared"])
                                                               for row in prepared),
                             "explicit_cues": dict(Counter(tag for row in prepared for text in row["prepared"]
                                                          for tag in text["native_cue_tags"])),
                             "unrequested_actions": sum(row["unrequested_actions"] for row in cohort)}
    return {"scope": "Native prepared markup and playback phases on sealed Ornith expression captures",
            "registered": model["registered"], "recorded": len(rows), "summaries": summaries, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "score", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(json.loads(args.score.read_text()), args.capture)
    write_json(args.out, {**report, "score_sha256": file_sha(args.score)})


if __name__ == "__main__":
    main()
