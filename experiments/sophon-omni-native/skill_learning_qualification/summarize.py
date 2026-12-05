"""Summarize qualified effects, model use, reporting, and known unmatched cases."""
from collections import Counter
from pathlib import Path
from statistics import median
import json
import sys

root=Path(sys.argv[1])

def rows(name):
    path=root/name
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []

def voice(items):
    actual=[row for row in items if "id" in row]
    browser=[row for row in actual if row["type"]!="missing"]
    latencies=[event["after_turn_commit_s"] for case in actual for event in case["timing"][:1]]
    terminal_times=[event["after_turn_commit_s"] for case in actual if case["passed"]
                    for event in case.get("reply_ready_timing", ())[:1]
                    if event.get("after_turn_commit_s") is not None]
    return {
        "cases":len(actual),
        "passed":sum(row["passed"] for row in actual),
        "verified_browser_effects":sum(row["effect_pass"] for row in actual),
        "correct_spoken_replies":sum(row["spoken_pass"] for row in actual),
        "settled":sum(row["settled"] for row in actual),
        "browser_positive_cases":len(browser),
        "model_runs_with_verified_learned_call":sum(row["verified_skill_calls"]>0 for row in browser),
        "one_call_per_hop":sum(row["one_call_per_hop"] for row in browser),
        "successful_one_call_per_hop":sum(row["one_call_per_hop"] and row["passed"] for row in browser),
        "median_first_speaker_pcm_s":median(latencies) if latencies else None,
        "median_completed_reply_ready_s":median(terminal_times) if terminal_times else None,
        "verified_model_selected_final_actions":sum(
            any(item.get("final_action") for item in row["effect_receipts"]) for row in browser),
        "failures":[{"id": row["id"], "effect": row["effect_pass"], "reply": row["spoken_pass"],
                     "settled": row["settled"], "learned_tool_verified": row["verified_skill_calls"],
                     "clock":row["clock_pass"], "hops":row["journey"], "native_tools":row["tool_calls"]}
                    for row in actual if not row["passed"]],
    }

def executor(items):
    return {kind:{
        "cases": len(section:=list(row for row in items if row["kind"]==kind)),
        "passed": sum(row["passed"] for row in section),
        "failures":[row for row in section if not row["passed"]],
        "details":dict(Counter(row["expected"] for row in section)),
    } for kind in ("executor","lifecycle")}

baseline_voice, candidate_voice = rows("baseline-voice.jsonl"), rows("candidate-voice.jsonl")
baseline_map={row["id"]:row for row in baseline_voice if "id" in row}
paired=[row for row in candidate_voice if row.get("id") in baseline_map]
summary={
    "baseline": {
        "voice":voice(baseline_voice), "browser":executor(rows("baseline-executor.jsonl")),
    },
    "candidate": {
        "voice":voice(candidate_voice),
        "fresh_voice":voice(row for row in candidate_voice if row.get("id") not in baseline_map),
        "browser":executor(rows("candidate-executor.jsonl")),
    },
    "comparison": {
        "paired_utterances":len(paired),
        "matching_pcm_hashes":sum(row["input_sha256"]==baseline_map[row["id"]]["input_sha256"] for row in paired),
        "baseline_passed":sum(baseline_map[row["id"]]["passed"] for row in paired),
        "candidate_passed":sum(row["passed"] for row in paired),
    },
}
recovery=rows("recovery-voice.jsonl")
candidate_map={row["id"]:row for row in candidate_voice if "id" in row}
repeated=[row for row in recovery if row.get("id") in candidate_map]
summary["recovery"]={
    "voice":voice(recovery),
    "clarification_controls":voice(row for row in recovery if row.get("id") not in candidate_map),
    "browser":executor(rows("recovery-executor.jsonl")),
    "http_status_cases":rows("recovery-http.jsonl"),
    "comparison_to_first_candidate":{
        "paired_utterances":len(repeated),
        "matching_pcm_hashes":sum(row["input_sha256"]==candidate_map[row["id"]]["input_sha256"] for row in repeated),
        "old_passed":sum(candidate_map[row["id"]]["passed"] for row in repeated),
        "new_passed":sum(row["passed"] for row in repeated),
        "recovered":[row["id"] for row in repeated if row["passed"] and not candidate_map[row["id"]]["passed"]],
        "regressed":[row["id"] for row in repeated if not row["passed"] and candidate_map[row["id"]]["passed"]],
    },
}
chain=rows("chain-voice.jsonl")
previous={row["id"]:row for row in recovery if "id" in row}
chain_pairs=[row for row in chain if row.get("id") in previous]
summary["ordered_recovery"]={
    "voice":voice(chain),
    "browser_controls":rows("chain-executor.jsonl"),
    "comparison":{
        "paired_utterances":len(chain_pairs),
        "matching_pcm_hashes":sum(row["input_sha256"]==previous[row["id"]]["input_sha256"] for row in chain_pairs),
        "prior_passed":sum(previous[row["id"]]["passed"] for row in chain_pairs),
        "new_passed":sum(row["passed"] for row in chain_pairs),
        "recovered":[row["id"] for row in chain_pairs if row["passed"] and not previous[row["id"]]["passed"]],
        "regressed":[row["id"] for row in chain_pairs if not row["passed"] and previous[row["id"]]["passed"]],
        "successful_ordered_tasks":sum(row["passed"] and row.get("verified_link_hops",0)>1 for row in chain_pairs),
        "rejected_ungrounded_navigations":sum(
            item.get("error_code")=="browser_navigation_ungrounded"
            for row in chain_pairs for item in row["effect_receipts"]),
    },
}
print(json.dumps(summary,indent=2,ensure_ascii=False))
