"""Link native decoder stage timings to sealed Prism acoustic turns."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from audit_prism_horizon_timing import audit, elapsed_ms


def interval(start, end, cut):
    if start is None or start > cut:
        return {"observed_ms": None, "boundary_observed": False}
    return {
        "observed_ms": elapsed_ms(start, min(end, cut) if end is not None else cut),
        "boundary_observed": end is not None and end <= cut,
    }


def round_stages(event, cut):
    pack = event["pack_started_ns"]
    prefill = event["prefill_started_ns"]
    first = event["first_token_ns"]
    closed = event["reasoning_closed_ns"]
    finished = event["decode_finished_ns"]
    boundaries = [stamp for stamp in (pack, prefill, first, closed, finished) if stamp is not None]
    if boundaries != sorted(boundaries) or (first is None and closed is not None):
        raise ValueError(f"unordered native decode boundaries: {event}")

    # A cancelled round can stop before emitting a token or closing its native block.
    # Measure until cancellation or the client cutoff and preserve the missing boundary.
    stage_cut = min(cut, finished)
    thinking = event["reasoning_tokens"] is not None
    return {
        "round": event["round"],
        "pack_started_ns": pack,
        "decode_finished_ns": finished,
        "finished_after_capture": finished > cut,
        "prompt_tokens": event["prompt_tokens"],
        "generated_tokens_at_finish": event["generated_tokens"],
        "reasoning_tokens_at_finish": event["reasoning_tokens"],
        "stop_reason": event["stop_reason"],
        "pack": interval(pack, prefill, cut),
        "prefill_to_first_token": interval(prefill, first, stage_cut),
        "native_thinking_after_first_token": interval(first, closed, stage_cut) if thinking else None,
        "decode_after_reasoning": interval(closed if thinking else first, finished, cut),
    }


def link_rounds(turns, lines):
    by_generation = defaultdict(dict)
    for line in lines:
        if not line.startswith(b'{"type": "trace.turn.decode"'):
            continue
        event = json.loads(line)
        key = event["session"], event["generation"]
        if event["round"] in by_generation[key]:
            raise ValueError(f"duplicate native round: {key}, {event['round']}")
        by_generation[key][event["round"]] = event

    linked_count, emitted_after_cut, unmatched = 0, 0, dict(by_generation)
    output = []
    for turn in turns:
        key = turn["session"], turn["generation"]
        events = unmatched.pop(key, {})
        cut = turn["observation_end_ns"]
        stages = []
        for _, event in sorted(events.items()):
            if event["pack_started_ns"] >= cut:
                emitted_after_cut += 1
                continue
            stages.append(round_stages(event, cut))
        linked_count += len(stages)
        output.append({
            **turn,
            "first_round_started_before_commit": (
                stages[0]["pack_started_ns"] < turn["commit_ns"] if stages else None
            ),
            "native_rounds": stages,
        })
    return {
        "linked_rounds": linked_count,
        "turns_with_rounds": sum(bool(row["native_rounds"]) for row in output),
        "rounds_started_after_observation": emitted_after_cut,
        "rounds_without_committed_turn": sum(len(rounds) for rounds in unmatched.values()),
        "turns": output,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--server-log", type=Path, required=True, help="Frozen server log")
    args = parser.parse_args()
    report = audit(args.capture.resolve(), args.server_log.resolve())
    with args.server_log.open("rb") as log:
        rounds = link_rounds(report.pop("turns"), log)
    print(json.dumps({**report, **rounds}, indent=2))


if __name__ == "__main__":
    main()
