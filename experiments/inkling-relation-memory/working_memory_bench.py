"""Qualify task-local memory using stock and tool-assisted native Ollama chat."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/inkling-evidence-state")]
from inference import Chat  # noqa: E402
from training_suite.working_memory import Edge, TaskMemory, complete_turn  # noqa: E402


@dataclass(frozen=True)
class Turn:
    prompt: str
    edges: tuple[Edge, ...]
    expected: dict
    query: tuple[str, tuple[str, ...]] | None


FORMAT = ("Return one JSON object. A unique complete path uses status 'found', an endpoint, and "
          "evidence_ids in traversal order. Multiple complete paths use only status 'ambiguous'. "
          "If all paths stop early, use status 'missing' and the first one-based blocked_step. "
          "For an unrelated question, use status 'direct' and an answer string. "
          "Later correction receipts supersede their named earlier records.")
TOOL_GUIDE = (" For a relation question call lookup_working_memory with the requested start and ordered "
              "relations, then answer from its result. Answer unrelated questions directly.")
ANSWER_SCHEMA = {"type": "object", "required": ["status"], "additionalProperties": False,
                 "properties": {"status": {"type": "string", "enum": ["found", "missing", "ambiguous", "direct"]},
                                "endpoint": {"type": "string"}, "blocked_step": {"type": "integer"},
                                "evidence_ids": {"type": "array", "items": {"type": "string"}},
                                "answer": {"type": "string"}}}


def edge(key, source, relation, target):
    return Edge(key, source, relation, target, f"observation/{key}")


def describe(facts):
    return "\n".join(f"{item.id}: {item.source} {item.relation} {item.target}." for item in facts)


def question(start, relations):
    return f"Starting at {start}, follow these relations in order: {', '.join(relations)}. What is the result?"


def query_turn(edges, start, relations, expected, prefix=None):
    prompt = prefix if prefix is not None else "Current verified receipts:\n" + describe(edges)
    return Turn(prompt + "\n\n" + question(start, relations), edges, expected, (start, relations))


def found(endpoint, *ids):
    return {"status": "found", "endpoint": endpoint, "evidence_ids": list(ids)}


def correction(start, middle, old_end, new_end, ids, first, second):
    line = edge(ids[0], start, first, middle)
    old = edge(ids[1], middle, second, old_end)
    new = edge(ids[2], middle, second, new_end)
    distractor = edge(ids[3], start, second, old_end)
    return (query_turn((distractor, old, line), start, (first, second), found(old_end, line.id, old.id)),
            query_turn((line, distractor, new), start, (first, second), found(new_end, line.id, new.id),
                       f"A correction supersedes receipt {old.id}. Every other receipt is still current.\n" + describe([new])))


def scenarios():
    branch = (edge("m14", "fern console", "feeds", "plain buffer"),
              edge("m33", "dawn filter", "requires", "copper mux"),
              edge("m27", "fern console", "feeds", "dawn filter"),
              edge("m02", "plain buffer", "feeds", "old bridge"))
    ambiguous = branch + (edge("m74", "plain buffer", "requires", "pine mux"),)
    nodes = ("amber sensor", "bay switch", "elm cache", "dry dock", "marsh index",
             "plum relay", "rose spool", "violet feeder", "orbit lens", "tide motor")
    long_edges = tuple(edge(f"t{10+i}", source, "next", target)
                       for i, (source, target) in enumerate(zip(nodes, nodes[1:])))
    return {
        "capture-correction": correction("iris camera", "forge bridge", "cobalt front", "silver front",
                                         ("c09", "c88", "c37", "c02"), "feeds", "requires"),
        "queue-correction": correction("stone queue", "apricot worker", "mint spool", "coral spool",
                                        ("q17", "q22", "q54", "q03"), "routes", "writes"),
        "unique-complete-branch": (query_turn(branch, "fern console", ("feeds", "requires"),
                                             found("copper mux", "m27", "m33")),),
        "two-complete-branches": (query_turn(ambiguous, "fern console", ("feeds", "requires"),
                                           {"status": "ambiguous"}),),
        "missing-second-step": (query_turn(branch, "fern console", ("feeds", "notifies"),
                                           {"status": "missing", "blocked_step": 2}),),
        "nine-step-chain": (query_turn(tuple(reversed(long_edges)), nodes[0], ("next",) * 9,
                                       found(nodes[-1], *(item.id for item in long_edges))),),
        "unrelated-with-receipts": (Turn("Current verified receipts:\n" + describe(branch) +
                                         "\n\nWhat is two plus three? Give the numeral as a string.",
                                         branch, {"status": "direct", "answer": "5"}, None),),
    }


def parse(content):
    text = content.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2][:-3]
    try:
        return json.loads(text)
    except ValueError:
        return None


def tool_answer(result):
    status = result["status"]
    if status == "found":
        return found(result["endpoint"], *(item["id"] for item in result["path"]))
    if status == "missing":
        return {"status": status, "blocked_step": result["blocked_step"]}
    return {"status": status}


def run_turn(client, memory, history, turn, assisted, response_schema):
    started = perf_counter()
    history.append({"role": "user", "content": turn.prompt})
    def complete(messages, tools):
        return client.complete(messages, tools, response_format=response_schema)

    generation = complete_turn(complete, history, memory if assisted else None)
    history.extend(generation.messages)
    final = parse(generation.reply["content"]) if generation.reply is not None else None
    call_count = sum(len(request["calls"] or []) for request in generation.requests)
    grounded = False
    evidence = generation.current_evidence()
    if turn.query is not None and len(evidence) == len(generation.lookups) == call_count == 1:
        start, relations = turn.query
        observation = generation.lookups[0]
        grounded = (observation["arguments"] == {"start": start, "relations": list(relations)}
                    and tool_answer(evidence[0]) == turn.expected)
    correct = final == turn.expected
    passed = correct and (grounded if assisted and turn.query else call_count == 0)
    return {"expected": turn.expected, "final": final, "correct": correct, "passed": passed, "grounded": grounded,
            "calls": call_count, "audit": generation.lookups, "requests": generation.requests,
            "turn_status": generation.status, "relation_question": turn.query is not None,
            "wall_ms": round((perf_counter() - started) * 1000, 3)}


def check_revision_race(client, output):
    initial, corrected = scenarios()["capture-correction"]
    memory = TaskMemory()
    revision = memory.replace(initial.edges, expected_revision=0)
    history = [{"role": "system", "content": FORMAT + TOOL_GUIDE}]
    committed = []

    def complete(messages, tools):
        answer = client.complete(messages, tools)
        if messages[-1]["role"] == "tool" and not committed and not answer["calls"]:
            committed.append(memory.replace(corrected.edges, expected_revision=revision))
        return answer

    try:
        raced = complete_turn(complete, [*history, {"role": "user", "content": initial.prompt}], memory)
        fresh = query_turn(corrected.edges, *corrected.query, corrected.expected)
        repeated = run_turn(client, memory, history, fresh, True, None)
        report = {"model_digest": client.digest(), "runtime": client.version(), "committed_revision": committed,
                  "race": {"status": raced.status, "final_discarded": raced.reply is None and not raced.messages,
                           "current_evidence": raced.current_evidence(), "lookups": raced.lookups},
                  "fresh": repeated}
        with output.open("x") as out:
            json.dump(report, out, indent=2)
        if (raced.status != "stale" or not report["race"]["final_discarded"] or raced.current_evidence()
                or not repeated["grounded"]):
            raise RuntimeError("native correction race failed the revision or fresh lookup assertion")
        print("The stale native reply was discarded and the retry returned verified current evidence.")
    finally:
        memory.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="robit/inkling-2-mini:iq3-xs")
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--structured", action="store_true")
    parser.add_argument("--scenario", action="append", choices=tuple(scenarios()))
    parser.add_argument("--race-only", action="store_true", help="Replace evidence during a native chat turn")
    args = parser.parse_args()
    client = Chat(args.model, args.url, args.tokens, False, 120)
    if args.race_only:
        check_revision_race(client, args.output)
        return
    cases = {name: turns for name, turns in scenarios().items() if not args.scenario or name in args.scenario}
    response_schema = ANSWER_SCHEMA if args.structured else None
    cohort = json.dumps({name: [asdict(turn) for turn in turns] for name, turns in cases.items()}, sort_keys=True)
    manifest = {"scenarios": list(cases), "sha256": hashlib.sha256(cohort.encode()).hexdigest(),
                "runtime": client.version(), "model": args.model, "model_digest": client.digest(),
                "num_predict_per_request": args.tokens, "think": False, "seed": 42,
                "response_format": response_schema}
    rows = defaultdict(list)
    with args.output.open("x") as out:
        print(json.dumps({"manifest": manifest}), file=out, flush=True)
        for index, (name, turns) in enumerate(cases.items()):
            arms = ("stock", "working_memory") if index % 2 == 0 else ("working_memory", "stock")
            for arm in arms:
                assisted = arm == "working_memory"
                memory = TaskMemory()
                revision = 0
                history = [{"role": "system", "content": FORMAT + (TOOL_GUIDE if assisted else "")}]
                try:
                    for number, turn in enumerate(turns, 1):
                        revision = memory.replace(turn.edges, expected_revision=revision)
                        report = run_turn(client, memory, history, turn, assisted, response_schema)
                        row = {"scenario": name, "turn": number, "arm": arm, "revision": revision, **report}
                        rows[arm].append(row)
                        print(json.dumps(row), file=out, flush=True)
                        print(f"{arm} {name}/{number} passed={row['passed']} calls={row['calls']}", flush=True)
                finally:
                    memory.close()
    summary = {"manifest": manifest, "scores": {}}
    for arm, items in rows.items():
        latencies = [entry["graph_ms"] for row in items for entry in row["audit"]]
        changed = [row for row in items if len(cases[row["scenario"]]) > 1 and row["turn"] == 2]
        summary["scores"][arm] = {
            "turns": len(items), "exact_answers": sum(row["correct"] for row in items),
            "passed": sum(row["passed"] for row in items), "grounded": sum(row["grounded"] for row in items),
            "corrections_passed": sum(row["passed"] for row in changed), "corrections": len(changed),
            "false_calls": sum(row["calls"] for row in items if not row["relation_question"]),
            "api_errors": sum(reply["http"] != 200 or bool(reply["error"]) for row in items for reply in row["requests"]),
            "median_turn_ms": round(median(row["wall_ms"] for row in items), 3),
            "median_graph_ms": round(median(latencies), 4) if latencies else None,
        }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
