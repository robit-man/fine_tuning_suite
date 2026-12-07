"""Build and score blinded, conversation-paired deployed-client listening."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from random import Random
from shutil import copyfile

from prepare_argument_listening import caller_clip
from prepare_naturalness_qualification import counts_for_gate
from prepare_tool_horizon_review import read_capture
from score_tool_horizon import load_audio_inventory
from score_workstation_duplex_gate import rate
from tool_horizon_recording import file_sha, write_json


ARMS = ("parent", "candidate")
SIDES = ("a", "b")
JUDGMENTS = ("grounds", "recalls", "echoes")
BINDINGS = ("item", "episode", "turn")
FIELDS = (*BINDINGS, "prefer", *(f"{metric}_{side}" for side in SIDES for metric in JUDGMENTS), "notes")


def read_json(path):
    return json.loads(path.read_text())


def panel_inputs(cases, registration, inputs, gates):
    panel = read_json(cases)
    limits = read_json(gates)["gates"]["conversational_naturalness"]
    registered = read_json(registration)
    if (registered["panel_sha256"] != file_sha(cases) or registered["gates_sha256"] != file_sha(gates)
            or registered["caller_prompts_sha256"] != read_json(inputs)["source_sha256"]
            or any(registered[key] != value for key, value in counts_for_gate(panel, limits).items())):
        raise ValueError("the naturalness inputs differ from the gate registration")
    return panel, limits, load_audio_inventory(panel, inputs)


def capture_identities(roots, cases, inputs):
    identities = {arm: read_json(root / "capture-identity.json") for arm, root in roots.items()}
    common = identities["parent"]
    expected = (file_sha(cases), file_sha(inputs))
    if (len({row["runtime_id"] for row in identities.values()}) != len(ARMS)
            or any((row["panel_sha256"], row["inputs_sha256"]) != expected for row in identities.values())
            or any(not common.get(key) or identities["candidate"].get(key) != common[key]
                   for key in ("catalog_sha256", "vad_sha256", "timeout"))):
        raise ValueError("parent and candidate must have distinct runtime IDs and the same replay inputs and settings")
    return identities


def packet_rows(panel, inventory, roots, identities, listening, inputs, seed):
    cases = list(panel)
    Random(seed).shuffle(cases)
    rows, key = [], {}
    for number, case in enumerate(cases, 1):
        case_id = case["id"]
        label = f"episode-{number:03d}"
        order = dict(zip(SIDES, ARMS[::1 if number % 2 else -1], strict=True))
        captures = {arm: read_capture(root, case, identities[arm]["runtime_id"], identities[arm]["panel_sha256"])
                    for arm, root in roots.items()}
        receipt_digests = {arm: file_sha(roots[arm] / case_id / "receipt.json") if captures[arm] else None for arm in ARMS}
        context = []
        for index, (step, caller) in enumerate(zip(case["turns"], inventory[case_id]["utterances"], strict=True), 1):
            item = f"{label}-{index:02d}"
            path = f"audio/{item}-caller.wav"
            if not caller["pcm_sha256"]:
                raise ValueError(f"missing frozen caller audio: {case_id}, turn {index}")
            caller_clip(inputs.parent / f"{caller['prompt_sha256']}.pcm", listening / path)
            clip_paths, available = {}, {}
            for side, arm in order.items():
                row = captures[arm]["turns"][index - 1] if captures[arm] else {}
                if row.get("pcm_sha256") not in (None, caller["pcm_sha256"]):
                    raise ValueError(f"wrong caller PCM on {arm}: {case_id}, turn {index}")
                if row.get("completed_playback") and row.get("commit_count") == 1:
                    if (row.get("pcm_sha256") != caller["pcm_sha256"]
                            or not row.get("speaker_sha256") or not row.get("speaker_artifact")):
                        raise ValueError(f"unbound completed playback on {arm}: {case_id}, turn {index}")
                    clip_paths[side] = f"audio/{item}-{side}.wav"
                    copyfile(roots[arm] / case_id / row["speaker_artifact"], listening / clip_paths[side])
                else:
                    clip_paths[side] = None
                available[arm] = bool(clip_paths[side]) if captures[arm] else None
            context.append({"turn": index, "caller_clip": path, "replies": clip_paths,
                            "continuity_check": step["continuity_check"]})
            rows.append((item, f"episodes/{label}.json", index))
            key[item] = {"group": case_id, "slice": case["slice"], "turn": index, "order": order,
                         "continuity_check": step["continuity_check"], "available": available, "receipts": receipt_digests}
        write_json(listening / "episodes" / f"{label}.json", context)
    return rows, key


def prepare(cases, registration, inputs, gates, parent, candidate, output, seed):
    panel, _, inventory = panel_inputs(cases, registration, inputs, gates)
    roots = {"parent": parent, "candidate": candidate}
    identities = capture_identities(roots, cases, inputs)
    listening = output / "listening"
    for subdir in ("audio", "episodes"):
        (listening / subdir).mkdir(parents=True, mode=0o700)
    rows, key = packet_rows(panel, inventory, roots, identities, listening, inputs, seed)
    with (listening / "ratings.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for row in rows:
            writer.writerow((*row, *("" for _ in FIELDS[len(BINDINGS):])))
    (listening / "instructions.txt").write_text(
        "Copy ratings.csv and listen in episode order. A and B stay the same within an episode. "
        "Use the caller audio and each side's own earlier replies as context.\n"
        "With both current replies audible, enter a, b, or tie for prefer. Compare how naturally each speaks "
        "and carries the conversation forward. Leave prefer blank if either clip is unavailable.\n"
        "For each available reply, mark yes or no for grounds (addresses what the caller just said) and "
        "echoes (unnecessarily repeats the caller's meaning as its own response). An appropriate brief confirmation "
        "or requested restatement is not an echo.\n"
        "Mark recalls for both available replies when the episode lists a continuity check on that turn. "
        "Use yes only when the reply handles the stated callback or correction. Leave other recalls fields blank.\n"
        "Leave unheard judgments blank and submit your own copy of the worksheet.\n",
        encoding="utf-8",
    )
    source = {str(path.resolve()): file_sha(path) for path in (cases, inputs, registration, gates)}
    artifacts = {str(path.relative_to(listening)): file_sha(path) for path in sorted(listening.rglob("*")) if path.is_file()}
    write_json(output / "private-key.json", {"gates_sha256": file_sha(gates), "seed": seed, "sources": source,
                                            "identity": identities, "items": key, "blinded_files": artifacts})


def import_ratings(path, items):
    ratings, seen = {}, set()
    with path.open(newline="") as stream:
        sheet = csv.DictReader(stream)
        if tuple(sheet.fieldnames or ()) != FIELDS:
            raise ValueError("use a copy of the registered naturalness listening worksheet")
        for row in sheet:
            name = row["item"]
            detail = items.get(name)
            if (name in seen or not detail or None in row or None in row.values()
                    or (row["episode"], row["turn"]) != (f"episodes/{name.rsplit('-', 1)[0]}.json", str(detail["turn"]))):
                raise ValueError(f"invalid listening row: {name}")
            seen.add(name)
            answers = {field: row[field].strip().lower() for field in FIELDS[len(BINDINGS):-1]}
            prefer = answers.pop("prefer")
            available = detail["available"]
            if prefer not in {"", "a", "b", "tie"} or (prefer and not all(available.values())):
                raise ValueError(f"invalid preference on {name}")
            for side, arm in detail["order"].items():
                for metric in JUDGMENTS:
                    reply = answers[f"{metric}_{side}"]
                    if reply not in {"", "yes", "no"} or (reply and (not available[arm]
                            or (metric == "recalls" and not detail["continuity_check"]))):
                        raise ValueError(f"invalid {metric} judgment on {name}")
            ratings[name] = (prefer, answers)
    return ratings


def preference_estimate(rows, gate):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(row["preference"])

    def bound(missing):
        totals = [(sum(missing if value is None else value for value in values), len(values))
                  for values in grouped.values()]
        rng = Random(3127)
        draws = []
        for _ in range(10_000):
            sample = rng.choices(totals, k=len(totals))
            draws.append(sum(value for value, _ in sample) / sum(size for _, size in sample))
        draws.sort()
        return sum(value for value, _ in totals) / len(rows), [draws[250], draws[9749]]

    lower, low_ci = bound(0.0)
    upper, high_ci = bound(1.0)
    reviewed = [row for row in rows if row["blind_pair_reviewed"]]
    possible = [row for row in rows if False not in row["available"].values()]
    groups = len({row["group"] for row in reviewed})
    possible_groups = len({row["group"] for row in possible})
    required_pairs = gate["min_blind_pairs_per_model"]
    required_groups = gate["min_independent_conversations_per_model"]
    complete = len(reviewed) >= required_pairs and groups >= required_groups
    threshold = gate["mean_preference_points_min"]
    ci_limit = gate["conversation_cluster_bootstrap_95_percent_lower_bound_exclusive"]
    if len(possible) < required_pairs or possible_groups < required_groups or upper < threshold or high_ci[0] <= ci_limit:
        result = "failed"
    elif complete and lower >= threshold and low_ci[0] > ci_limit:
        result = "passed"
    else:
        result = "pending"
    return {"registered_pairs": len(rows), "reviewed_pairs": len(reviewed), "reviewed_conversations": groups,
            "possible_reviewable_pairs": len(possible), "possible_reviewable_conversations": possible_groups,
            "possible_mean_preference_points": [lower, upper], "cluster_bootstrap_95_at_lower_bound": low_ci,
            "cluster_bootstrap_95_at_upper_bound": high_ci, "result": result}


def score_items(items, ratings, gate):
    required = gate["min_independent_reviewers_per_pair"]
    credit = gate["preference_credit"]
    rows = []
    for name, item in items.items():
        votes, replies = [], defaultdict(list)
        for sheet in ratings:
            prefer, answers = sheet.get(name, ("", {}))
            if prefer:
                outcome = "tie" if prefer == "tie" else f"{item['order'][prefer]}_win"
                votes.append(credit[outcome])
            for side, arm in item["order"].items():
                for metric in JUDGMENTS:
                    value = answers.get(f"{metric}_{side}")
                    if value:
                        replies[(arm, metric)].append(value == "yes")
        reviewed = len(votes) >= required
        preference = None
        if reviewed:
            preference = sum(votes) / len(votes)
        elif False in item["available"].values():
            preference = 0.0
        facts = {}
        for arm in ARMS:
            for metric in JUDGMENTS:
                values = replies[(arm, metric)]
                if item["available"][arm] is False and metric != "echoes":
                    facts[f"{metric}_{arm}"] = False
                elif len(values) >= required:
                    facts[f"{metric}_{arm}"] = any(values) if metric == "echoes" else all(values)
                else:
                    facts[f"{metric}_{arm}"] = None
        rows.append({"item": name, **item, "blind_pair_reviewed": reviewed, "preference": preference, **facts})
    preference = preference_estimate(rows, gate)
    continuity = [row for row in rows if row["continuity_check"]]
    measures = {arm: {
        "latest_turn_grounding": rate(rows, f"grounds_{arm}", gate["latest_turn_grounding_rate_min"]),
        "callback_and_correction": rate(continuity, f"recalls_{arm}", gate["seeded_callback_and_correction_rate_min"]),
        "unrequested_semantic_echo": rate(rows, f"echoes_{arm}", gate["unrequested_semantic_echo_rate_max"], maximum=True),
    } for arm in ARMS}
    results = {preference["result"], *(metric["result"] for metric in measures["candidate"].values())}
    return {"result": "failed" if "failed" in results else "passed" if results == {"passed"} else "pending",
            "preference": preference, "measures": measures, "rows": rows}


def score(packet, gates, reviewers, output):
    key_path = packet / "private-key.json"
    key = read_json(key_path)
    if key["gates_sha256"] != file_sha(gates):
        raise ValueError("the listening packet uses different qualification limits")
    for path, digest in key["blinded_files"].items():
        if file_sha(packet / "listening" / path) != digest:
            raise ValueError(f"changed listening packet content: {path}")
    for path, digest in key["sources"].items():
        if file_sha(Path(path)) != digest:
            raise ValueError(f"changed qualification source: {path}")
    gate = read_json(gates)["gates"]["conversational_naturalness"]
    sheets, reviewer_ids, paths, provenance = [], set(), set(), {}
    for reviewer, path in reviewers:
        name, path = reviewer.strip().casefold(), Path(path).resolve()
        if not name or name in reviewer_ids or path in paths:
            raise ValueError("each submitted copy requires a distinct independent reviewer and file")
        reviewer_ids.add(name)
        paths.add(path)
        sheets.append(import_ratings(path, key["items"]))
        provenance[name] = file_sha(path)
    result = score_items(key["items"], sheets, gate)
    write_json(output, {"packet_key_sha256": file_sha(key_path), "identity": key["identity"],
                        "reviewer_sheet_sha256": provenance, **result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_command = commands.add_parser("prepare")
    for name in ("cases", "registration", "inputs", "gates", "parent", "candidate", "out"):
        prepare_command.add_argument(f"--{name}", type=Path, required=True)
    prepare_command.add_argument("--seed", type=int, required=True)
    score_command = commands.add_parser("score")
    for name in ("packet", "gates", "out"):
        score_command.add_argument(f"--{name}", type=Path, required=True)
    score_command.add_argument("--rating", nargs=2, action="append", default=[], metavar=("REVIEWER", "CSV"))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.cases, args.registration, args.inputs, args.gates, args.parent, args.candidate, args.out, args.seed)
    else:
        score(args.packet, args.gates, args.rating, args.out)


if __name__ == "__main__":
    main()
