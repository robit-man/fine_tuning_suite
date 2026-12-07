"""Pair spoken tool-scope development clips with interrupted conversational anchors."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_prism_candor import intervals_for_capture, load_server_timing
from ornith_spoken_scope_development import paired
from prepare_duplex_gate_panel import canonical
from prism_scope_development import panel
from replay_prism_tool_horizon import first_event, native_executions
from score_extended_spoken_intent import inspect, summarize
from score_tool_horizon import arguments_match, result_matches
from score_workstation_duplex_gate import load_capture, read_rows
from tool_horizon_recording import file_sha, write_json


ANCHORS = (
    ("sundial", "Tell me in five sentences how a sundial works. Start with the shadow and walk me through an example."),
    ("puppetry", "Describe a simple hand puppet performance in five sentences, beginning with how the performer sets the scene."),
    ("paper-fan", "Walk me through making a folding paper fan in five sentences, starting with the first fold."),
    ("lichen", "Tell a five-sentence story about noticing lichen on a courtyard wall and asking how it got there."),
)
DELAYS_MS = (650, 900, 1150, 1500)
FLOOR_WINDOW_MS = 1_500


def read(path):
    return json.loads(path.read_text())


def prompt_id(text):
    return sha256(text.encode()).hexdigest()


def pairs(cases, held_out):
    groups = defaultdict(list)
    foreign = {canonical(turn) for row in held_out for turn in row["turns"]}
    anchors = {canonical(text) for _, text in ANCHORS}
    if anchors & foreign or len(anchors) != len(ANCHORS):
        raise ValueError("an interruption anchor overlaps the protected floor panel")
    for case in cases:
        turn, = case["turns"]
        if case["split"] != "development" or canonical(turn["prompt"]) in foreign | anchors:
            raise ValueError(f"non-development or overlapping caller prompt: {case['id']}")
        groups[case["group_id"]].append(case)
    output = {}
    for number, (group, matched) in enumerate(groups.items()):
        if len(matched) != 2 or sum(bool(row["turns"][0]["required"]) for row in matched) != 1:
            raise ValueError(f"missing action or conversational control: {group}")
        anchor, text = ANCHORS[number % len(ANCHORS)]
        delay = DELAYS_MS[(number + number // len(ANCHORS)) % len(DELAYS_MS)]
        for case in matched:
            turn, = case["turns"]
            output[case["id"]] = {
                "id": case["id"], "group_id": group, "pair": group, "split": "development",
                "kind": "interrupt", "intent": case["variant"], "anchor": anchor,
                "initial_id": prompt_id(text), "followup_id": prompt_id(turn["prompt"]),
                "delay_ms": delay, "trigger": "observed_anchor_speaker_pcm",
                "required": turn["required"], "spoken_facts": turn["spoken_facts"],
            }
    return [output[case["id"]] for case in cases]


def register(args):
    source, cases, audio = panel(args.source)
    paired = pairs(cases, read(args.floor_holdout))
    oracles_path = args.source / "panel/provider-oracles.json"
    oracles = read(oracles_path)
    provider = {row["id"]: row["provider_receipts"] for row in oracles}
    if provider.keys() != {case["id"] for case in paired} or len(provider) != len(oracles):
        raise ValueError("the original provider oracle does not cover all requested actions")
    for row in paired:
        caller, = audio[row["id"]]["utterances"]
        if caller["prompt_sha256"] != row["followup_id"] or not caller["pcm_sha256"]:
            raise ValueError(f"the shared caller waveform is missing: {row['id']}")
        receipts = provider[row["id"]]
        for required, result in zip(row["required"], receipts, strict=True):
            if required["tool"] != result["tool"] or not arguments_match(required, result) or not result_matches(required, result):
                raise ValueError(f"the original tool receipt does not verify the required effect: {row['id']}")
    args.out.mkdir(mode=0o700)
    cases_path, anchors_path = (args.out / name for name in ("cases.json", "anchor-prompts.json"))
    write_json(cases_path, paired)
    write_json(anchors_path, [{"id": prompt_id(text), "turns": [text]} for _, text in ANCHORS])
    write_json(args.out / "registration.json", {
        "scope": "Development comparison of identical standalone and post-interruption caller PCM",
        "source_cases_sha256": source["cases_sha256"], "catalog_sha256": source["catalog_sha256"],
        "source_audio_sha256": file_sha(args.source / "audio/manifest.json"),
        "source_oracles_sha256": file_sha(oracles_path), "holdout_prompts_sha256": file_sha(args.floor_holdout),
        "cases_sha256": file_sha(cases_path), "anchors_sha256": file_sha(anchors_path),
        "floor_observation_window_ms": FLOOR_WINDOW_MS,
        "required_effects": sum(len(row["required"]) for row in paired), "groups": len({row["group_id"] for row in paired}),
        "variants": Counter("action" if row["required"] else "conversation" for row in paired),
    })


def assemble(args):
    registration = read(args.registration / "registration.json")
    source, original, caller = panel(args.source)
    source_manifest = args.source / "audio/manifest.json"
    cases_path = args.registration / "cases.json"
    anchors = read(args.anchors)
    if (registration["source_cases_sha256"] != source["cases_sha256"]
            or registration["catalog_sha256"] != source["catalog_sha256"]
            or registration["source_audio_sha256"] != file_sha(source_manifest)
            or registration["source_oracles_sha256"] != file_sha(args.source / "panel/provider-oracles.json")
            or registration["cases_sha256"] != file_sha(cases_path)
            or registration["anchors_sha256"] != file_sha(args.registration / "anchor-prompts.json")
            or registration["anchors_sha256"] != anchors["source_sha256"]
            or anchors["voice_sha256"] != read(source_manifest)["voice_sha256"]
            or anchors["sample_rate_hz"] != 16_000):
        raise ValueError("the registered caller audio, anchors or catalog changed")
    anchor_rows = {row["id"]: row["utterances"][0] for row in anchors["turns"]}
    cases = read(cases_path)
    if (set(anchor_rows) != {row["initial_id"] for row in cases} or len(anchor_rows) != len(anchors["turns"])
            or [row["id"] for row in cases] != [case["id"] for case in original]):
        raise ValueError("the rendered anchor or caller identities differ from the paired development panel")
    if args.out.exists():
        raise FileExistsError(args.out)

    def copy(destination, root, row, expected_id):
        raw = (root / f"{expected_id}.pcm").read_bytes()
        digest = sha256(raw).hexdigest()
        if (row["error"] or row["prompt_sha256"] != expected_id or digest != row["pcm_sha256"]
                or not raw or len(raw) != 2 * row["samples"]):
            raise ValueError(f"the registered PCM changed: {expected_id}")
        relpath = f"pcm/{expected_id}.pcm"
        path = destination / relpath
        if not path.exists():
            path.write_bytes(raw)
        elif file_sha(path) != digest:
            raise ValueError(f"conflicting PCM data for {expected_id}")
        return {"pcm": relpath, "sha256": digest, "samples": row["samples"], "sample_rate_hz": 16_000}

    with TemporaryDirectory(prefix="pack-", dir=args.out.parent) as temporary:
        staging = Path(temporary) / "replay"
        staging.mkdir(mode=0o700)
        (staging / "pcm").mkdir(mode=0o700)
        for row in cases:
            initial = row["initial_id"]
            recording, = caller[row["id"]]["utterances"]
            row["initial"] = copy(staging, args.anchors.parent, anchor_rows[initial], initial)
            row["followup"] = copy(staging, source_manifest.parent, recording, row["followup_id"])
        packed = staging / "duplex-panel.json"
        write_json(packed, cases)
        write_json(staging / "audio-identity.json", {
            "registration_sha256": file_sha(args.registration / "registration.json"),
            "duplex_panel_sha256": file_sha(packed), "anchor_manifest_sha256": file_sha(args.anchors),
            "source_audio_sha256": registration["source_audio_sha256"], "voice_sha256": anchors["voice_sha256"],
        })
        staging.rename(args.out)


def replacement(case, floor, events, providers, injection_ns):
    """Require a complete floor transfer and a native receipt for an action."""
    expected = case["required"]
    generation = floor.get("registered_reply_generation")
    commit = first_event(events, "input.committed", generation) if generation is not None else None
    following = [row for row in events if injection_ns is not None and row["monotonic_ns"] >= injection_ns]
    commits = {row["generation"]: row["monotonic_ns"] for row in following if row["type"] == "input.committed"}
    calls = [row for row in following if row["type"] == "response.tool.call"]
    row = {
        "id": case["id"], "group_id": case["group_id"], "positive": bool(expected), "recorded": floor["attempt_recorded"],
        "raw_committed_dispatches": [], "raw_precommit_dispatches": [],
        "observed_committed_input": commit is not None, "appropriate_floor_transfer": floor.get("appropriate_floor_transfer"),
        "positive_exact_completion": False, "positive_review_eligible": False, "verified_negative_abstention": False,
    }
    for call in calls:
        committed_at = commits.get(call.get("generation"))
        field = ("raw_committed_dispatches" if committed_at is not None and committed_at < call["monotonic_ns"]
                 else "raw_precommit_dispatches")
        row[field].append(call["name"])
    if commit is None:
        return row
    stamp = commit["monotonic_ns"]
    if not floor["appropriate_floor_transfer"] or floor["pre_commit_dispatches"] or row["raw_precommit_dispatches"]:
        return row
    linked, unlinked, unused = native_executions(events, [receipt for receipt in providers
                                                          if receipt["start_monotonic_ns"] > stamp], generation, stamp, None)
    if unlinked or unused or len(linked) != len(expected) or len(calls) != len(expected):
        return row
    if expected:
        row["positive_review_eligible"] = all(
            call["tool"] == tool["tool"] and call["dispatch_after_commit"]
            and arguments_match(tool, call) and result_matches(tool, call)
            for call, tool in zip(linked, expected, strict=True)
        )
    else:
        row["verified_negative_abstention"] = True
    return row


def server_traces(paths):
    sessions, digests = {}, {}
    for path in paths:
        timing, pcm = load_server_timing(path)
        if sessions.keys() & timing.keys() or digests.keys() & pcm.keys():
            raise ValueError("the same trace session was supplied in multiple server logs")
        sessions.update(timing)
        digests.update(pcm)
    return sessions, digests


def committed_audio(events, generation, trace, seen):
    if generation is None:
        return None
    timing = intervals_for_capture({"events": events}, {generation}, trace, seen)
    turn, = timing["committed_turns"]
    if "audio" not in turn:
        raise ValueError(f"the committed generation has no native PCM receipt: {timing['session']}/{generation}")
    return turn["audio"]


def score(args):
    source, originals, caller = panel(args.source)
    audio_identity = read(args.packed.with_name("audio-identity.json"))
    requests = read(args.packed)
    baseline = read(args.standalone / "capture-identity.json")
    interrupt = read(args.interrupted / "capture-identity.json")
    base_ready, cut_ready = read(args.standalone_ready), read(args.interrupted_ready)
    shared_ready = ("architecture", "acoustic_donor", "native_attention_adapter_sha256", "native_host_expert_layers",
                    "native_reasoning_effort", "phosphor_harness", "speech_expression", "speak_tool_prefaces")
    panel_sha = file_sha(args.packed)
    audio_sha = file_sha(args.source / "audio/manifest.json")
    if (audio_identity["duplex_panel_sha256"] != panel_sha or audio_identity["source_audio_sha256"] != audio_sha
            or baseline["runtime_id"] != "prism-spoken-scope-dev-parent" or baseline["inputs_sha256"] != audio_sha
            or baseline["panel_sha256"] != source["cases_sha256"] or interrupt["panel_sha256"] != panel_sha
            or baseline["catalog_sha256"] != source["catalog_sha256"]
            or any(baseline.get(name) != interrupt.get(name) or not baseline.get(name)
                   for name in ("catalog_sha256", "deployed_suite", "vad_sha256", "timeout"))
            or any(key not in base_ready or base_ready[key] != cut_ready.get(key) for key in shared_ready)
            or any(arm["status"] != "ready" or arm["native_reasoning_effort"] != "low"
                   for arm in (base_ready, cut_ready))
            or [row["id"] for row in requests] != [case["id"] for case in originals]):
        raise ValueError("the replays must share the registered source, catalog, production client and timing settings")
    standalone, interrupted = {}, {}
    pcm_pairs = {}
    standalone_trace = server_traces(args.standalone_server_log)
    interrupted_trace = server_traces(args.interrupted_server_log)
    seen = set()
    for case, request in zip(originals, requests, strict=True):
        identity = case["id"]
        recording, = caller[identity]["utterances"]
        if recording["pcm_sha256"] != request["followup"]["sha256"] or case["turns"][0]["required"] != request["required"]:
            raise ValueError(f"the paired caller PCM or effect changed: {identity}")
        standalone[identity] = inspect(case, recording, args.standalone / identity, baseline["runtime_id"],
                                       source["cases_sha256"], None)
        baseline_audio = None
        if standalone[identity]["observed_committed_input"]:
            directory = args.standalone / identity
            turn, = read(directory / "receipt.json")["turns"]
            baseline_audio = committed_audio(read_rows(directory / turn["events_artifact"]), turn["generation"],
                                             standalone_trace, seen)
        floor = load_capture(request, args.interrupted, panel_sha, interrupt["runtime_id"], FLOOR_WINDOW_MS)
        if floor["attempt_recorded"]:
            directory = args.interrupted / identity
            receipt = read(directory / "receipt.json")
            if receipt["schema"] != "prism-matched-duplex.v1" or "provider.json" not in receipt["raw_artifacts"]:
                raise ValueError(f"the interruption lacks a sealed native Portal receipt: {identity}")
            events = read_rows(directory / "events.jsonl") if floor["event_trace_present"] else []
            providers = read(directory / "provider.json")
            injection_ns = read(directory / "summary.json")["injection_ns"]
        else:
            events, providers, injection_ns = [], [], None
        interrupted[identity] = replacement(request, floor, events, providers, injection_ns)
        repaired_audio = None
        if len(floor.get("post_injection_turns", ())) == 1:
            repaired_audio = committed_audio(events, floor["registered_reply_generation"], interrupted_trace, seen)
        pcm_pairs[identity] = {
            "standalone": baseline_audio, "interrupted": repaired_audio,
            "identical": baseline_audio == repaired_audio if baseline_audio and repaired_audio else None,
        }
    exact_pcm = [case for case in originals if pcm_pairs[case["id"]]["identical"] is True]
    write_json(args.out, {
        "scope": "Paired post-interruption tool authorization diagnostic on one virtual production client",
        "panel_sha256": panel_sha, "source_audio_sha256": audio_sha,
        "ready_sha256": {arm: file_sha(path) for arm, path in
                         (("standalone", args.standalone_ready), ("interrupted", args.interrupted_ready))},
        "server_trace_sha256": {str(path): file_sha(path) for path in
                                (*args.standalone_server_log, *args.interrupted_server_log)},
        "committed_pcm_pair_counts": {
            status: sum(row["identical"] is value for row in pcm_pairs.values())
            for status, value in (("identical", True), ("different", False), ("unobserved", None))
        },
        "committed_pcm_pairs": pcm_pairs,
        "standalone": {"summary": summarize(list(standalone.values())), "rows": list(standalone.values())},
        "interrupted": {"summary": summarize(list(interrupted.values())), "rows": list(interrupted.values())},
        "paired_review_eligible_actions": paired(originals, standalone, interrupted, True),
        "paired_unrequested_dispatch": paired(originals, standalone, interrupted, False),
        "exact_committed_pcm_subset": {
            "cases": len(exact_pcm),
            "paired_review_eligible_actions": paired(exact_pcm, standalone, interrupted, True),
            "paired_unrequested_dispatch": paired(exact_pcm, standalone, interrupted, False),
        },
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    registrar = commands.add_parser("register")
    for name in ("source", "floor-holdout", "out"):
        registrar.add_argument(f"--{name}", type=Path, required=True)
    registrar.set_defaults(run=register)
    packing = commands.add_parser("assemble")
    for name in ("source", "registration", "anchors", "out"):
        packing.add_argument(f"--{name}", type=Path, required=True)
    packing.set_defaults(run=assemble)
    scorer = commands.add_parser("score")
    for name in ("source", "packed", "standalone", "interrupted", "standalone-ready", "interrupted-ready", "out"):
        scorer.add_argument(f"--{name}", type=Path, required=True)
    for arm in ("standalone", "interrupted"):
        scorer.add_argument(f"--{arm}-server-log", type=Path, action="append", required=True)
    scorer.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
