import csv
from hashlib import sha256
import importlib
import json
from pathlib import Path

import pytest


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
GATES = EXPERIMENT / "CONVERSATION_GATES.json"


@pytest.fixture
def naturalness(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    return importlib.import_module("score_naturalness_qualification")


def test_frozen_panel_covers_registered_slices_and_rejects_leaked_corpus_turn(naturalness, tmp_path):
    freeze = importlib.import_module("prepare_naturalness_qualification").freeze
    scenes = EXPERIMENT / "naturalness_qualification_scenarios.jsonl"
    cases, counts, _ = freeze(scenes, GATES, [])
    assert (counts["conversations"], counts["pairs"], counts["continuity_checks"]) == (60, 264, 54)
    assert all(len(row["turns"]) == 8 for row in cases if row["slice"] == "long_session")
    prior = tmp_path / "corpus.jsonl"
    prompt = cases[0]["turns"][0]["prompt"]
    prior.write_text(json.dumps({"context": [["Speaker 1", prompt.upper()]]}) + "\n")
    with pytest.raises(ValueError, match="overlapping"):
        freeze(scenes, GATES, [prior])


def test_two_reviews_required_and_missing_playback_limits_pair_coverage(naturalness):
    gate = naturalness.read_json(GATES)["gates"]["conversational_naturalness"]
    gate.update(min_blind_pairs_per_model=3, min_independent_conversations_per_model=3)
    items, yes = {}, {}
    for index in range(3):
        name = str(index)
        order = {"a": "parent", "b": "candidate"} if index else {"a": "candidate", "b": "parent"}
        items[name] = {"group": name, "slice": "correction", "continuity_check": "Keep the correction.",
                       "available": {"parent": True, "candidate": True}, "order": order}
        yes[name] = (next(side for side, arm in order.items() if arm == "candidate"),
                     {f"{metric}_{side}": "no" if metric == "echoes" else "yes"
                      for metric in naturalness.JUDGMENTS for side in naturalness.SIDES})
    assert naturalness.score_items(items, [yes], gate)["result"] == "pending"
    passed = naturalness.score_items(items, [yes, yes], gate)
    assert passed["result"] == "passed"
    assert passed["preference"]["reviewed_conversations"] == 3
    items["0"]["available"]["candidate"] = False
    reduced = {name: review for name, review in yes.items() if name != "0"}
    missing = naturalness.score_items(items, [reduced, reduced], gate)
    assert missing["preference"]["possible_reviewable_pairs"] == 2
    assert missing["result"] == "failed"
    assert missing["measures"]["candidate"]["latest_turn_grounding"]["numerator_confirmed"] == 2


def test_packet_binds_ordered_context_and_rejects_swapped_speaker_audio(naturalness, tmp_path):
    local = tmp_path / "gates.json"
    gate = naturalness.read_json(GATES)["gates"]["conversational_naturalness"]
    gate.update(required_slices=["correction"], min_blind_pairs_per_model=1, min_independent_conversations_per_model=1)
    naturalness.write_json(local, {"gates": {"conversational_naturalness": gate}})
    cases, prompts, registration, inputs = (tmp_path / name for name in ("cases.json", "caller.json", "reg.json", "audio.json"))
    case = {"id": "control", "slice": "correction", "turns": [{"prompt": "I meant the blue one.", "continuity_check": "Use blue."}]}
    naturalness.write_json(cases, [case])
    naturalness.write_json(prompts, [{"id": "control", "turns": ["I meant the blue one."]}])
    naturalness.write_json(registration, {"panel_sha256": naturalness.file_sha(cases), "gates_sha256": naturalness.file_sha(local),
        "caller_prompts_sha256": naturalness.file_sha(prompts), **naturalness.counts_for_gate([case], gate)})
    prompt_sha = sha256(b"I meant the blue one.").hexdigest()
    pcm = tmp_path / f"{prompt_sha}.pcm"
    pcm.write_bytes(b"\x01\x00" * 320)
    pcm_sha = naturalness.file_sha(pcm)
    naturalness.write_json(inputs, {"source_sha256": naturalness.file_sha(prompts),
                                   "turns": [{"id": "control", "utterances": [{"prompt_sha256": prompt_sha, "pcm_sha256": pcm_sha}]}]})
    roots = [tmp_path / arm for arm in naturalness.ARMS]
    for root in roots:
        directory = root / "control"
        directory.mkdir(parents=True)
        identity = {"runtime_id": root.name, "panel_sha256": naturalness.file_sha(cases),
                    "inputs_sha256": naturalness.file_sha(inputs), "catalog_sha256": "catalog", "vad_sha256": "vad", "timeout": 100}
        naturalness.write_json(root / "capture-identity.json", identity)
        speaker = directory / "reply.wav"
        naturalness.caller_clip(pcm, speaker)
        events = directory / "events.json"
        naturalness.write_json(events, [])
        frame = {"pcm_sha256": pcm_sha, "commit_count": 1, "completed_playback": True,
                 "events_artifact": events.name, "speaker_artifact": speaker.name,
                 "speaker_sha256": naturalness.file_sha(speaker)}
        naturalness.write_json(directory / "receipt.json", {"runtime_id": root.name, "panel_sha256": identity["panel_sha256"],
            "turns": [frame], "raw_artifacts": {path.name: naturalness.file_sha(path) for path in (speaker, events)}})
    packet = tmp_path / "packet"
    naturalness.prepare(cases, registration, inputs, local, *roots, packet, 43)
    sheet = packet / "listening/ratings.csv"
    with sheet.open(newline="") as stream:
        row, = list(csv.DictReader(stream))
    context, = naturalness.read_json(packet / "listening" / row["episode"])
    assert context["continuity_check"] == "Use blue."
    assert all("candidate" not in name and "parent" not in name for name in context["replies"].values())
    naturalness.score(packet, local, [], tmp_path / "pending.json")
    assert naturalness.read_json(tmp_path / "pending.json")["result"] == "pending"
    (packet / "listening" / context["replies"]["b"]).write_bytes(b"different reply")
    with pytest.raises(ValueError, match="changed listening packet"):
        naturalness.score(packet, local, [], tmp_path / "invalid.json")
