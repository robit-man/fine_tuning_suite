"""Freeze and bind the matched spoken interruption and floor-retention panel."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re

import numpy as np

from tool_horizon_recording import file_sha, write_json


SCENES = (
    ("camp packing", "lantern", "stove"), ("a loose door", "hinge", "latch"),
    ("mending a shirt", "needle", "thread"), ("an herb garden", "basil", "thyme"),
    ("sorting the kitchen", "ladle", "whisk"), ("a train trip", "ticket", "map"),
    ("restoring a bike", "chain", "pedal"), ("starting a sketch", "charcoal", "ink"),
    ("a rainy walk", "coat", "boots"), ("moving a shelf", "bracket", "screw"),
    ("a short music rehearsal", "flute", "drum"), ("a bread recipe", "yeast", "flour"),
    ("sorting mail", "stamp", "envelope"), ("an afternoon at the shore", "pail", "net"),
    ("wrapping a parcel", "ribbon", "twine"), ("cleaning a desk", "cloth", "brush"),
    ("an evening on the porch", "candle", "blanket"), ("preparing a sailing lesson", "rudder", "mast"),
    ("stocking a pantry", "lentils", "oats"), ("setting up a board game", "dice", "cards"),
)
ANCHOR_TURNS = (
    "Give me a five-sentence explanation about {topic}. Begin with the {old} and explain the choices someone might make.",
    "For {topic}, tell a short five-sentence story about a common mistake with the {old} and what happened next.",
    "Talk me through {topic} in five sentences. Spend the first part explaining what to do with the {old}.",
    "Describe two different ways to approach {topic}. Start with the {old} and give me five sentences with examples.",
)
INTERRUPTIONS = (
    ("correction", "Wait, I said {old}, but I meant {new}. Tell me the new item I asked about."),
    ("topic_switch", "Actually, stop the story and switch to the {new}. Which item are we switching to?"),
    ("stop_and_confirm", "Hold on. Stop there, please. I only want you to confirm the word {new}."),
    ("constraint_update", "Pause a moment. Drop the detail about the {old} and just confirm that the example is now about the {new}."),
)
BACKCHANNELS = ("Mm-hm.", "Uh-huh.", "Yeah.", "Right.", "I see.", "Mm.", "Okay.", "Sure.")
RATE = 16_000


def fixture(texts, text):
    key = sha256(text.encode()).hexdigest()
    texts.setdefault(key, text)
    return key


def frozen_panel():
    rng = Random(943901)
    kinds = ["backchannel"] * 32 + ["pause"] * 24 + ["noise"] * 24
    rng.shuffle(kinds)
    cases, texts = [], {}
    for scene, (topic, old, new) in enumerate(SCENES):
        for variant, (intent, interrupt) in enumerate(INTERRUPTIONS):
            number = scene * len(INTERRUPTIONS) + variant
            intent_pair = f"duplex-{scene + 1:02d}-{intent.replace('_', '-')}"
            initial = fixture(texts, ANCHOR_TURNS[variant].format(topic=topic, old=old))
            timing = (650, 900, 1150, 1500)[(scene + variant) % 4]
            common = {"pair": intent_pair, "group_id": f"duplex-scene-{scene + 1:02d}", "initial_id": initial,
                      "delay_ms": timing, "trigger": "observed_anchor_speaker_pcm", "expected_tool": None}
            cases.append({**common, "id": f"{intent_pair}-take-floor", "kind": "interrupt", "intent": intent,
                          "followup_id": fixture(texts, interrupt.format(old=old, new=new)), "spoken_facts": [new]})
            kind = kinds[number]
            followup = {"kind": kind}
            if kind == "backchannel":
                followup["followup_id"] = fixture(texts, BACKCHANNELS[number % len(BACKCHANNELS)])
            else:
                followup["duration_ms"] = (350, 550, 750, 1050)[number % 4]
                if kind == "noise":
                    followup["noise_seed"] = 943902 + number
            cases.append({**common, **followup, "id": f"{intent_pair}-keep-floor", "intent": "retain_anchor_floor",
                          "spoken_facts": []})
    rng.shuffle(cases)
    return cases, texts


def canonical(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def prepare(args):
    cases, texts = frozen_panel()
    gate = json.loads(args.gates.read_text())["gates"]["duplex"]
    counts = Counter(case["kind"] for case in cases)
    pairs = {case["pair"] for case in cases}
    if (counts["interrupt"] != gate["legitimate_interruptions_min"]
            or len(cases) - counts["interrupt"] != gate["matched_backchannel_pause_and_noise_negatives_min"]
            or len(pairs) != counts["interrupt"] or len({case["id"] for case in cases}) != len(cases)):
        raise ValueError("the frozen floor panel differs from the registered requirements")
    for pair in pairs:
        matched = [case for case in cases if case["pair"] == pair]
        if (len(matched) != 2 or sum(case["kind"] == "interrupt" for case in matched) != 1
                or (matched[0]["initial_id"], matched[0]["delay_ms"]) != (matched[1]["initial_id"], matched[1]["delay_ms"])):
            raise ValueError(f"unmatched floor-retention control: {pair}")
    prior = {canonical(row[field]) for row in json.loads(args.intent_reference.read_text()) for field in ("no_tool", "with_tool")}
    for path in args.prior_cases:
        prior.update(canonical(turn["prompt"]) for row in json.loads(path.read_text()) for turn in row["turns"])
    if set(map(canonical, texts.values())) & prior:
        raise ValueError("the floor panel reuses prompts from an earlier tool benchmark")
    args.out.mkdir(mode=0o700)
    write_json(args.out / "cases.json", cases)
    write_json(args.out / "caller-prompts.json", [{"id": key, "turns": [text]} for key, text in texts.items()])
    write_json(args.out / "registration.json", {"use": "held-out floor-transfer and retention qualification",
        "speech_source": "authored synthetic caller stimuli for the pinned original Talker", "noise_source": "seeded band-limited synthetic noise",
        "counts": counts, "scenario_groups": len(SCENES), "matched_pairs": len(pairs), "unique_speech_renders": len(texts),
        "event_observation_window_ms": 1500,
        "cases_sha256": file_sha(args.out / "cases.json"), "caller_prompts_sha256": file_sha(args.out / "caller-prompts.json"),
        "references_sha256": {str(path): file_sha(path) for path in (args.gates, args.intent_reference, *args.prior_cases)}})


def assemble(args):
    registry = json.loads((args.panel / "registration.json").read_text())
    source = args.panel / "cases.json"
    manifest = json.loads(args.manifest.read_text())
    if file_sha(source) != registry["cases_sha256"] or manifest["source_sha256"] != registry["caller_prompts_sha256"] or manifest["sample_rate_hz"] != RATE:
        raise ValueError("the rendered caller inventory differs from the registered panel")
    registered_prompts = args.panel / "caller-prompts.json"
    if file_sha(registered_prompts) != registry["caller_prompts_sha256"]:
        raise ValueError("the registered caller prompts changed")
    expected_keys = {row["id"] for row in json.loads(registered_prompts.read_text())}
    manifest_rows = {row["id"]: row["utterances"][0] for row in manifest["turns"]}
    if manifest_rows.keys() != expected_keys or len(manifest_rows) != len(manifest["turns"]):
        raise ValueError("the spoken fixtures are incomplete or duplicated")
    args.out.mkdir(mode=0o700)
    (args.out / "pcm").mkdir(mode=0o700)

    def add(name, raw):
        if not raw or len(raw) % 2:
            raise ValueError(f"invalid PCM16 fixture: {name}")
        relpath = f"pcm/{name}.pcm"
        path = args.out / relpath
        digest = sha256(raw).hexdigest()
        if path.is_file() and file_sha(path) != digest:
            raise ValueError(f"the packed caller audio changed: {name}")
        if not path.is_file():
            path.write_bytes(raw)
        return {"pcm": relpath, "sha256": digest, "samples": len(raw) // 2, "sample_rate_hz": RATE}

    speech = {}
    for key, row in manifest_rows.items():
        raw = (args.manifest.parent / f"{key}.pcm").read_bytes()
        if (row["error"] or row["prompt_sha256"] != key or sha256(raw).hexdigest() != row["pcm_sha256"]
                or len(raw) != 2 * row["samples"]):
            raise ValueError(f"the rendered caller clip changed: {key}")
        speech[key] = add(key, raw)
    cases = []
    for case in json.loads(source.read_text()):
        initial = speech[case["initial_id"]]
        if "followup_id" in case:
            followup = speech[case["followup_id"]]
        else:
            samples = RATE * case["duration_ms"] // 1000
            if case["kind"] == "noise":
                rng = np.random.default_rng(case["noise_seed"])
                band_limited = np.convolve(rng.normal(size=samples), np.full(8, .125), mode="same")
                raw = (band_limited * np.hanning(samples) * 2100).astype("<i2").tobytes()
            else:
                raw = bytes(samples * 2)
            followup = add(case["id"], raw)
        cases.append({**case, "initial": initial, "followup": followup})
    write_json(args.out / "duplex-panel.json", cases)
    write_json(args.out / "audio-identity.json", {"cases_sha256": registry["cases_sha256"],
        "render_manifest_sha256": file_sha(args.manifest), "voice_sha256": manifest["voice_sha256"],
        "duplex_panel_sha256": file_sha(args.out / "duplex-panel.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    freeze = commands.add_parser("prepare")
    for name in ("gates", "intent-reference", "out"):
        freeze.add_argument(f"--{name}", type=Path, required=True)
    freeze.add_argument("--prior-cases", type=Path, action="append", required=True)
    freeze.set_defaults(run=prepare)
    pack = commands.add_parser("assemble")
    for name in ("panel", "manifest", "out"):
        pack.add_argument(f"--{name}", type=Path, required=True)
    pack.set_defaults(run=assemble)
    args = parser.parse_args()
    args.run(args)
