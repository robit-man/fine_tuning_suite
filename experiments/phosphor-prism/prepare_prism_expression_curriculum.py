"""Prepare fixed-word, split-separated Prism speech expression supervision."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import wave

from render_expression_controls import render
from training_suite.sophon_speech import MARKUP, SophonSpeech, render_sophon_pcm16, validate_speech_text


@dataclass(frozen=True)
class Example:
    name: str
    split: str
    emotion: str
    line: str
    focus: tuple[str, str] | None = None
    cue: str = ""


EXAMPLES = (
    Example("cellar", "train", "fear", "Something moved under the cellar stairs.",
            ("Something moved", "cellar stairs"), "[gasp]"),
    Example("shore", "train", "fear", "Please stay close until we reach the shore.",
            ("stay close", "reach the shore"), "[breath]"),
    Example("window", "train", "fear", "That knock came from the upstairs window.",
            ("That knock", "upstairs window"), "[gasp]"),
    Example("locker", "train", "anger", "I told you to leave my locker alone.",
            ("I told you", "leave my locker alone")),
    Example("credit", "train", "anger", "You promised they would get credit for their work.",
            ("You promised", "credit for their work")),
    Example("terms", "train", "anger", "You cannot change the terms after we agree.",
            ("You cannot", "change the terms")),
    Example("band", "train", "joy", "Our band finally got a Saturday booking.",
            ("Our band", "Saturday booking"), "[laughter]"),
    Example("hours", "train", "neutral", "The library closes at eight tonight."),
    Example("rattle", "validation", "fear", "Can you hear that rattle in the vent?",
            ("hear that rattle", "in the vent"), "[breath]"),
    Example("message", "validation", "anger", "This is the third time you ignored my message.",
            ("third time", "ignored my message")),
    Example("result", "validation", "joy", "We sold every ticket to the matinee.",
            ("We sold", "every ticket"), "[laughter]"),
    Example("recipe", "validation", "neutral", "The recipe uses two tablespoons of oil."),
    Example("footsteps", "holdout", "fear", "I can hear footsteps on the roof.",
            ("I can hear", "footsteps on the roof"), "[gasp]"),
    Example("boundary", "holdout", "anger", "I said the door stays locked while I am away.",
            ("I said", "door stays locked")),
    Example("stars", "holdout", "joy", "The clouds cleared and we can see the stars.",
            ("The clouds cleared", "see the stars"), "[laughter]"),
    Example("deck", "holdout", "neutral", "The blue folder is on the second shelf."),
)
DELIVERY = {"fear": "with apprehension", "anger": "with controlled anger", "joy": "with joy",
            "neutral": "in a matter of fact voice"}
EXTRA_HOLDOUT = (
    Example("light", "holdout", "fear", "The light went out beside me.",
            ("The light", "went out"), "[gasp]"),
    Example("quiet", "holdout", "fear", "The room got quiet all at once.",
            ("got quiet", "all at once"), "[breath]"),
    Example("shadows", "holdout", "fear", "I saw a shadow at the window.",
            ("I saw", "a shadow"), "[gasp]"),
    Example("wait", "holdout", "fear", "Wait here until the noise stops.",
            ("Wait here", "the noise stops"), "[breath]"),
    Example("book", "holdout", "anger", "Give me my book back right now.",
            ("my book", "right now")),
    Example("stop", "holdout", "anger", "I told you to stop touching it.",
            ("I told you", "stop touching it")),
    Example("promise", "holdout", "anger", "You broke your promise to me.",
            ("You broke", "your promise")),
    Example("answer", "holdout", "anger", "I asked for a straight answer.",
            ("I asked", "a straight answer")),
    Example("marker", "holdout", "neutral", "The marker is on the table."),
    Example("bus", "holdout", "neutral", "The next bus leaves at noon."),
)
SHORT_REQUEST = {"fear": "Sound scared. Say", "anger": "Sound angry. Say", "neutral": "Say plainly"}
REPAIR_REQUEST = {"fear": "Please use a frightened voice to say these words",
                  "anger": "Please say this sentence in an angry voice",
                  "joy": "Please use a joyful voice to say these words",
                  "neutral": "Please repeat this sentence in a plain voice"}

# Disjoint lines exercise distinct fear responses and anger supported only by emphasis.
# Neutral targets remain plain through the full dial range.
CUE_EXPANSION = (
    Example("tracks", "train", "fear", "The footsteps stopped right behind us.",
            ("The footsteps", "right behind us"), "[gasp]"),
    Example("attic", "train", "fear", "I heard something moving in the attic.",
            ("heard something", "in the attic"), "[breath]"),
    Example("rail", "train", "fear", "Take my hand and keep moving slowly.",
            ("Take my hand", "moving slowly")),
    Example("curtain", "train", "fear", "There is someone behind the curtain.",
            ("someone", "behind the curtain"), "[gasp]"),
    Example("scraping", "train", "fear", "That scraping sound is getting closer.",
            ("scraping sound", "getting closer"), "[breath]"),
    Example("drawer", "train", "anger", "Leave my things where you found them.",
            ("Leave my things", "where you found them")),
    Example("fair", "train", "anger", "That was unfair and you know it.",
            ("That was unfair", "you know it")),
    Example("word", "train", "anger", "You gave me your word last week.",
            ("gave me your word", "last week")),
    Example("name", "train", "anger", "Take my name off that message.",
            ("Take my name", "off that message")),
    Example("limit", "train", "anger", "You crossed a line when you said that.",
            ("crossed a line", "when you said that")),
    Example("paper", "train", "neutral", "The paper is beside the printer."),
    Example("hall", "train", "neutral", "The red hall is on the left."),
    Example("bolt", "validation", "fear", "Someone is turning the bolt from outside.",
            ("turning the bolt", "from outside"), "[gasp]"),
    Example("torch", "validation", "fear", "Keep the light on until we are clear.",
            ("Keep the light on", "until we are clear"), "[breath]"),
    Example("seat", "validation", "anger", "I saved that seat for someone else.",
            ("I saved that seat", "someone else")),
    Example("permission", "validation", "anger", "You had no right to open that box.",
            ("no right", "open that box")),
    Example("linen", "validation", "neutral", "The clean towels are in the basket."),
    Example("bowl", "validation", "neutral", "There are three apples in the bowl."),
    Example("ceiling", "holdout", "fear", "I saw the ceiling start to shift.",
            ("the ceiling", "start to shift"), "[gasp]"),
    Example("tunnel", "holdout", "fear", "Let us get out of this tunnel.",
            ("Let us get out", "of this tunnel"), "[breath]"),
    Example("photos", "holdout", "anger", "Delete those photos from your phone.",
            ("Delete those photos", "from your phone")),
    Example("blame", "holdout", "anger", "Stop blaming me for your mistake.",
            ("Stop blaming me", "your mistake")),
    Example("path", "holdout", "neutral", "The path turns left at the stone wall."),
    Example("pot", "holdout", "neutral", "The small pot holds a cup of water."),
)


def authored_target(example, level, *, full_dial=False):
    if level == 0 or example.focus is None:
        return example.line
    text = example.line
    if level == 1:
        # A restrained reading stresses just one word inside the authored span.
        focus = (example.focus[-1],)
    elif level == 2 or (level == 3 and example.cue == "[breath]"):
        focus = example.focus[-1:]
    elif full_dial and level == 4 and not example.cue:
        first, last = example.focus
        start = text.index(first)
        end = text.index(last, start + len(first)) + len(last)
        focus = (text[start:end],)
    else:
        focus = example.focus
    for phrase in focus:
        if text.count(phrase) != 1:
            raise ValueError(f"ambiguous emphasis span in {example.name}")
        emphasis = f"<strong>{phrase}</strong>"
        if level == 1:
            before, _, word = phrase.rpartition(" ")
            emphasis = f"{before} <strong>{word}</strong>" if before else emphasis
        text = text.replace(phrase, emphasis, 1)
    if (level == 4 or level == 3 and example.cue == "[breath]") and example.cue:
        text = f"{example.cue} {text}"
    validate_speech_text(text)
    if MARKUP.sub("", text).strip() != example.line:
        raise ValueError(f"expression markup changed the words in {example.name}")
    return text


def write_request(worker, request, path):
    signal = render_sophon_pcm16(worker, request, "en", sample_rate=16_000)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        wav.writeframes(signal)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(worker, output, voice_sha256, examples, levels, requests):
    output.mkdir(mode=0o700)
    report = {"scope": "authored synthetic draft supervision, cue realization requires independent review",
              "voice_sha256": voice_sha256, "groups": [], "pairs": []}
    (output / "ready").touch()
    for item in examples:
        request = f"{requests[item.emotion]}: {item.line}"
        source = output / f"{item.name}-request.wav"
        request_digest = write_request(worker, request, source)
        variants = {}
        rendered = {}
        for level in levels:
            target = authored_target(item, level, full_dial=len(levels) == 5)
            # Identical instructions share the same recording rather than introducing sampling noise.
            if target not in rendered:
                rendered[target] = render(worker, target, output / f"{item.name}-{level}.wav")
            variants[str(level)] = rendered[target]
        report["groups"].append({"id": item.name, "split": item.split, "style": item.emotion,
                                 "verbatim": item.line, "spoken_request": request,
                                 "request_file": source.name, "request_sha256": request_digest,
                                 "variants": variants})
        for level in (str(value) for value in levels if value):
            report["pairs"].append({"id": f"{item.name}-{level}", "requested_expression": item.emotion,
                                    "plain": variants["0"], "expressive": variants[level]})
        temporary = output / "summary.tmp"
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(output / "summary.json")
        print(f"{item.split} {item.emotion} {item.name}", flush=True)


def repair_requests(worker, output, voice_sha256, manifest, screen):
    """Rerender failed instructions and preserve the verified delivery targets byte for byte."""
    raw = manifest.read_bytes()
    evidence = screen.read_bytes()
    report = json.loads(raw)
    original = {row["id"]: row for row in json.loads(evidence)["curriculum"]["groups"]}
    if report["voice_sha256"] != voice_sha256 or len(original) != len(report["groups"]):
        raise ValueError("repair requires the same bundled voice and a complete lexical screen")
    output.mkdir(mode=0o700)
    repaired = []

    def verified_path(name, digest):
        source = manifest.parent / name
        if source.name != name or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"repair source changed: {name}")
        return source.resolve(strict=True)

    for group in report["groups"]:
        name = group["id"]
        check = original.pop(name)
        original_request = group["spoken_request"]
        if (check["request"]["expected"] != original_request or check["input_sha256"] != group["request_sha256"]
                or check["style"] != group["style"] or check["split"] != group["split"]):
            raise ValueError(f"repair evidence mismatches {name}")
        targets = {asset["file"]: asset["waveform_sha256"] for asset in group["variants"].values()}
        for file, digest in targets.items():
            (output / file).symlink_to(verified_path(file, digest))
        source = verified_path(group["request_file"], group["request_sha256"])
        destination = output / group["request_file"]
        if check["request"]["wer"] == 0:
            destination.symlink_to(source)
            continue
        request = f"{REPAIR_REQUEST[group['style']]}: {group['verbatim']}"
        old_digest = group["request_sha256"]
        group["request_sha256"] = write_request(worker, request, destination)
        group["spoken_request"] = request
        repaired.append({"id": name, "request": original_request, "request_sha256": old_digest})
        print(f"Rerendered {group['split']} {group['style']} {name}", flush=True)
    report["request_repair"] = {"source_manifest_sha256": hashlib.sha256(raw).hexdigest(),
                                "source_screen_sha256": hashlib.sha256(evidence).hexdigest(),
                                "replaced_requests": repaired}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--voice-sha256", required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--extra-holdout", action="store_true",
                       help="Render separate short fear, anger and neutral test prompts")
    modes.add_argument("--cue-expansion", action="store_true",
                       help="Render short fear, anger and neutral prompts across all five settings")
    modes.add_argument("--repair-screen", type=Path, help="Rerender requests that failed this lexical screen")
    parser.add_argument("--reuse-targets", type=Path, help="Original summary.json for --repair-screen")
    args = parser.parse_args()
    if bool(args.repair_screen) != bool(args.reuse_targets):
        parser.error("--repair-screen and --reuse-targets must be provided together")
    worker = SophonSpeech(args.worker)
    if args.repair_screen:
        repair_requests(worker, args.out, args.voice_sha256, args.reuse_targets, args.repair_screen)
        return
    examples = CUE_EXPANSION if args.cue_expansion else EXTRA_HOLDOUT if args.extra_holdout else EXAMPLES
    levels = (0, 1, 2, 3, 4) if args.cue_expansion else (0, 2, 4)
    requests = REPAIR_REQUEST if args.cue_expansion else SHORT_REQUEST if args.extra_holdout else {
        mood: f"Say this line {delivery}" for mood, delivery in DELIVERY.items()
    }
    prepare(worker, args.out, args.voice_sha256, examples, levels, requests)


if __name__ == "__main__":
    main()
