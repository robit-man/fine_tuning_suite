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


def authored_target(example, level):
    if level == 0 or example.focus is None:
        return example.line
    text = example.line
    for phrase in example.focus[-1:] if level == 2 else example.focus:
        if text.count(phrase) != 1:
            raise ValueError(f"ambiguous emphasis span in {example.name}")
        text = text.replace(phrase, f"<strong>{phrase}</strong>", 1)
    if level == 4 and example.cue:
        text = f"{example.cue} {text}"
    validate_speech_text(text)
    if MARKUP.sub("", text).strip() != example.line:
        raise ValueError(f"expression markup changed the words in {example.name}")
    return text


def prepare(worker, output, voice_sha256, extra_holdout=False):
    output.mkdir(mode=0o700)
    report = {"scope": "authored synthetic draft supervision, cue realization requires independent review",
              "voice_sha256": voice_sha256, "groups": [], "pairs": []}
    (output / "ready").touch()
    for item in EXTRA_HOLDOUT if extra_holdout else EXAMPLES:
        instruction = SHORT_REQUEST[item.emotion] if extra_holdout else f"Say this line {DELIVERY[item.emotion]}"
        request = f"{instruction}: {item.line}"
        signal = render_sophon_pcm16(worker, request, "en", sample_rate=16_000)
        source = output / f"{item.name}-request.wav"
        with wave.open(str(source), "wb") as wav:
            wav.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
            wav.writeframes(signal)
        variants = {}
        for level in (0, 2, 4):
            variants[str(level)] = render(worker, authored_target(item, level),
                                          output / f"{item.name}-{level}.wav")
        report["groups"].append({"id": item.name, "split": item.split, "style": item.emotion,
                                 "verbatim": item.line, "spoken_request": request,
                                 "request_file": source.name, "request_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                                 "variants": variants})
        # Use the established lexical fidelity scorer on both expression levels.
        for level in ("2", "4"):
            report["pairs"].append({"id": f"{item.name}-{level}", "requested_expression": item.emotion,
                                    "plain": variants["0"], "expressive": variants[level]})
        temporary = output / "summary.tmp"
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(output / "summary.json")
        print(f"{item.split} {item.emotion} {item.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--voice-sha256", required=True)
    parser.add_argument("--extra-holdout", action="store_true",
                        help="Render separate short fear, anger and neutral test prompts")
    args = parser.parse_args()
    prepare(SophonSpeech(args.worker), args.out, args.voice_sha256, extra_holdout=args.extra_holdout)


if __name__ == "__main__":
    main()
