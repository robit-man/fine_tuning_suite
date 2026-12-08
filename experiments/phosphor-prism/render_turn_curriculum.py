"""Render an authored four-class turn-taking cohort with the original Talker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from render_expression_controls import render
from training_suite.sophon_speech import SophonSpeech

CLASSES = ("finished", "unfinished", "backchannel", "thinking")
TRAIN = (
    ("The blue folder is on the second shelf.", "The blue folder on the second shelf and",
     "Mm-hmm.", "Give me a second to remember."),
    ("Could you leave it by the window?", "Could you leave it by the",
     "Oh, right.", "Let me think about where it should go."),
    ("I put both tickets in the envelope.", "I put both tickets in the envelope because",
     "I see.", "Hang on. I'm still deciding."),
    ("Take the small bridge.", "Take the bridge just before you reach",
     "Yeah, I follow.", "Wait, which bridge was it?"),
    ("That's everything on the list.", "That's everything on the list except",
     "Mmm, okay.", "Just a moment, let me check my list."),
    ("Please turn the lights down.", "Please turn the lights down when we",
     "Oh, okay.", "Hold on. I'm trying to find the switch."),
    ("The meeting starts at noon.", "The meeting starts at",
     "Right, yeah.", "Let me look at the calendar first."),
    ("I agree. Go ahead and restart it.", "I agree, but before you restart it",
     "Uh-huh.", "One second. I need to think about that."),
    ("Start with the last chapter.", "When you open the last chapter, could you",
     "Huh, I see.", "Umm, let me see."),
    ("That's the answer I needed.", "That's the answer I needed for",
     "Right.", "Give me a moment, please."),
    ("Does it come in green?", "Does it come in a size that would fit",
     "Ah, yes.", "Hmm, let me figure out the size."),
    ("Turn at the next light.", "At the next light, when the road",
     "Yeah, sure.", "Wait a second before you go."),
    ("Thanks, that's all for now.", "Thanks, and the other thing I wanted",
     "Mm, I get it.", "Let me gather my thoughts."),
    ("The delivery came before lunch.", "The delivery came before lunch, so I",
     "Ah, okay.", "Just a second, I almost remember."),
)
EVAL = (
    ("Please bring the kettle from the kitchen.", "When you bring the kettle from the kitchen, also",
     "Mm, yes.", "Just let me check where I left it."),
    ("The store opens at ten.", "The store on the corner opens at",
     "Ah, that makes sense.", "Let me think, I can't recall the time yet."),
    ("Go ahead and open the left drawer.", "Open the left drawer after you",
     "Oh, uh-huh.", "Hold on while I check which one."),
    ("I've already marked the correct box.", "I've marked the box that looks like it",
     "Right, I understand.", "Give me one moment to decide."),
    ("I can hear you clearly now.", "I can hear you clearly now and wanted to",
     "Okay, yes.", "Uh, just give me another moment."),
    ("I'll copy the address into my notebook.", "I'll copy the address into my notebook once you",
     "Yeah, following.", "Wait here a second while I find a pen."),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--voice-sha256", required=True)
    parser.add_argument("--split", choices=("train", "eval"), required=True)
    args = parser.parse_args()
    args.out.mkdir(mode=0o700)
    worker = SophonSpeech(args.worker)
    groups = TRAIN if args.split == "train" else EVAL
    with (args.out / "manifest.jsonl").open("x") as log:
        for index, texts in enumerate(groups):
            group = f"turn-{args.split}-{index:02d}"
            for label, text in zip(CLASSES, texts, strict=True):
                row = render(worker, text, args.out / f"{group}-{label}.wav")
                row.update(group=group, label=label, split=args.split, voice_sha256=args.voice_sha256,
                           assistant_tail="I can explain how that works." if index % 2 == 0 else "")
                log.write(json.dumps(row) + "\n")
                log.flush()


if __name__ == "__main__":
    main()
