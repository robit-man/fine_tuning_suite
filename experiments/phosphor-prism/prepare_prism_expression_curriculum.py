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
    spoken_prompt: str | None = None
    role_contrast: str | None = None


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


CONVERSATION = (
    Example("cracked-pane", "train", "fear", "That came from right outside.",
            ("That came", "right outside"), "[gasp]",
            "In this radio play, a window cracked behind you. React as the character."),
    Example("empty-lift", "train", "fear", "I think we should wait here and listen.",
            ("wait here", "and listen"), "[breath]",
            "For a radio scene, the power just went out. Tell your companion what you think we should do."),
    Example("trolley-reassurance", "train", "neutral", "That was just the trolley. You are safe here.",
            spoken_prompt="I jumped when the trolley clattered past. Please help me calm down."),
    Example("do-not-share", "train", "anger", "Take down the recording and ask me first next time.",
            ("Take down the recording", "ask me first"),
            spoken_prompt="In this fictional scene I shared your recording after you asked me to keep it private. Set a boundary with me."),
    Example("damaged-notes", "train", "anger", "I need you to tell me before you touch my things.",
            ("I need you", "tell me before"),
            spoken_prompt="In this scene I spilled tea on your notes without asking to borrow them. Say why you are upset."),
    Example("return-the-scarf", "train", "neutral", "Thank you for telling me you found it.",
            spoken_prompt="I accused you of taking my scarf, but I just found it under the bed. I am sorry."),
    Example("faded-photo", "train", "sadness", "It makes sense that you miss those days.",
            ("makes sense", "miss those days"), "[sigh]",
            "I found a picture of our old house and really miss living there. Say something kind."),
    Example("publish-poem", "train", "joy", "You did it. Your first poem is going to be published.",
            ("You did it", "going to be published"), "[laughter]",
            "The magazine accepted my first poem. Celebrate the news with me."),
    Example("workshop-revision", "train", "neutral", "The workshop is Sunday afternoon.",
            spoken_prompt="The workshop is Saturday morning. Sorry, I mean Sunday afternoon. When is it?"),
    Example("kept-jacket", "train", "sadness", "That jacket can hold a lot of memories.",
            ("That jacket", "a lot of memories"), "[sigh]",
            "I kept my dad's old jacket because I miss him. Say something kind."),
    Example("back-stairs", "validation", "fear", "I think the sound came from downstairs.",
            ("the sound", "downstairs"), "[breath]",
            "Pretend we are rehearsing a suspense scene. You just heard a sound below us. Say what you heard."),
    Example("ask-to-borrow", "validation", "anger", "Ask before you take anything from my bag.",
            ("Ask before", "from my bag"),
            spoken_prompt="In the scene I took your pen from your bag without asking. Tell me what you want me to do next time."),
    Example("hall-rattle", "validation", "fear", "The noise came from the hall.",
            ("The noise", "from the hall"), "[breath]",
            "Act scared when you hear a noise in the hall."),
    Example("shadow-door", "validation", "fear", "Someone is outside the door.",
            ("Someone", "outside the door"), "[gasp]",
            "You just saw a shadow under the door. React in character."),
    Example("pen-boundary", "validation", "anger", "Please ask before taking my pen.",
            ("Please ask", "taking my pen"),
            spoken_prompt="I took your pen without asking. Tell me to ask first."),
    Example("visiting-date", "validation", "neutral", "Your brother arrives on Monday.",
            spoken_prompt="My brother arrives Sunday. I got that wrong. He arrives on Monday. When is he arriving?"),
    Example("scored-first", "validation", "joy", "Your first goal. What a moment.",
            ("Your first goal", "What a moment"), "[laughter]",
            "I scored my first goal today. Celebrate with me."),
    Example("floor-shift", "holdout", "fear", "Stay with me. I felt the floor move.",
            ("Stay with me", "the floor move"), "[gasp]",
            "In a radio scene, the floor just shifted beneath you. Give me a quick in-character response."),
    Example("give-credit", "holdout", "anger", "Correct the credit and tell people who made it.",
            ("Correct the credit", "who made it"),
            spoken_prompt="In the script I took credit for the sculpture you made. Tell me what you need me to do."),
    Example("broken-watch", "holdout", "neutral", "Thanks for clearing that up.",
            spoken_prompt="I thought you broke my watch. I just found out it stopped because the battery died. I am sorry."),
    Example("old-record", "holdout", "sadness", "Hearing their song again can bring a lot back.",
            ("their song", "a lot back"), "[sigh]",
            "I heard the song my uncle always played. I had forgotten how much I miss him. Say something gentle."),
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


def write_request(worker, request, path, *, quote=None):
    segments = [request]
    if quote is not None:
        if not quote or request.count(quote) != 1:
            raise ValueError("the caller request must contain the exact scene quote once")
        before, _, after = request.partition(quote)
        segments = [part.strip() for part in (before, quote, after) if part.strip()]
        if len(segments) < 2 or " ".join(segments) != request:
            raise ValueError("the caller request needs space-separated quotation and instruction phrases")
    boundary_silence = bytes(2 * 1_280)  # 80 ms of mono PCM16 at 16 kHz.
    signal = boundary_silence.join(render_sophon_pcm16(worker, text, "en", sample_rate=16_000) for text in segments)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        wav.writeframes(signal)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_dialogue_examples(manifest):
    return dialogue_examples(json.loads(manifest.read_text()))


def dialogue_examples(values, *, required_splits=("train", "validation", "holdout")):
    if not isinstance(values, list) or not values:
        raise ValueError("the dialogue curriculum must contain authored groups")
    examples = []
    ids, prompts, answers = set(), set(), set()
    for row in values:
        item = Example(**row)
        if not item.name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in item.name):
            raise ValueError("dialogue case names must be safe local fixture identifiers")
        if (item.split not in {"train", "validation", "holdout"}
                or item.emotion not in {"fear", "anger", "neutral", "sadness", "joy"}):
            raise ValueError(f"invalid dialogue partition or style: {item.name}")
        if not item.spoken_prompt or len(item.spoken_prompt) > 260 or len(item.line) > 180:
            raise ValueError(f"dialogue training needs one short request and reply: {item.name}")
        if item.focus is not None and (not isinstance(item.focus, list) or len(item.focus) != 2):
            raise ValueError(f"expected two emphasis spans: {item.name}")
        request, answer = (" ".join(text.casefold().split()) for text in (item.spoken_prompt, item.line))
        if item.name in ids or request in prompts or answer in answers:
            raise ValueError(f"duplicate dialogue input or reply: {item.name}")
        for level in (0, 2, 4):
            validate_speech_text(authored_target(item, level))
        ids.add(item.name)
        prompts.add(request)
        answers.add(answer)
        examples.append(item)
    if {item.split for item in examples} != set(required_splits):
        raise ValueError(f"dialogue curriculum requires the registered partitions: {', '.join(required_splits)}")
    return examples


def load_role_contrasts(manifest, *, holdout_only=False):
    scenes = json.loads(manifest.read_text())
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("role contrasts require authored scene pairs")
    cases = []
    quotes = set()
    for scene in scenes:
        name = scene["name"]
        if not isinstance(name, str) or not name:
            raise ValueError("each role contrast requires a named scene")
        quote = scene["line"]
        identity = " ".join(quote.casefold().split())
        if identity in quotes or not identity:
            raise ValueError(f"empty or reused quote in scene {name}")
        quotes.add(identity)
        base = {"split": scene["split"], "role_contrast": name}
        for role, response in (("perform", quote), ("review", scene["feedback"])):
            prompt = scene[f"{role}_prompt"]
            if prompt.count("{line}") != 1:
                raise ValueError(f"{role} request must include the scene quote once")
            case = {**base, "name": f"{name}-{role}", "line": response,
                    "emotion": scene["emotion"] if role == "perform" else "neutral",
                    "spoken_prompt": prompt.replace("{line}", quote)}
            if role == "perform":
                case.update(focus=scene.get("focus"), cue=scene.get("cue", ""))
            cases.append(case)
    if holdout_only:
        return dialogue_examples(cases, required_splits=("holdout",))
    return dialogue_examples(cases)


def prepare(worker, output, voice_sha256, examples, levels, requests, *, request_worker=None, request_voice_sha256=None):
    output.mkdir(mode=0o700)
    report = {"scope": "authored synthetic draft supervision, cue realization requires independent review",
              "voice_sha256": voice_sha256, "groups": [], "pairs": []}
    if request_worker is not None:
        report["request_voice_sha256"] = request_voice_sha256
    (output / "ready").touch()
    for item in examples:
        request = item.spoken_prompt or f"{requests[item.emotion]}: {item.line}"
        source = output / f"{item.name}-request.wav"
        request_digest = write_request(request_worker or worker, request, source)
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
                                 "variants": variants,
                                 **({"role_contrast": item.role_contrast} if item.role_contrast else {}),
                                 **({"task": "conversational_reply"} if item.spoken_prompt else {})})
        for level in (str(value) for value in levels if value):
            report["pairs"].append({"id": f"{item.name}-{level}", "requested_expression": item.emotion,
                                    "plain": variants["0"], "expressive": variants[level]})
        temporary = output / "summary.tmp"
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(output / "summary.json")
        print(f"{item.split} {item.emotion} {item.name}", flush=True)


def repair_requests(worker, output, voice_sha256, manifest, screen, *, request_worker=None, request_voice_sha256=None,
                    split_role_scenes=None, holdout_role_contrasts=False):
    """Rerender failed instructions and preserve the verified delivery targets byte for byte."""
    raw = manifest.read_bytes()
    evidence = screen.read_bytes()
    report = json.loads(raw)
    original = {row["id"]: row for row in json.loads(evidence)["curriculum"]["groups"]}
    if (report["voice_sha256"] != voice_sha256 or report.get("request_voice_sha256") != request_voice_sha256
            or len(original) != len(report["groups"])):
        raise ValueError("repair requires the same bundled voice and a complete lexical screen")
    quotes = {}
    if split_role_scenes is not None:
        examples = {example.name: example for example in load_role_contrasts(
            split_role_scenes, holdout_only=holdout_role_contrasts,
        )}
        for group in report["groups"]:
            case = examples.get(group["id"])
            if (case is None or case.spoken_prompt != group["spoken_request"] or case.split != group["split"]
                    or case.role_contrast != group.get("role_contrast")):
                raise ValueError(f"split rerender requires the matching authored scene for {group['id']}")
            quotes[case.name] = examples[f"{case.role_contrast}-perform"].line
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
        request = (original_request if group.get("task") == "conversational_reply"
                   else f"{REPAIR_REQUEST[group['style']]}: {group['verbatim']}")
        old_digest = group["request_sha256"]
        group["request_sha256"] = write_request(request_worker or worker, request, destination, quote=quotes.get(name))
        group["spoken_request"] = request
        repaired.append({"id": name, "request": original_request, "request_sha256": old_digest})
        print(f"Rerendered {group['split']} {group['style']} {name}", flush=True)
    report["request_repair"] = {"source_manifest_sha256": hashlib.sha256(raw).hexdigest(),
                                "source_screen_sha256": hashlib.sha256(evidence).hexdigest(),
                                "replaced_requests": repaired}
    if split_role_scenes is not None:
        report["request_repair"].update(split_scene_manifest_sha256=hashlib.sha256(split_role_scenes.read_bytes()).hexdigest(),
                                        join_silence_ms=80)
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
    modes.add_argument("--conversation", action="store_true",
                       help="Render spontaneous conversational supervision with contrast cases")
    modes.add_argument("--dialogue-manifest", type=Path, help="Render independently authored conversational groups")
    modes.add_argument("--role-contrast-manifest", type=Path,
                       help="Render paired perform and review turns with the same quoted line")
    parser.add_argument("--five-level-dialogue", action="store_true",
                        help="Render a dialogue manifest at all five expression settings")
    modes.add_argument("--repair-screen", type=Path, help="Rerender requests that failed this lexical screen")
    parser.add_argument("--reuse-targets", type=Path, help="Original summary.json for --repair-screen")
    parser.add_argument("--split-role-scenes", type=Path,
                        help="With --repair-screen, render the exact quotation and adjacent instructions as separate phrases")
    parser.add_argument("--holdout-role-contrasts", action="store_true",
                        help="Render or repair a manifest containing only reserved role contrasts")
    parser.add_argument("--case", action="append", help="Render only the named case. Repeat to select several.")
    parser.add_argument("--request-worker", help="Optional second original Talker endpoint for the caller voice")
    parser.add_argument("--request-voice-sha256")
    args = parser.parse_args()
    if bool(args.repair_screen) != bool(args.reuse_targets):
        parser.error("--repair-screen and --reuse-targets must be provided together")
    if args.split_role_scenes is not None and args.repair_screen is None:
        parser.error("--split-role-scenes requires --repair-screen")
    if args.holdout_role_contrasts and args.role_contrast_manifest is None and args.split_role_scenes is None:
        parser.error("--holdout-role-contrasts requires a role contrast manifest")
    if bool(args.request_worker) != bool(args.request_voice_sha256):
        parser.error("the caller Talker needs its matching --request-voice-sha256")
    if args.five_level_dialogue and args.dialogue_manifest is None and args.role_contrast_manifest is None:
        parser.error("--five-level-dialogue requires a dialogue or role-contrast manifest")
    worker = SophonSpeech(args.worker)
    caller = {"request_worker": SophonSpeech(args.request_worker) if args.request_worker else None,
              "request_voice_sha256": args.request_voice_sha256}
    if args.repair_screen:
        if args.case:
            parser.error("--case applies only to initial rendering")
        repair_requests(worker, args.out, args.voice_sha256, args.reuse_targets, args.repair_screen,
                        split_role_scenes=args.split_role_scenes, holdout_role_contrasts=args.holdout_role_contrasts, **caller)
        return
    examples = CONVERSATION if args.conversation else (
        CUE_EXPANSION if args.cue_expansion else EXTRA_HOLDOUT if args.extra_holdout else EXAMPLES
    )
    if args.dialogue_manifest is not None:
        examples = load_dialogue_examples(args.dialogue_manifest)
    if args.role_contrast_manifest is not None:
        examples = load_role_contrasts(args.role_contrast_manifest, holdout_only=args.holdout_role_contrasts)
    if args.case:
        if unknown := set(args.case) - {example.name for example in examples}:
            parser.error(f"unknown cases: {', '.join(sorted(unknown))}")
        examples = [example for example in examples if example.name in args.case]
    levels = (0, 1, 2, 3, 4) if args.cue_expansion or args.five_level_dialogue else (0, 2, 4)
    requests = REPAIR_REQUEST if args.cue_expansion else SHORT_REQUEST if args.extra_holdout else {
        mood: f"Say this line {delivery}" for mood, delivery in DELIVERY.items()
    }
    prepare(worker, args.out, args.voice_sha256, examples, levels, requests, **caller)


if __name__ == "__main__":
    main()
