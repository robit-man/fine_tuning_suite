"""Register matched English training requests without sending them to the provider."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

from audit_opening_breath import digest, read_pinned
from capture_eleven_texture_corpus import register
from package_eleven_word_boundaries import encode

# Keep controls separate from perceived affect. Each direction has two new scripts.
CUES = (
    ("reassurance", "gently reassuring", "deeply reassuring"),
    ("breath-to-speech", "takes a small breath", "takes a deep breath"),
    ("anger", "contained anger", "angry"),
    ("whisper", "half whisper", "whispers"),
    ("sultry", "softly, teasing", "softly, intimately"),
    ("breathiness", "slightly breathy", "very breathy"),
    ("hesitation-to-speech", "hesitates briefly", "hesitates"),
    ("laughter-to-speech", "chuckles", "laughs"),
    ("sadness", "wistful", "quiet grief"),
    ("happiness", "pleased", "delighted"),
    ("surprise", "surprised", "startled"),
    ("curiosity", "curious", "intensely curious"),
    ("fear", "uneasy", "frightened"),
    ("sigh-to-speech", "sighs quietly", "sighs deeply"),
    ("fear-to-relief", "a little relieved", "deeply relieved"),
    ("surprise-to-warmth", "warmly surprised", "overjoyed"),
)
# Each internal anchor comes after a different kind of transition.
LINES = (
    ("tide", "The tide is turning. We still have time.", "We", "tide", "time"),
    ("ridge", "Beyond the ridge, snow fell across the valley.", "snow", "ridge", "valley"),
    ("tickets", "I found a pass, two tickets, and a brass key.", "two", "pass", "brass"),
    ("shadows", "Those long shadows belong to the trees outside.", "belong", "shadows", "trees"),
    ("dance", "The band's back. Shall we have one more dance?", "Shall", "back", "dance"),
    ("porcelain", "When the cup slipped, nobody made a sound.", "nobody", "cup", "sound"),
    ("directions", "Try the stairs, the garden path, or the alley.", "the garden", "stairs", "alley"),
    ("giraffe", "Your little drawing looks just like a giraffe.", "looks", "drawing", "giraffe"),
    ("cedar", "He planted that cedar. It was barely a twig.", "It", "cedar", "twig"),
    ("orchard", "After three dry summers, the orchard finally bloomed.", "the orchard", "dry", "bloomed"),
    ("pockets", "In my pocket were a shell, a feather, and a pearl.", "a feather", "shell", "pearl"),
    ("tracks", "Which of those tracks leads back to the river?", "leads", "tracks", "river"),
    ("latch", "Did you hear that? The latch just moved.", "The", "hear", "latch"),
    ("ferry", "By the time we arrived, the last ferry had gone.", "the last", "arrived", "gone"),
    ("rescue", "We checked the loft, the cellar, and the shed.", "the cellar", "loft", "shed"),
    ("portrait", "That old portrait shows my sister on her bike.", "shows", "portrait", "bike"),
)


def prompts(original):
    voices = original["voices"]
    if set(voices) != {"george", "jessica"} or len(set(voices.values())) != 2:
        raise ValueError("Expected the two registered training voices")
    prior = {p["text"].casefold() for p in original["prompts"]}
    families = {p["family"] for p in original["prompts"]}
    scripts = []
    for i, (family, text, anchor, left, right) in enumerate(LINES):
        if text.casefold() in prior or family in families:
            raise ValueError("Script or family overlaps an earlier training request")
        common = {
            "family": family,
            "text": text,
            "voice": ("george", "jessica")[i % 2],
            "onsets": [left, anchor.split()[-1], right],
        }
        scripts.append({**common, "id": family + "-plain", "style": "neutral", "strength": 0})
        for offset in (0, 5):
            style, soft, strong = CUES[(i + offset) % len(CUES)]
            for level, cue in enumerate((soft, strong), 1):
                scripts.append(
                    {
                        **common,
                        "id": f"{family}-{style}-{level}",
                        "cue": cue,
                        "style": style,
                        "strength": level / 2,
                        **({"anchor": anchor} if offset else {}),
                    }
                )
    return {"voices": voices, "prompts": scripts}


def validate(rows):
    groups = Counter((r["speaker"], r["script_family"]) for r in rows)
    counts = Counter(
        (r["requested_style"], r["requested_strength"], r["speaker"], r["cue_character_index"] == 0)
        for r in rows
        if r["requested_cue"] is not None
    )
    plain = [r for r in rows if r["requested_cue"] is None]
    settings = {
        (style, strength, voice, initial)
        for style, _, _ in CUES
        for strength in (0.5, 1)
        for voice in ("george", "jessica")
        for initial in (False, True)
    }
    if (
        len(rows) != 160
        or len(groups) != 32
        or set(groups.values()) != {5}
        or len(plain) != 32
        or set(counts) != settings
        or set(counts.values()) != {1}
        or len({(r["speaker"], r["payload"]["text"]) for r in rows}) != len(rows)
    ):
        raise ValueError("Incomplete or duplicated contrasts")
    for voice, family in groups:
        group = [r for r in rows if (r["speaker"], r["script_family"]) == (voice, family)]
        if (
            len({r["text"] for r in group}) != 1
            or sum(r["requested_cue"] is None for r in group) != 1
            or len({r["requested_style"] for r in group}) != 3
        ):
            raise ValueError("Contrasts need a matched original")
    return {
        "requests": len(rows),
        "plain": len(plain),
        "directions": len(CUES),
        "families": len(LINES),
        "estimated_characters": sum(r["estimated_characters"] for r in rows),
        "recordings_generated": 0,
    }


def plan(args):
    spec = prompts(read_pinned(args.original, args.original_sha256))
    data = encode(spec)
    requests = register(spec, sha256(data).hexdigest())
    summary = validate(requests["rows"])
    args.out.mkdir(mode=0o700)
    (args.out / "prompts.json").write_bytes(data)
    (args.out / "request-plan.json").write_bytes(encode(requests))
    summary.update(
        original_sha256=args.original_sha256,
        plan_sha256=digest(args.out / "request-plan.json"),
        prompts_sha256=requests["prompt_sha256"],
        code_sha256=digest(Path(__file__)),
    )
    (args.out / "summary.json").write_bytes(encode(summary))
    print(encode(summary).decode(), end="")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--original", type=Path, required=True)
    cli.add_argument("--original-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    plan(cli.parse_args())
