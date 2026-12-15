"""Register same-speaker controls for laugh timing and clean re-entry into speech."""

from argparse import ArgumentParser
from pathlib import Path
import re

from audit_opening_breath import read_pinned, write_json
from capture_eleven_texture_corpus import register

# A bar marks the insertion point. Removing it must recover the exact control.
DIRECTIONS = {
    "laugh": ("chuckles", "laughs"),
    "breath": ("takes a breath", "gasps"),
    "sigh": ("sighs softly", "sighs"),
    "smile": ("smiling", "delighted"),
    "fear": ("uneasy", "terrified"),
    "anger": ("irritated", "angry"),
    "intimate": ("breathy", "whispers"),
    "relief": ("relieved", "laughs with relief"),
    "sadness": ("wistful", "holding back tears"),
    "teasing": ("playfully", "teasing"),
}
SCRIPTS = {
    "returns": [
        ("hat", "laugh", "Nice hat. |Did you make it yourself?"),
        ("pony", "laugh", "A pony? |We live on the fifth floor."),
        ("fish", "laugh", "That fish, |it stole my sandwich."),
        ("oven", "laugh", "You baked it |before checking the oven?"),
        ("pink", "laugh", "Oh dear. |Please tell me it washes out."),
        ("broom", "laugh", "Fair point. |Try the broom instead."),
        ("milk", "laugh", "I forgot |our cat can open the fridge."),
        ("camera", "laugh", "Of course, |she found the camera first."),
        ("soup", "laugh", "What a mess! |Can you pass me a towel?"),
        ("pilot", "laugh", "Sure. |Now who taught the dog to fly?"),
        ("crown", "laugh", "All right, |show me the tiny crown."),
        ("toast", "laugh", "Wait. |Is that my toast in your pocket?"),
        ("taxi", "laugh", "So, |you took a taxi across the street?"),
        ("piano", "laugh", "No way! |Look who just sat at the piano."),
        ("unicorn", "laugh", "I thought |a unicorn would be taller."),
        ("canoe", "laugh", "Well then, |guess we need a bigger boat."),
        ("trophy", "laugh", "|How did you win without a ticket?"),
        ("snake", "laugh", "|Put that rubber snake away."),
        ("twin", "laugh", "|Even your twin got it wrong."),
        ("goose", "laugh", "|Someone has to tell the goose."),
        ("socks", "laugh", "Those are my lucky socks!|"),
        ("race", "laugh", "So the turtle actually won?|"),
        ("drum", "laugh", "The baby plays better than I do.|"),
        ("echo", "laugh", "I was arguing with my own echo.|"),
    ],
    "contrasts": [
        ("rope", "breath", "Hang on. |Pull the rope tight."),
        ("swim", "breath", "Almost there, |one more length to go."),
        ("lock", "sigh", "Fine. |Bring me the spare key."),
        ("kettle", "sigh", "I know, |but the kettle broke again."),
        ("letter", "smile", "It came! |Open the blue envelope."),
        ("tent", "fear", "Stay still. |Something moved outside."),
        ("desk", "anger", "Enough. |Put my papers back."),
        ("secret", "intimate", "Come closer. |Tell me what you heard."),
        ("safe", "relief", "There you are. |We thought we lost you."),
        ("boat", "sadness", "Each spring, |he painted the boat."),
        ("chess", "teasing", "Your turn. |Think you can beat me?"),
        ("light", "intimate", "Just a moment, |leave the light on."),
    ],
    "extension": [
        ("brakes", "laugh", "Good catch! |Barely missed the cake."),
        ("coins", "laugh", "Heads again? |Check that coin."),
        ("rose", "laugh", "Oh! |Roses for a rabbit?"),
        ("pepper", "breath", "Too spicy. |Get me some milk."),
        ("class", "smile", "Guess what? |We passed."),
        ("bus", "laugh", "|That bus is tiny!"),
    ],
}


def prompts(voices, group, count=None):
    if set(voices) != {"george", "jessica"} or len(set(voices.values())) != 2:
        raise ValueError("Two distinct training voices required")
    scripts = SCRIPTS[group]
    if count is not None and not 1 <= count <= len(scripts):
        raise ValueError("Select complete script families")
    rows = []
    for index, (family, style, line) in enumerate(scripts[:count]):
        left, right = line.split("|")
        text = left + right
        tokens = re.findall(r"[A-Za-z]+", text)
        common = dict(
            family="return-" + family,
            text=text,
            voice=("jessica", "george")[index % 2],
            onsets=[w for w in tokens if tokens.count(w) == 1],
        )
        rows.append(
            {
                **common,
                "id": common["family"] + "-plain",
                "style": "neutral",
                "strength": 0,
            }
        )
        for level, cue in enumerate(DIRECTIONS[style], 1):
            rows.append(
                {
                    **common,
                    "id": common["family"] + f"-{style}-{level}",
                    "style": style,
                    "strength": level / 2,
                    "cue": cue,
                    **({"anchor": right} if right else {"terminal": True}),
                }
            )
    return {"voices": voices, "prompts": rows}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--source-sha256", required=True)
    cli.add_argument("--group", choices=SCRIPTS, required=True)
    cli.add_argument("--count", type=int)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    data = prompts(
        read_pinned(args.source, args.source_sha256)["voices"], args.group, args.count
    )
    registered = register(data, None)
    print(
        len(registered["rows"]),
        sum(r["estimated_characters"] for r in registered["rows"]),
    )
    write_json(args.out, data)
