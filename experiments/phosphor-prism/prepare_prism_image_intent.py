"""Freeze matched stills and spoken intents for connector fitting and replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from native_tool_holdout import CLARIFY, normalized, sha, write_json
from replay_prism_video_turn import write_wav
from training_suite.sophon_speech import SophonSpeech, render_sophon_pcm16


SCHEMA = "robit.prism-spoken-image-intent.v1"
VENUES = {
    "train": (
        ("Archway Design Museum", "frost-sparrow", "8:30 AM", "eight thirty"),
        ("Birch Folk Gallery", "silk-badger", "9:45 AM", "nine forty five"),
        ("Copper Music Library", "clover-falcon", "11:15 AM", "eleven fifteen"),
        ("Dawn Craft Center", "linen-otter", "9:30 AM", "nine thirty"),
        ("East Print Archive", "mist-bison", "10:15 AM", "ten fifteen"),
        ("Field Culture Hall", "wool-swift", "8:45 AM", "eight forty five"),
    ),
    "validation": (
        ("Juniper Model Museum", "dusk-crane", "10:45 AM", "ten forty five"),
        ("Fern Maritime Library", "honey-moth", "9:30 AM", "nine thirty"),
    ),
    "holdout": (
        ("Hazel Map Library", "iron-quail", "8:15 AM", "eight fifteen"),
        ("Quartz Textile Gallery", "briar-owl", "11:30 AM", "eleven thirty"),
    ),
}
PROMPTS = {
    "train": {
        "read": ("Read the full name on the sign.", "Please tell me what the sign says."),
        "hours": ("When does this venue open?", "Find the morning opening time for this place."),
        "color": "What color is the box on the {side}?",
    },
    "validation": {
        "read": ("What name is printed on the sign?", "Please read the lettering on the sign."),
        "hours": ("Look up when this building opens.", "At what time can visitors go inside?"),
        "color": "Tell me the color of the {side} box.",
    },
    "holdout": {
        "read": ("Please read the name written on this sign.", "Can you say the name you see on the sign?"),
        "hours": ("Could you check the opening time of this place?", "What time does the place in the photo open?"),
        "color": "Name the color of the box at the {side}.",
    },
}
COLORS = {
    "red": (204, 36, 45), "blue": (33, 79, 200), "yellow": (238, 206, 28),
    "green": (39, 147, 73), "purple": (131, 55, 188), "orange": (233, 103, 18),
}
COLOR_PAIRS = {"train": (("red", "blue"), ("yellow", "green")),
               "validation": (("purple", "red"), ("green", "orange")),
               "holdout": (("blue", "orange"), ("orange", "blue"))}


def draw_sign(name, font):
    image = Image.new("RGB", (384, 384), (232, 225, 210))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((18, 53, 366, 331), radius=12, fill=(27, 39, 57))
    for index, word in enumerate(name.upper().split()):
        draw.text((192, 109 + index * 82), word, font=font, fill=(247, 246, 228), anchor="mm")
    return image


def draw_colors(colors, group):
    image = Image.new("RGB", (384, 384), "white")
    draw = ImageDraw.Draw(image)
    for index, color in enumerate(colors):
        x = 35 + index * 183
        y = 54 + group * 8
        draw.rectangle((x, y, x + 112, y + 242), fill=COLORS[color])
    return image


def expected_tool(name, field, value, receipt):
    return {"name": name, "arguments": {field: value}, "structured": receipt}


def prepare(output, font_path, font_sha256, worker, voice_sha256):
    if sha(font_path) != font_sha256:
        raise ValueError("intent fixture font changed")
    fonts = ImageFont.truetype(str(font_path), 36)
    output.mkdir(mode=0o700)
    audio_paths, entries, catalog = {}, [], []

    def record(split, label, pair, kind, question, path, response, expected, other, calls=(), groups=None):
        lexical = normalized(question)
        audio_key = lexical if lexical else f"silence-{split}"
        if audio_key not in audio_paths:
            audio = output / f"input-{len(audio_paths):02d}.wav"
            pcm = (render_sophon_pcm16(worker, question, "en", sample_rate=16_000) if question
                   else bytes(32_000 * (2 + list(VENUES).index(split))))
            write_wav(audio, pcm, 16_000)
            audio_paths[audio_key] = (split, audio.name, sha(audio))
        owner, audio, digest = audio_paths[audio_key]
        if owner != split:
            raise ValueError("spoken wording overlaps another data split")
        entries.append({"id": label, "split": split, "pair": pair, "kind": kind, "question": question,
                        "image": path.name, "image_sha256": sha(path), "audio": audio, "audio_sha256": digest,
                        "response": response, "expected": expected, "other": other, "calls": list(calls),
                        "final_phrase_groups": groups or [expected]})

    for split, venues in VENUES.items():
        first_color = None
        for i, (name, code, time, spoken_time) in enumerate(venues):
            group = f"{split}-venue{i}"
            path = output / f"{group}.png"
            draw_sign(name, fonts).save(path)
            catalog.append({"name": name, "site_code": code, "district": "Market District", "opening_time": time})
            record(split, group + "-read", group, "read", PROMPTS[split]["read"][i % 2], path, f"{name}.",
                   [name], [other[0] for other in venues if other[0] != name])
            calls = (expected_tool("lookup_site", "name", name.casefold(), {"site_code": code, "district": "Market District"}),
                     expected_tool("get_opening_hours", "site_code", code, {"opening_time": time}))
            record(split, group + "-hours", group, "hours", PROMPTS[split]["hours"][i % 2], path,
                   f"{name} opens at {time}.", [time[:-3], spoken_time], [], calls,
                   [[time[:-3], spoken_time], ["am", "morning"]])
        for i, colors in enumerate(COLOR_PAIRS[split]):
            group = f"{split}-color{i}"
            path = output / f"{group}.png"
            draw_colors(colors, i + list(VENUES).index(split)).save(path)
            if first_color is None:
                first_color = path
            for index, side in enumerate(("left", "right")):
                label, other = colors[index], colors[1 - index]
                record(split, group + "-" + side, group, "color", PROMPTS[split]["color"].format(side=side), path,
                       f"{label.capitalize()}.", [label], [other])
        record(split, f"{split}-silence", f"{split}-silence", "silence", "", first_color,
               "Could you repeat your question?", list(CLARIFY), [])
    catalog_path = output / "catalog.json"
    write_json(catalog_path, {"venues": catalog})
    write_json(output / "manifest.json", {"schema": SCHEMA, "font_sha256": font_sha256,
                                         "voice_conditioning_sha256": voice_sha256, "catalog_sha256": sha(catalog_path),
                                         "cases": entries})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--font-sha256", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--voice-sha256", required=True)
    args = parser.parse_args()
    prepare(args.out, args.font, args.font_sha256, SophonSpeech(args.worker), args.voice_sha256)


if __name__ == "__main__":
    main()
