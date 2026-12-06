"""Author grouped synthetic sign clips for paired visual representation fitting."""

from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image, ImageDraw, ImageFont


TRAIN_PLACES = ("ALDER", "BIRCH", "CEDAR", "CLOVER", "ELMWOOD", "GABLE", "HELM", "JUNIPER", "LANCASTER",
                "MERCER", "PARKSIDE", "QUARRY", "ROWAN", "STONE", "SYCAMORE", "WILLOW")
EVAL_PLACES = ("ASHFORD", "DUNES", "FIRBANK", "HIGHFIELD", "OVERLOOK", "VERDANT", "WOODGATE", "WHARF")
TITLES = (("ART", "GALLERY"), ("MUSIC", "HALL"), ("CRAFT", "STUDIO"), ("HISTORY", "CENTER"),
          ("TRADE", "HOUSE"), ("READING", "HALL"), ("SCIENCE", "CENTER"), ("FILM", "ARCHIVE"))
SIZE = 128


def sign_clips(font, *, train):
    rng = np.random.default_rng(37_741 if train else 47_591)
    names = [tuple([place, *title]) for place in (TRAIN_PLACES if train else EVAL_PLACES) for title in TITLES]
    for _ in range(96 if train else 32):
        chosen = [names[i] for i in rng.choice(len(names), size=2, replace=False)]
        clips = []
        for lines in chosen:
            size = int(rng.integers(16, 22))
            foreground = tuple(int(x) for x in rng.integers(223, 256, 3))
            background = tuple(int(x) for x in rng.integers(8, 62, 3))
            if rng.random() < .5:
                foreground, background = background, foreground
            face = ImageFont.truetype(str(font), size=size)
            while max(face.getlength(line) for line in lines) > 112:
                size -= 1
                face = ImageFont.truetype(str(font), size=size)
            x = int(rng.integers(59, 69))
            y = int(rng.integers(36, 44))
            for shift in (-2, 2):
                image = Image.new("RGB", (SIZE, SIZE), (159, 163, 162))
                draw = ImageDraw.Draw(image)
                draw.rounded_rectangle((2, 20 + shift, 125, 104 + shift), radius=5, fill=background)
                for index, line in enumerate(lines):
                    draw.text((x, y + index * 22 + shift), line, font=face, anchor="mm", fill=foreground)
                clips.append(np.asarray(image))
        rgb = np.stack(clips)
        yield rgb, {"venues": [" ".join(lines).lower() for lines in chosen],
                    "frame_sha256": hashlib.sha256(rgb.tobytes()).hexdigest()}
