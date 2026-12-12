"""Request and evaluate the learned English Talker boundary duration."""

from dataclasses import dataclass
from math import isfinite, log1p
import re


STOCK_GAP_S = .12
STYLES = ("confused", "enunciated", "happy", "laughing", "sad", "whisper")
ENGLISH_WORD = re.compile(r"[a-z]+(?:'[a-z]+)*")


@dataclass(frozen=True)
class SegmentPacing:
    style: str
    strength: float = 1.

    def __post_init__(self):
        if self.style not in STYLES:
            raise ValueError("Unknown English segment pacing style")
        if type(self.strength) not in (int, float) or not isfinite(self.strength) or not 0 <= self.strength <= 1.5:
            raise ValueError("Segment pacing strength must be between 0 and 1.5")


def segment_boundary(text):
    suffix = text.rstrip()[-1:]
    kind = {"?": "question", "!": "exclamation", ".": "sentence"}.get(suffix, "clause")
    return kind, len(ENGLISH_WORD.findall(text.lower().replace("’", "'")))


def boundary_features(style, kind, word_count, index):
    return {"style": style, "boundary_kind": kind, "prior_segment_words": log1p(word_count),
            "boundary_index": log1p(index)}


def context_offset(features, weights):
    total = weights["intercept"]
    for key, coefficient in zip(weights["features"], weights["coefficients"], strict=True):
        name, sep, value = key.partition("=")
        feature = float(features.get(name) == value) if sep else float(features.get(name, 0.))
        total += feature * coefficient
    return max(-STOCK_GAP_S, total)
