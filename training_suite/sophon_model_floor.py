"""The same four-way acoustic decision on each target model's own native trunk."""

from __future__ import annotations

from collections.abc import Mapping
import math
from time import monotonic

from training_suite.sophon_original_turn import LABELS, LETTERS, original_question


def question(previous_reply=""):
    """Use the trained audio-first template, including the last delivered reply."""
    text, order = original_question("", 0)
    prompt = text.removeprefix("The user said: \n\n")
    said = " ".join(previous_reply.split())[-300:]
    return (f'The assistant had just said: "{said}"\n\n' if said else "") + prompt, order


def probabilities(scores, order):
    if not scores:
        raise ValueError("native turn query returned no option logits")
    highest = max(scores.values())
    if not math.isfinite(highest):
        raise ValueError("nonfinite native floor logits")
    weights = [math.exp(scores.get(letter, -math.inf) - highest) for letter in LETTERS]
    total = sum(weights)
    if not total or not math.isfinite(total):
        raise ValueError("native floor probabilities are undefined")
    return {LABELS[index]: weight / total for index, weight in zip(order, weights)}


def checked_distribution(value):
    if (not isinstance(value, Mapping) or set(value) != set(LABELS)
            or any(type(p) not in (float, int) or not 0 <= p <= 1 for p in value.values())
            or not math.isclose(sum(value.values()), 1.0, abs_tol=1e-5)):
        raise ValueError("invalid native turn probabilities")
    return value


class NativeTurnSchedule:
    # One private first-sentence prediction per uninterrupted voiced segment.
    # The native floor schedule independently decides when a turn may commit.
    preview_ms = 1000
    checkpoints = (200, 350, 500, 800, 1300, 2000)
    thresholds = (.95, .85, .7, .5, .35, .25)
    threshold = thresholds[0]

    def threshold_at(self, silence_ms):
        return next((value for delay, value in reversed(tuple(zip(self.checkpoints, self.thresholds)))
                     if silence_ms >= delay), self.threshold)


class ModelTurnPolicy(NativeTurnSchedule):
    def __init__(self, infer):
        self.infer = infer

    def __call__(self, pcm, *, previous_reply=""):
        return checked_distribution(self.infer(pcm, previous_reply=previous_reply))

    def warmup(self, log):
        for attempt in range(1, 4):
            started = monotonic()
            self(bytes(32000))
            log(event="duplex_turn_warmup", attempt=attempt, elapsed_s=monotonic() - started)


class RemoteTurnPolicy(NativeTurnSchedule):
    """Ask Prism about an existing input span over the authenticated audio session."""

    def __init__(self):
        self.pending = None
        self.outgoing = None

    def submit(self, start_seq, through_seq, previous_reply, finish):
        if self.pending is not None:
            raise RuntimeError("a native turn assessment is already active")
        self.pending = (through_seq, finish)
        self.outgoing = dict(before_seq=start_seq, through_seq=through_seq, previous_reply=previous_reply[-300:])

    def take_request(self):
        request, self.outgoing = self.outgoing, None
        return request

    def receive(self, event):
        if self.pending is None or self.pending[0] != event.get("through_seq"):
            raise ValueError("unmatched native turn decision")
        _, finish = self.pending
        self.pending = None
        try:
            result = checked_distribution(event.get("probabilities"))
        except ValueError:
            result = None
        finish(result)
