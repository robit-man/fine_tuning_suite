"""Time estimates from progress samples: a smoothed rate, never a guess presented as a measurement."""

from __future__ import annotations

from math import expm1, log
import time


class Rate:
    """Exponentially weighted units-per-second from (time, done) samples."""

    def __init__(self, half_life: float = 300.0):
        self.half_life = half_life
        self.last: tuple[float, float] | None = None
        self.per_second: float | None = None
        self.sample_weight = 0.
        self.first: tuple[float, float] | None = None
        self.live = 0  # increments seen as they happened (a backfilled jump on attach carries no timing)

    def add(self, done: float, now: float | None = None) -> None:
        now = time.time() if now is None else now
        if self.first is None:
            self.first = (now, done)
        if self.last is not None and done > self.last[1] and now > self.last[0]:
            self.live += 1
            elapsed = now - self.last[0]
            sample = (done - self.last[1]) / elapsed
            weight = -expm1(-log(2) * elapsed / self.half_life)
            retained = self.sample_weight * (1 - weight)
            self.sample_weight = retained + weight
            self.per_second = (retained * (self.per_second or 0.) + weight * sample) / self.sample_weight
        if self.last is None or done != self.last[1]:
            self.last = (now, done)

    def overall(self) -> float | None:
        if self.first is None or self.last is None or self.last[0] <= self.first[0]:
            return None
        return (self.last[1] - self.first[1]) / (self.last[0] - self.first[0]) or None

    def eta_seconds(self, done: float, total: float | None) -> float | None:
        """Seconds until done reaches total, blending the recent and the whole-run rate; None when unknown."""
        if total is None or done >= total:
            return 0.0 if total is not None else None
        if self.live < 2:
            return None  # too few timed increments to say; callers fall back to a planned estimate
        rates = [r for r in (self.per_second, self.overall()) if r]
        if not rates:
            return None
        return (total - done) / (sum(rates) / len(rates))
