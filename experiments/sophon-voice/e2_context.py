"""Experimental bounded lookahead for eager Sophon E2, before the vocoder."""


class CommittedContext:
    """Mixin for the original eager Stream. Recompute speculative frames on the next call."""

    _visible_width = 0

    def _est(self, x, mask, mu, t, spks, cond, amask):
        if self._visible_width:
            # Earlier blocks retain their original attention masks. The speculative
            # suffix belongs to this solve only, including its left-context limit.
            n = self._visible_width
            amask = amask.clone()
            amask[:, :, -n:, :] = amask[:, :, -n : -n + 1, :].clone()
            amask[:, :, -n:, -n:] = True
        return super()._est(x, mask, mu, t, spks, cond, amask)

    def push_block(self, features, *, final):
        """Consume a full block with optional right context, or a partial final block."""
        length = features.shape[-1]
        if not 0 < length < 2 * self.ch or (length < self.ch and not final) or (final and length > self.ch):
            raise ValueError("Invalid block length or final marker")
        if getattr(self, "use_graph", True):
            raise ValueError("The overlap experiment requires eager E2")
        if getattr(self, "_closed", False):
            raise ValueError("Cannot append frames to a completed utterance")
        if length <= self.ch:
            mel = self.gen(features)
            self._closed = final
            return mel
        # Stock noise wraps on block boundaries. Reject an overlap across the
        # wrap until the two segments can be generated with the same noise IDs.
        period = self.noise.shape[-1] - self.P - self.ch
        if period <= 0 or (self.n * self.ch + getattr(self, "noff", 0)) % period + self.ch >= period:
            raise ValueError("Speculative frames would cross the stock E2 noise wrap")
        self._visible_width = length
        try:
            mel = self.gen(features)
        finally:
            self._visible_width = 0
        states, mu = self.chunks[-1]
        self.chunks[-1] = ([x[..., : self.ch].contiguous() for x in states], mu[..., : self.ch].contiguous())
        return mel[..., : self.ch].contiguous()


def render_blocks(stream, conditioning, right):
    """Feed only the frames currently visible to the decoder. No padding at EOS."""
    if not 0 <= right < stream.ch or conditioning.shape[-1] == 0:
        raise ValueError("Invalid right context or empty conditioning")
    for start in range(0, conditioning.shape[-1], stream.ch):
        final = start + stream.ch >= conditioning.shape[-1]
        yield stream.push_block(conditioning[..., start : start + stream.ch + right], final=final)
