"""Keep successive chunks of one native speech stream in causal order."""

from threading import current_thread


def fence_terminal_drains(engine):
    """Install one terminal chunk per stream per pass and return the original method."""
    native_take = engine.Render.take

    def take(render, last, count):
        on_scheduler = last and current_thread() is render.C.th
        tick = render.C._tick if on_scheduler else None
        if on_scheduler and getattr(render, "_last_causal_drain_tick", None) == tick:
            return None
        chunk = native_take(render, last, count)
        if on_scheduler and chunk is not None:
            render._last_causal_drain_tick = tick
        return chunk

    engine.Render.take = take
    return native_take
