"""Capture the released Talker graph's advance and stop heads at its native frame clock."""


class AdvanceTrace:
    def __init__(self, engine, torch, classes):
        if engine.B != 1:
            raise ValueError("advance tracing requires exactly one Talker slot")
        self.engine = engine
        self.torch = torch
        self.logits = torch.empty(classes, device=engine.pos.device, dtype=torch.float32)
        self.stop_logit = torch.empty(1, device=engine.pos.device, dtype=torch.float32)
        # Write into fixed storage because forward hooks run at CUDA graph
        # capture, while the writes themselves must recur at graph replay.
        self.hooks = (
            engine.m.adv.register_forward_hook(self._save_advance),
            engine.m.stop.register_forward_hook(self._save_stop),
        )

    def _save_advance(self, _module, _inputs, output):
        self.logits.copy_(output[0])

    def _save_stop(self, _module, _inputs, output):
        self.stop_logit.copy_(output[0])

    def step(self):
        engine = self.engine
        pre = self.torch.stack((engine.pos, engine.cur, engine.stall, engine.n, engine.cf))[:, 0]
        engine.step()
        post = self.torch.stack((engine.cur, engine.stall, engine.cf, engine.done))[:, 0]
        combined = self.torch.cat((pre, post, self.stop_logit, self.logits)).tolist()
        position, cursor, dwell, limit, progress, next_cursor, next_dwell, next_progress, done, stop = combined[:10]
        return {"frame": int(position), "cursor": int(cursor), "dwell": int(dwell), "limit": int(limit),
                "progress": progress, "next_cursor": int(next_cursor), "next_dwell": int(next_dwell),
                "next_progress": next_progress, "emitted": not done, "stop_logit": stop,
                "advance_logits": combined[10:]}

    def close(self):
        for hook in self.hooks:
            hook.remove()


def restore_first_lexical_position(engine, frame, *, skip_only):
    """Diagnostically rebase the native reading cursor at a verified breath handoff.

    The caller must verify a compiled leading breath at position zero and a
    lexical token at position one. This runs after the original graph emitted
    the last breath frame. It leaves audio feedback and attention caches alone.
    """
    if engine.B != 1:
        raise ValueError("breath progress comparison requires one Talker slot")
    if not frame["emitted"] or frame["cursor"] != 0 or frame["next_cursor"] == 0 or frame["limit"] <= 2:
        return False
    if frame["next_cursor"] == 1 and (skip_only or frame["next_progress"] == 1):
        return False
    engine.cur[0] = 1
    engine.cf[0] = 1
    engine.lastc[0] = 1
    engine.stall[0] = 0
    if frame["next_cursor"] == frame["limit"] - 1:
        engine.tend[0] = 10 ** 9  # Upstream sentinel before reaching the terminal token.
    return True
