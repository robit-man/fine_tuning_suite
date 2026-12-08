"""Record the frame and renderer sequences of each experimental Talker session."""

from hashlib import sha256
import json
from time import monotonic


def attach_talker_trace(upstream, torch, output):
    native_render = upstream.Render
    native_decode = upstream.e2b_all
    native_finish = upstream.Session._finish

    class RecordedRender(native_render):
        def __init__(self, core, language):
            super().__init__(core, language)
            self.windows = []
            self.v2.decoder_batches = []

        def ad_apply(self, features, plan):
            self.windows.append(list(plan))
            return super().ad_apply(features, plan)

    def decode(backend, requests):
        for stream, _ in requests:
            stream.decoder_batches.append(len(requests))
        return native_decode(backend, requests)

    def finish(session):
        try:
            if not session.finished:
                frame_count = len(session.frames)
                frame_hash = None
                if frame_count:
                    frames = torch.stack(session.frames).contiguous().view(torch.uint8).cpu()
                    frame_hash = sha256(frames.numpy().tobytes()).hexdigest()
                renderer = getattr(session, "R", None)
                row = {"finished_at": monotonic(), "created_at": session.stats["t0"],
                       "text_sha256": sha256(session.text.encode()).hexdigest(),
                       "frames": frame_count, "frames_sha256": frame_hash,
                       "cancelled": bool(session.cancelled),
                       "guard_applied": bool(getattr(session, "stop_guard_applied", False)),
                       "adapter_windows": renderer.windows if renderer else [],
                       "decoder_batches": renderer.v2.decoder_batches if renderer else []}
                with output.open("a", encoding="utf-8") as journal:
                    print(json.dumps(row, allow_nan=False), file=journal)
        finally:
            native_finish(session)

    upstream.Render = RecordedRender
    upstream.e2b_all = decode
    upstream.Session._finish = finish
