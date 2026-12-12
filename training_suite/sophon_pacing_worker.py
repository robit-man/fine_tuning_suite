"""Apply and trace the frozen boundary-duration model in the pinned Talker worker."""

import ast
from hashlib import sha256
import json
from time import monotonic

from training_suite.sophon_segment_pacing import (
    STOCK_GAP_S, SegmentPacing, boundary_features, context_offset, segment_boundary,
)


SAMPLE_RATE = 24000


def load_pacing_fit(path, expected_sha256):
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected_sha256:
        raise ValueError("Segment pacing fit SHA-256 changed")
    fit = json.loads(content)
    if (fit["selected_on_training_folds"] != "context" or not fit["passed_target_gate"]
            or fit.get("evaluation_only")):
        raise ValueError("Expected the fitted contextual boundary-duration model")
    return fit["parameters"]


def paced_session(base, weights):
    class PacedSession(base):
        def __init__(self, lang, voice, emit):
            super().__init__(lang, voice, self._record_pcm)
            self._send_pcm = emit
            self._samples = 0
            self._boundaries = {}
            self.pacing = None
            self.stats["segment_gaps"] = []

        def _record_pcm(self, frame):
            self._samples += len(frame) // 2
            self._send_pcm(frame)

        def _route(self):
            pending = self.cur is not None and not self.cur.final
            super()._route()
            if pending and self.cur.final:
                index = self.stats["n_sent"]
                self._boundaries[index] = segment_boundary(self.cur_text)

        def _emit_after_gap(self, frame):
            if self._gap_done:
                return super()._emit_after_gap(frame)
            index = self.stats["n_sent"] - 1
            kind, words = self._boundaries.pop(index, (None, None))
            samples = round(STOCK_GAP_S * SAMPLE_RATE)
            self.stats["segment_gaps"].append({
                "index": index, "kind": kind, "words": words, "start_sample": self._samples,
                "style": self.pacing.style if self.pacing else None,
                "strength": self.pacing.strength if self.pacing else 0,
                "emitted_at": monotonic(),
            })
            gap = self.stats["segment_gaps"][-1]
            if kind is None or self.pacing is None or self.pacing.strength == 0:
                gap["samples"] = samples
                return super()._emit_after_gap(frame)
            features = boundary_features(self.pacing.style, kind, words, index)
            seconds = STOCK_GAP_S + self.pacing.strength * context_offset(features, weights)
            samples = max(0, round(seconds * SAMPLE_RATE))
            gap["samples"] = samples
            self._gap_done = True
            if samples:
                self.emit(bytes(2 * samples))
            self.emit(frame)

    return PacedSession


async def accept_pacing(ws, session, message):
    if "segment_pacing" not in message:
        return True
    try:
        config = message["segment_pacing"]
        if not hasattr(session, "pacing") or session.lang != "en":
            raise ValueError("Segment pacing requires English with the native segment router enabled")
        if not isinstance(config, dict) or set(config) != {"style", "strength"}:
            raise ValueError("Segment pacing requires style and strength")
        session.pacing = SegmentPacing(**config)
    except ValueError as exc:
        await ws.send_json({"type": "segment_pacing.error", "detail": str(exc)})
        return False
    await ws.send_json({"type": "segment_pacing.ready", "style": session.pacing.style,
                        "strength": session.pacing.strength})
    return True


def run_worker(path, weights):
    """Insert an opt-in handler after the original session construction."""
    source = ast.parse(path.read_text(), filename=str(path))
    session = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "MultiSession")
    source.body.insert(source.body.index(session) + 1, ast.parse("MultiSession = bind_pacing(MultiSession)").body[0])
    route = next(node for node in source.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "ws_tts")
    (start,) = [node for node in ast.walk(route) if isinstance(node, ast.If)
                and ast.unparse(node.test) == "j['type'] == 'start' and sess is None"]
    assignment = start.body[0]
    if not isinstance(assignment, ast.Assign) or ast.unparse(assignment.targets[0]) != "sess":
        raise ValueError("Unexpected original Talker session construction")
    start.body[1:1] = ast.parse(
        "if not await accept_pacing(ws, sess, j):\n    sess = None\n    break\n"
    ).body
    exec(compile(ast.fix_missing_locations(source), str(path), "exec"), {
        "__file__": str(path), "__name__": "__main__",
        "bind_pacing": lambda base: paced_session(base, weights), "accept_pacing": accept_pacing,
    })
