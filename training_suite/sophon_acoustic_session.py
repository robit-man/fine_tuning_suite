"""Coordinate ordered PCM input, speculative native generation, and barge-in."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Condition, Event, Thread
from time import monotonic_ns
from typing import TYPE_CHECKING, Literal, Protocol
from uuid import uuid4

from training_suite.models.acoustic_input import AUDIO_SAMPLE_RATE
from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.models.qwen4_audio_backplane import QWEN4_REASONING_EFFORTS as TURN_REASONING_LEVELS, TURN_REASONING
from training_suite.sophon_acoustic_protocol import INPUT_FRAME_BYTES
from training_suite.sophon_public_delivery import live_delivery_heard
from training_suite.sophon_runtime import (
    ACOUSTIC_PREVIEW, AcousticPreview, NativeSpeechFailure, NativeSpeechFrame, NativeSpeechSegmentDone,
    NativeToolBudgetExhausted, NativeToolResult,
)

if TYPE_CHECKING:
    from training_suite.training.omni_encoder_bridge import BridgeOutput

NativeOutput = NativeAssistantTurn | NativeToolResult | NativeSpeechFrame | NativeSpeechFailure | NativeSpeechSegmentDone
_LOG = logging.getLogger(__name__)
_INPUT_DIGEST_LOG = logging.getLogger(f"{__name__}.input_digest")
_TURN_TIMING_LOG = logging.getLogger(f"{__name__}.turn_timing")


def prepare_input_pcm_directory(path: Path | None) -> Path | None:
    if path is None:
        return None
    path = path.resolve()
    path.mkdir(mode=0o700, exist_ok=True)
    if not path.is_dir() or path.stat().st_mode & 0o077:
        raise ValueError("the committed PCM trace requires a private output directory")
    return path


@dataclass(frozen=True)
class AcousticCommitGate:
    """Open the output fence and expose whether input committed before cancellation."""

    wait: Callable[[], bool]
    committed: Callable[[], bool]
    trace_decode: Callable[[int, dict], None] | None = None

    def __call__(self) -> bool:
        return self.wait()


class NativeTurnRunner(Protocol):
    def __call__(
        self,
        messages: Sequence[dict],
        *,
        media: BridgeOutput,
        cancelled: Event,
        await_commit: Callable[[], bool],
    ) -> Iterator[NativeOutput]: ...


@dataclass(frozen=True)
class AcousticTurnDone:
    status: Literal["ok", "error"]
    error: str | None = None
    error_code: str | None = None
    disposition: str | None = None
    transcript: str | None = None


@dataclass(frozen=True)
class AcousticTurnCancelled:
    """Stop playback for the envelope's generation and discard any older output."""


@dataclass(frozen=True)
class AcousticTurnEvent:
    generation: int
    event: NativeOutput | AcousticTurnDone | AcousticTurnCancelled


@dataclass
class _Turn:
    generation: int
    messages: Sequence[dict]
    pcm: bytes
    reasoning: str | None = None
    cancelled: Event = field(default_factory=Event)
    committed: bool = False
    observe_transcript: bool = False
    terminal_received: bool = False
    consume_bytes: int | None = None
    preparing: bool = False
    preview: AcousticPreview | None = None


class AcousticTurnSession:
    """One session with caller-supplied speech boundaries and one backplane lane.

    Supply contiguous 20 ms mono PCM16LE frames at 16 kHz. A speech-stop
    snapshots input through the caller's end sequence and starts a private
    draft. Commit consumes only those frames. A new speech-start invalidates
    the old generation and leaves all pending input available for the next
    snapshot, including any pre-roll already received.

    Bind the native runtime or the local MCP wrapper as `run_turn`. Use a
    loaded acoustic connector through `qwen_pcm_embedder` for `embed_pcm`.
    The application supplies speech decisions and acknowledges completed
    playback with `playback_finished`.
    """

    def __init__(
        self,
        run_turn: NativeTurnRunner,
        embed_pcm: Callable[[bytes, Event], BridgeOutput | None],
        *,
        max_input_frames: int = 1_500,
        max_output_events: int = 32,
        trace_input_digests: bool = False,
        trace_turn_timing: bool = False,
        trace_input_pcm_dir: Path | None = None,
    ):
        if not isinstance(max_input_frames, int) or max_input_frames <= 0:
            raise ValueError("input frame capacity must be a positive integer")
        if not isinstance(max_output_events, int) or max_output_events <= 0:
            raise ValueError("output event capacity must be a positive integer")
        self._run_turn = run_turn
        self._embed_pcm = embed_pcm
        self._trace_input_pcm_dir = prepare_input_pcm_directory(trace_input_pcm_dir)
        trace_digests = trace_input_digests or trace_input_pcm_dir is not None
        trace_id = uuid4().hex if trace_digests or trace_turn_timing else None
        self.input_trace_id = trace_id if trace_digests else None
        self.turn_timing_trace_id = trace_id if trace_turn_timing else None
        self._max_input_bytes = max_input_frames * INPUT_FRAME_BYTES
        self._max_output_events = max_output_events
        self._changed = Condition()
        self._pcm = bytearray()
        self._next_seq: int | None = None
        self._generation = 0
        self._active: _Turn | None = None
        self._pending: _Turn | None = None
        self._cancel_notice: AcousticTurnEvent | None = None
        self._output: deque[AcousticTurnEvent] = deque()
        self._closed = False
        self._worker = Thread(target=self._work, name="sophon-native-turn")
        self._worker.start()

    def __enter__(self) -> AcousticTurnSession:
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()

    @property
    def max_input_frames(self) -> int:
        return self._max_input_bytes // INPUT_FRAME_BYTES

    def append_audio(self, seq: int, pcm: bytes, *, rolling: bool = False) -> None:
        if type(seq) is not int or seq < 0 or not isinstance(pcm, bytes) or len(pcm) != INPUT_FRAME_BYTES:
            raise ValueError("audio requires a nonnegative sequence and one 20 ms PCM16LE frame")
        with self._changed:
            self._require_open()
            if self._next_seq is not None and seq != self._next_seq:
                raise ValueError("audio sequence is not contiguous")
            if len(self._pcm) >= self._max_input_bytes:
                if not rolling:
                    raise BufferError("native audio input buffer is full")
                # A staged turn owns an immutable snapshot. Only its remaining
                # prefix in the live ring can be consumed when it commits.
                del self._pcm[:INPUT_FRAME_BYTES]
                turn = self._active
                if turn is not None and not turn.committed:
                    remaining = len(turn.pcm) if turn.consume_bytes is None else turn.consume_bytes
                    turn.consume_bytes = max(0, remaining - INPUT_FRAME_BYTES)
            self._pcm.extend(pcm)
            self._next_seq = seq + 1

    def input_span(self, start_seq: int, through_seq: int) -> bytes:
        """Snapshot the same causal frames as the client's native turn question."""
        with self._changed:
            self._require_open()
            if self._next_seq is None:
                raise ValueError("no buffered input")
            start = self._next_seq - len(self._pcm) // INPUT_FRAME_BYTES
            if not start <= start_seq <= through_seq < self._next_seq:
                raise ValueError("turn assessment is outside the current input span")
            return bytes(self._pcm[(start_seq - start) * INPUT_FRAME_BYTES:
                                   (through_seq + 1 - start) * INPUT_FRAME_BYTES])

    def discard_before(self, seq: int) -> bool:
        """Release caller-discarded frames without changing a staged turn or the wire sequence."""
        with self._changed:
            self._require_open()
            if type(seq) is not int or self._next_seq is None or not 0 <= seq <= self._next_seq:
                return False
            buffered_start = self._next_seq - len(self._pcm) // INPUT_FRAME_BYTES
            if seq <= buffered_start:
                return True
            if self._active is not None and not self._active.committed:
                return False
            del self._pcm[:(seq - buffered_start) * INPUT_FRAME_BYTES]
            return True

    def speech_stopped(self, messages: Sequence[dict], *, through_seq: int, reasoning: str | None = None,
                       preparing: bool = False) -> int:
        """Schedule a private draft for a specific inclusive input boundary.

        `reasoning` selects off, low, high or xhigh thinking for this turn only; None or "auto" keeps the
        profile's level and lets the model decide how long to think within it.
        """
        if reasoning == "auto":
            reasoning = None
        if reasoning is not None and reasoning not in TURN_REASONING_LEVELS:
            raise ValueError("unsupported reasoning level")
        history = deepcopy(messages)
        if not history or history[-1].get("role") != "user":
            raise ValueError("native audio requires a user message")
        with self._changed:
            self._require_open()
            prior = self._active
            if prior is not None and (preparing or not prior.preparing):
                raise RuntimeError("acknowledge playback or signal resumed speech before staging another turn")
            if type(through_seq) is not int or self._next_seq is None:
                raise ValueError("speech-stop must identify a buffered audio frame")
            remaining_frames = self._next_seq - through_seq - 1
            boundary = len(self._pcm) - remaining_frames * INPUT_FRAME_BYTES
            if remaining_frames < 0 or boundary <= 0:
                raise ValueError("speech-stop must identify a buffered audio frame")
            self._generation += 1
            turn = _Turn(self._generation, history, bytes(self._pcm[:boundary]), reasoning)
            if preparing:
                turn.preparing = True
                turn.preview = AcousticPreview(lambda phase: self._trace(turn, phase))
            elif prior is not None:
                # Re-evaluate the complete PCM. Only an exact match can use
                # the held first sentence. The preview never owns a commit.
                prior.cancelled.set()
                turn.preview = prior.preview
                self._trace(prior, "preview_replaced")
            self._active = self._pending = turn
            self._trace(turn, "preview_started" if preparing else "staged")
            self._changed.notify_all()
            return turn.generation

    def speech_stopped_pcm(self, messages: Sequence[dict], pcm: bytes) -> int:
        """Stage an immutable captured utterance without consuming the live input ring.

        Used when an interruption has been captured while another generation is
        active, then explicitly admitted after an acoustic decision.
        """
        history = deepcopy(messages)
        if not history or history[-1].get("role") != "user":
            raise ValueError("native audio requires a user message")
        if (not isinstance(pcm, bytes) or not pcm or len(pcm) % INPUT_FRAME_BYTES
                or len(pcm) > self._max_input_bytes):
            raise ValueError("detached audio must contain complete bounded input frames")
        with self._changed:
            self._require_open()
            if self._active is not None:
                raise RuntimeError("retire the previous turn before staging detached audio")
            self._generation += 1
            turn = _Turn(self._generation, history, pcm, consume_bytes=0)
            self._active = self._pending = turn
            self._trace(turn, "staged")
            self._changed.notify_all()
            return turn.generation

    def commit(self, generation: int, *, observe_transcript: bool = False) -> bool:
        """Release the current draft exactly once and retain later input frames."""
        with self._changed:
            self._require_open()
            turn = self._active
            if type(generation) is not int or turn is None or turn.generation != generation or turn.committed or turn.preparing:
                return False
            pcm_file = self._save_input_pcm(turn) if self._trace_input_pcm_dir is not None else None
            del self._pcm[:len(turn.pcm) if turn.consume_bytes is None else turn.consume_bytes]
            turn.observe_transcript = observe_transcript
            turn.committed = True
            self._trace(turn, "committed")
            self._changed.notify_all()
        from training_suite import live_transcript

        session = self.input_trace_id or self.turn_timing_trace_id or "session"
        audio = live_transcript.save_input(session, generation, turn.pcm, AUDIO_SAMPLE_RATE)
        live_transcript.record("input", session=session, generation=generation,
                               seconds=round(len(turn.pcm) / 2 / AUDIO_SAMPLE_RATE, 2), audio=audio)
        if self.input_trace_id is not None:
            receipt = {"type": "trace.input.committed", "session": self.input_trace_id, "generation": generation,
                       "frames": len(turn.pcm) // INPUT_FRAME_BYTES, "pcm_sha256": hashlib.sha256(turn.pcm).hexdigest()}
            if pcm_file is not None:
                receipt["pcm_file"] = pcm_file
            _INPUT_DIGEST_LOG.info(json.dumps(receipt))
        return True

    def _save_input_pcm(self, turn: _Turn) -> str:
        directory = self._trace_input_pcm_dir
        assert directory is not None and self.input_trace_id is not None
        filename = f"{self.input_trace_id}-{turn.generation}.pcm"
        with NamedTemporaryFile(dir=directory, delete=False) as output:
            partial = Path(output.name)
            try:
                output.write(turn.pcm)
                output.flush()
                partial.replace(directory / filename)
            finally:
                partial.unlink(missing_ok=True)
        return filename

    def speech_started(self) -> int | None:
        """Invalidate the draft or interrupt the committed generation in playback."""
        with self._changed:
            self._require_open()
            turn = self._active
            if turn is None:
                return None
            turn.cancelled.set()
            if turn.preview is not None:
                turn.preview.close()
            self._active = self._pending = None
            self._output.clear()
            self._trace(turn, "interrupted")
            if turn.committed:
                # A newer cancellation fence also invalidates older queued playback.
                self._cancel_notice = AcousticTurnEvent(turn.generation, AcousticTurnCancelled())
            self._changed.notify_all()
            return turn.generation if turn.committed else None

    def is_current(self, generation: int) -> bool:
        """Check a generation before delivering already-dequeued audio to playback."""
        with self._changed:
            turn = self._active
            return type(generation) is int and turn is not None and turn.generation == generation and turn.committed

    def playback_finished(self, generation: int) -> bool:
        """Retire a completed generation after its output has been played or handled."""
        with self._changed:
            turn = self._active
            if type(generation) is not int or turn is None or turn.generation != generation:
                return False
            if not turn.terminal_received:
                return False
            self._active = None
            self._changed.notify_all()
            return True

    def receive(self, timeout: float | None = None) -> AcousticTurnEvent | None:
        """Read committed output or a playback cancellation; return None on timeout or close."""
        with self._changed:
            if not self._changed.wait_for(
                lambda: self._closed or self._cancel_notice is not None or bool(self._output),
                timeout=timeout,
            ):
                return None
            if self._cancel_notice is not None:
                notice, self._cancel_notice = self._cancel_notice, None
                return notice
            if self._output:
                event = self._output.popleft()
                if isinstance(event.event, AcousticTurnDone):
                    assert self._active is not None
                    self._active.terminal_received = True
                self._changed.notify_all()
                return event
            return None

    def close(self) -> None:
        """Cancel the current turn and join the cooperative generation worker."""
        with self._changed:
            self._closed = True
            if self._active is not None:
                self._active.cancelled.set()
                if self._active.preview is not None:
                    self._active.preview.close()
                self._trace(self._active, "connection_closed")
            self._active = self._pending = None
            self._pcm.clear()
            self._output.clear()
            self._cancel_notice = None
            self._changed.notify_all()
        self._worker.join()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("native acoustic session is closed")

    def _trace(self, turn: _Turn, phase: str) -> None:
        if self.turn_timing_trace_id is not None:
            _TURN_TIMING_LOG.info(json.dumps({"type": "trace.turn.timing", "session": self.turn_timing_trace_id,
                                              "generation": turn.generation, "phase": phase,
                                              "monotonic_ns": monotonic_ns()}))

    def _trace_decode(self, turn: _Turn, round_index: int, timing: dict) -> None:
        _TURN_TIMING_LOG.info(json.dumps({"type": "trace.turn.decode", "session": self.turn_timing_trace_id,
                                          "generation": turn.generation, "round": round_index, **timing}))

    def _await_commit(self, turn: _Turn) -> bool:
        with self._changed:
            self._changed.wait_for(lambda: self._active is not turn or turn.committed)
            return self._active is turn

    def _emit(self, turn: _Turn, event: NativeOutput | AcousticTurnDone) -> bool:
        with self._changed:
            if self._active is not turn or not turn.committed:
                return False
            self._changed.wait_for(
                lambda: self._active is not turn or len(self._output) < self._max_output_events,
            )
            if self._active is not turn:
                return False
            self._output.append(AcousticTurnEvent(turn.generation, event))
            if isinstance(event, (NativeAssistantTurn, AcousticTurnDone)):
                from training_suite import live_transcript

                if isinstance(event, NativeAssistantTurn):
                    live_transcript.record("reply", generation=turn.generation, text=event.text,
                                           tool_calls=[call.name for call in event.calls], disposition=event.disposition)
                else:
                    live_transcript.record("done", generation=turn.generation, status=event.status,
                                           error=event.error, error_code=event.error_code, disposition=event.disposition)
            self._changed.notify_all()
            return True

    def _work(self) -> None:
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                turn, self._pending = self._pending, None
            assert turn is not None
            token = ACOUSTIC_PREVIEW.set((turn.preview, turn.preparing))
            try:
                self._generate(turn)
            finally:
                ACOUSTIC_PREVIEW.reset(token)
                if not turn.preparing and turn.preview is not None:
                    turn.preview.close()

    def _generate(self, turn: _Turn) -> None:
        media = None

        def observed_transcript():
            if turn.observe_transcript and media is not None:
                return live_delivery_heard(media)[:4096]
            return None

        def release_reply() -> bool:
            if turn.preparing:
                return False
            self._trace(turn, "reply_ready")
            return self._await_commit(turn)

        def trace_decode(round_index, timing):
            self._trace_decode(turn, round_index, timing)

        try:
            if turn.cancelled.is_set():
                return
            self._trace(turn, "encode_start")
            media = self._embed_pcm(turn.pcm, turn.cancelled)
            self._trace(turn, "encode_end")
            if turn.cancelled.is_set():
                return
            if media is None:
                raise ValueError("acoustic embedder returned no audio for the input span")
            self._trace(turn, "model_start")
            observed = set()
            gate = AcousticCommitGate(release_reply, lambda: turn.committed,
                                      trace_decode if self.turn_timing_trace_id is not None else None)
            selected = TURN_REASONING.set(turn.reasoning)
            try:
                if not self._generate_events(turn, media, gate, observed):
                    return
            finally:
                TURN_REASONING.reset(selected)
        except Exception as exc:
            if turn.preparing:
                self._trace(turn, "preview_error")
                return
            if self._await_commit(turn):
                self._trace(turn, "worker_error")
                if isinstance(exc, NativeToolBudgetExhausted):
                    code = "tool_budget_exhausted"
                    _LOG.warning("Native acoustic generation %d reached its tool budget", turn.generation)
                else:
                    code = "generation_failed"
                    _LOG.exception("Native acoustic generation %d failed", turn.generation)
                self._emit(turn, AcousticTurnDone("error", str(exc), code, transcript=observed_transcript()))
            return
        if not turn.preparing and self._await_commit(turn):
            self._trace(turn, "worker_done")
            self._emit(turn, AcousticTurnDone("ok", disposition="ignored" if "ignored" in observed else None,
                                             transcript=observed_transcript()))

    def _generate_events(self, turn: _Turn, media, gate, observed: set) -> bool:
        """Emit the turn's events; return False when the client stopped accepting them."""
        events = self._run_turn(turn.messages, media=media, cancelled=turn.cancelled, await_commit=gate)
        # A generator can own a worker or an open speech stream. A plain
        # iterator has no resources to close when the turn is superseded.
        stream = closing(events) if callable(getattr(events, "close", None)) else nullcontext(events)
        with stream:
            for event in events:
                if isinstance(event, NativeAssistantTurn) and event.disposition == "ignored":
                    observed.add("ignored")
                if self.turn_timing_trace_id is not None:
                    if isinstance(event, NativeAssistantTurn) and "first_reply" not in observed:
                        self._trace(turn, "first_reply")
                        observed.add("first_reply")
                    if (isinstance(event, NativeAssistantTurn) and event.text
                            and "first_public_text" not in observed):
                        self._trace(turn, "first_public_text")
                        observed.add("first_public_text")
                    if isinstance(event, NativeSpeechFrame) and "first_nonzero_pcm" not in observed and any(event.pcm):
                        self._trace(turn, "first_nonzero_pcm")
                        observed.add("first_nonzero_pcm")
                if not self._emit(turn, event):
                    return False
        return True
