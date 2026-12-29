"""Voice boundaries for the native acoustic stream using the pinned Sophon Silero model."""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


_INPUT_SAMPLES = 320
_VAD_SAMPLES = 512
_VAD_FRAME_MS = 32
_ACTIVITY_WINDOW_FRAMES = (10, 30, 60)
_SOPHON_VAD_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"


class SileroSpeechProbability:
    """Use Sophon's 16 kHz model ABI with request-local state and 64 samples of context."""

    def __init__(self, model: Path, *, expected_sha256: str = _SOPHON_VAD_SHA256) -> None:
        import numpy as np
        import onnxruntime as ort

        with model.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected_sha256:
            raise ValueError("Sophon Silero checkpoint SHA-256 differs from the configured identity")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        if self._session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("the Silero detector requires the configured CPU provider")
        self._sample_rate = np.array(16_000, dtype=np.int64)
        self._initialize_stream()

    def _initialize_stream(self) -> None:
        import numpy as np

        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(64, dtype=np.float32)
        self._remaining = np.empty(0, dtype=np.float32)

    def fork(self) -> SileroSpeechProbability:
        """Start an independent recurrent stream on the same verified inference session."""
        stream = SileroSpeechProbability.__new__(SileroSpeechProbability)
        stream._session = self._session
        stream._sample_rate = self._sample_rate
        stream._initialize_stream()
        return stream

    def reset(self) -> None:
        """Clear the stream state while retaining the loaded inference session."""
        self._state.fill(0)
        self._context.fill(0)
        self._remaining = self._remaining[:0].copy()

    def __call__(self, pcm: bytes) -> list[float]:
        import numpy as np

        wave = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32_768
        audio = np.concatenate((self._remaining, wave))
        count = audio.size // _VAD_SAMPLES
        self._remaining = audio[count * _VAD_SAMPLES:].copy()
        probabilities = []
        for frame in audio[:count * _VAD_SAMPLES].reshape(count, _VAD_SAMPLES):
            model_input = np.concatenate((self._context, frame))[None, :]
            probability, self._state = self._session.run(None, {
                "input": model_input, "state": self._state, "sr": self._sample_rate,
            })
            self._context = frame[-64:].copy()
            probabilities.append(float(probability[0, 0]))
        return probabilities


@dataclass(frozen=True)
class SpeechBoundary:
    kind: Literal["speech_started", "speech_resumed", "preview", "draft", "commit", "interruption_pending", "backchannel"]
    detected_at_seq: int
    through_seq: int | None = None


class SophonVoiceBoundaries:
    """Identify a private draft before the final speech end using fixed hysteresis.

    The caller owns the input and playback queues. It may stage a generation on
    a draft event, may commit it on a commit event, and cancels the draft when
    speech resumes. The model never authorizes a tool action.
    """

    def __init__(
        self, probabilities: Callable[[bytes], Sequence[float]] | None, *,
        start_ms: int = 256, draft_silence_ms: int = 192, commit_silence_ms: int = 512,
        hold_decision: Callable[[tuple[float, ...]], bool] | None = None, hold_silence_ms: int = 1280,
        on_speech_state: Callable[[bool], None] | None = None, min_draft_speech_ms: int = 0,
        learned_turn_gate=None,
    ) -> None:
        if (type(start_ms) is not int or start_ms <= 0 or type(draft_silence_ms) is not int
                or type(commit_silence_ms) is not int or not 0 < draft_silence_ms < commit_silence_ms):
            raise ValueError("invalid speech-start, draft, or commit durations")
        if hold_decision is not None and (type(hold_silence_ms) is not int or hold_silence_ms <= commit_silence_ms):
            raise ValueError("the adaptive hold must extend the normal commit delay")
        self._probabilities = probabilities
        self._native_activity = None
        self._last_activity = 0.0
        if probabilities is None and learned_turn_gate is None:
            raise ValueError("Native duplex timing requires a learned turn gate")
        self._frame_ms = 20 if probabilities is None else _VAD_FRAME_MS
        self._frame_samples = _INPUT_SAMPLES if probabilities is None else _VAD_SAMPLES
        self._noise = 0.003
        self.preroll_frames = 30 if probabilities is None else 24
        self._turn_gate = learned_turn_gate
        self._playback_active = False
        self.interruption_pending = False
        if type(min_draft_speech_ms) is not int or min_draft_speech_ms < 0:
            raise ValueError("minimum draft speech must be a nonnegative duration")
        self._start_ms = start_ms
        self._min_draft_speech_ms = min_draft_speech_ms
        self._utterance_voiced_ms = 0
        self._draft_ms = draft_silence_ms
        self._commit_ms = commit_silence_ms
        self._turn_commit_ms = commit_silence_ms
        self._hold_decision = hold_decision
        self._on_speech_state = on_speech_state
        self._hold_ms = hold_silence_ms
        self._activity = deque(maxlen=_ACTIVITY_WINDOW_FRAMES[-1]) if hold_decision is not None else None
        self._voiced_activity = None
        self._next_seq = 0
        self._scored_samples = 0
        self._voiced_ms = self._silence_ms = 0
        self._speaking = False
        self._draft_boundary = None
        self._preview_ms = getattr(getattr(learned_turn_gate, "scorer", None), "preview_ms", None)
        self._next_preview_ms = self._preview_ms
        self._preview_active = False
        self._last_speech_sample = None

    @classmethod
    def native_timing(cls, learned_turn_gate, *, on_speech_state=None, speech_activity=None):
        """Use the native 20 ms capture clock with an optional streaming speech detector."""
        detector = cls(None, start_ms=100, draft_silence_ms=50, min_draft_speech_ms=300,
                       learned_turn_gate=learned_turn_gate, on_speech_state=on_speech_state)
        detector._native_activity = speech_activity
        return detector

    @property
    def remote_turn_policy(self):
        scorer = getattr(self._turn_gate, "scorer", None)
        return scorer if callable(getattr(scorer, "take_request", None)) else None

    def set_playback_active(self, active):
        self._playback_active = active and self._probabilities is None and callable(
            getattr(self._turn_gate, "backchannel", None))

    def record_playback(self, text):
        """Only delivered speech supplies context for the original turn question."""
        if self._probabilities is None and text:
            self._turn_gate.previous_reply = text[-300:]

    def _energy(self, pcm):
        import numpy as np

        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        rms = float(np.sqrt(np.mean(samples * samples)))
        active = rms > max(0.012, self._noise * 3.5)
        if not active and not self._speaking:
            self._noise = 0.98 * self._noise + 0.02 * min(rms, 0.05)
        return [float(active)]

    def _native_observation(self, pcm):
        if self._native_activity is None:
            return self._energy(pcm)
        # Silero consumes 32 ms windows. Hold the last available observation
        # between windows without delaying or changing the native PCM clock.
        for probability in self._native_activity(pcm):
            if not 0 <= probability <= 1:
                raise ValueError("speech probability outside the model range")
            self._last_activity = probability
        return [self._last_activity]

    @property
    def has_pending_speech(self) -> bool:
        return self._speaking or self._voiced_ms > 0

    def feed(self, seq: int, pcm: bytes) -> list[SpeechBoundary]:
        """Accept one ordered 20 ms PCM16LE frame and return boundary events."""
        if type(seq) is not int or seq != self._next_seq or not isinstance(pcm, bytes) or len(pcm) != 2 * _INPUT_SAMPLES:
            raise ValueError("expected one contiguous 16 kHz mono PCM16LE frame")
        events = []
        if self._turn_gate is not None:
            self._turn_gate.append(seq, pcm)
        self._next_seq += 1
        observations = self._native_observation(pcm) if self._probabilities is None else self._probabilities(pcm)
        for probability in observations:
            self._scored_samples += self._frame_samples
            if not 0 <= probability <= 1 or self._scored_samples > self._next_seq * _INPUT_SAMPLES:
                raise ValueError("Silero output lies outside the received acoustic frames")
            if self._activity is not None:
                self._activity.append(probability >= 0.6)
            if probability >= 0.6:
                if self._turn_gate is not None and self._speaking and self._silence_ms:
                    self._turn_gate.resume()
                self._voiced_ms += self._frame_ms
                self._silence_ms = 0
                self._last_speech_sample = self._scored_samples
                if self._activity is not None and len(self._activity) == self._activity.maxlen:
                    audio_prefix = tuple(self._activity)
                    self._voiced_activity = tuple(sum(audio_prefix[-size:]) / size for size in _ACTIVITY_WINDOW_FRAMES)
                if self._speaking:
                    self._utterance_voiced_ms += self._frame_ms
                if not self._speaking and self._voiced_ms >= self._start_ms:
                    self._speaking = True
                    self._next_preview_ms = self._preview_ms
                    self._preview_active = False
                    self._utterance_voiced_ms = self._voiced_ms
                    if self._turn_gate is not None:
                        self._turn_gate.begin(seq)
                    if self._on_speech_state is not None:
                        self._on_speech_state(True)
                    self.interruption_pending = self._playback_active
                    events.append(SpeechBoundary("interruption_pending" if self.interruption_pending else "speech_started", seq))
                elif self._draft_boundary is not None:
                    self._draft_boundary = None
                    self._preview_active = False
                    events.append(SpeechBoundary("speech_resumed", seq))
                if self.interruption_pending and self._utterance_voiced_ms >= 1500:
                    self.interruption_pending = False
                    events.append(SpeechBoundary("speech_started", seq))
                if self._speaking and self._turn_gate is not None:
                    self._turn_gate.observe(seq, 0, self._utterance_voiced_ms)
                    if (self._next_preview_ms and not self.interruption_pending and not self._preview_active
                            and self._utterance_voiced_ms >= self._next_preview_ms):
                        # A short pause may revise a draft. It must not reset
                        # the budget for extra prefill on every voiced frame.
                        self._next_preview_ms = self._utterance_voiced_ms + self._preview_ms
                        self._preview_active = True
                        events.append(SpeechBoundary("preview", seq, seq))
            elif probability < 0.35 or not self._speaking:
                self._voiced_ms = 0
                if not self._speaking:
                    continue
                self._silence_ms += self._frame_ms
                if self.interruption_pending:
                    # Preserve the active reply through a brief interruption.
                    # Only a current acoustic decision may resume playback.
                    last_speech = (self._last_speech_sample - 1) // _INPUT_SAMPLES
                    self._turn_gate.observe(seq, self._silence_ms, self._utterance_voiced_ms)
                    if self._turn_gate.backchannel(last_speech):
                        self.interruption_pending = self._speaking = False
                        self._silence_ms = self._utterance_voiced_ms = 0
                        if self._on_speech_state is not None:
                            self._on_speech_state(False)
                        events.append(SpeechBoundary("backchannel", seq, last_speech))
                        continue
                    if not self._turn_gate.ready(last_speech) and self._silence_ms < 2000:
                        continue
                    self.interruption_pending = False
                    events.append(SpeechBoundary("speech_started", seq))
                if (self._draft_boundary is None and self._silence_ms >= self._draft_ms
                        and (self._utterance_voiced_ms >= self._min_draft_speech_ms
                             or self._silence_ms >= self._commit_ms)):
                    self._turn_commit_ms = self._commit_ms
                    if self._hold_decision is not None and (
                        self._voiced_activity is None or self._hold_decision(self._voiced_activity)
                    ):
                        self._turn_commit_ms = self._hold_ms
                    self._draft_boundary = (self._last_speech_sample - 1) // _INPUT_SAMPLES
                    events.append(SpeechBoundary("draft", seq, self._draft_boundary))
                if self._turn_gate is None:
                    commit = self._silence_ms >= self._turn_commit_ms
                else:
                    self._turn_gate.observe(seq, self._silence_ms, self._utterance_voiced_ms)
                    # A learned endpoint may release a speculative draft early,
                    # but missing/slow decisions cannot strand a silent turn.
                    last_speech = (self._last_speech_sample - 1) // _INPUT_SAMPLES
                    commit = ((self._silence_ms >= 200 and self._turn_gate.ready(last_speech))
                              or self._silence_ms >= max(self._turn_commit_ms, 2000))
                if commit and self._draft_boundary is not None:
                    events.append(SpeechBoundary("commit", seq, self._draft_boundary))
                    self._speaking = False
                    if self._on_speech_state is not None:
                        self._on_speech_state(False)
                    self._draft_boundary = None
                    self._silence_ms = 0
        return events
