"""Continuous, formant-preserving pitch teacher and streaming component.

R3 is operated as one state per native waveform, with its reported startup
padding and delay. This experimental component uses original Sophon PCM and
never applies a separate transform at decoder packet boundaries.
"""
import ctypes
from contextlib import AbstractContextManager

import numpy as np

RATE = 24000
HOP = 480
FLOAT = ctypes.POINTER(ctypes.c_float)


class ContinuousNativePitch(AbstractContextManager):
    def __init__(self, initial_semitones, library="librubberband.so.2"):
        if not np.isfinite(initial_semitones):
            raise ValueError("Pitch must be finite")
        self.library = ctypes.CDLL(library)

        def bind(name, arguments, result=None):
            fn = getattr(self.library, "rubberband_" + name)
            fn.argtypes = arguments
            fn.restype = result
            return fn

        state = ctypes.c_void_p
        count = ctypes.c_uint
        self._new = bind("new", [count, count, ctypes.c_int, ctypes.c_double, ctypes.c_double], state)
        self._delete = bind("delete", [state])
        self._engine = bind("get_engine_version", [state], ctypes.c_int)
        self._max_block = bind("set_max_process_size", [state, count])
        self._pad = bind("get_preferred_start_pad", [state], count)
        self._delay = bind("get_start_delay", [state], count)
        self._scale = bind("set_pitch_scale", [state, ctypes.c_double])
        self._process = bind("process", [state, ctypes.POINTER(FLOAT), count, ctypes.c_int])
        self._available = bind("available", [state], ctypes.c_int)
        self._retrieve = bind("retrieve", [state, ctypes.POINTER(FLOAT), count], count)
        # EngineFiner, FormantPreserved, PitchHighConsistency, ProcessRealTime.
        self.state = self._new(RATE, 1, 0x25000001, 1., float(np.exp2(initial_semitones / 12.)))
        if not self.state:
            raise RuntimeError("Could not create the continuous native pitch processor")
        if self._engine(self.state) != 3:
            self.close()
            raise RuntimeError("The continuous pitch processor requires the verified R3 engine")
        self._max_block(self.state, HOP)
        self.padding = int(self._pad(self.state))
        self.delay = int(self._delay(self.state))
        self._discard = self.delay
        self.finished = False
        self.input_samples = self.output_samples = 0
        self.first_output_after_samples = None
        self._initial = []
        for start in range(0, self.padding, HOP):
            block = np.zeros(min(HOP, self.padding - start), np.float32)
            self._initial.append(self._feed(block, False))

    def close(self):
        if self.state:
            self._delete(self.state)
            self.state = None

    def __exit__(self, *exception):
        self.close()

    @staticmethod
    def _channels(block):
        return (FLOAT * 1)(block.ctypes.data_as(FLOAT))

    def _feed(self, block, final):
        self._process(self.state, self._channels(block), len(block), int(final))
        pieces = []
        while (count := self._available(self.state)) > 0:
            output = np.empty(count, np.float32)
            retrieved = self._retrieve(self.state, self._channels(output), count)
            if not retrieved:
                raise RuntimeError("Pitch engine advertised unavailable audio")
            output = output[:retrieved]
            discard = min(self._discard, len(output))
            self._discard -= discard
            pieces.append(output[discard:])
        return np.concatenate(pieces) if pieces else np.empty(0, np.float32)

    def push(self, block, semitones, *, final=False):
        if self.finished or self.state is None:
            raise RuntimeError("Pitch stream was already closed")
        block = np.ascontiguousarray(block, dtype=np.float32)
        if block.ndim != 1 or len(block) > HOP or not np.isfinite(block).all() or not np.isfinite(semitones):
            raise ValueError("Expected at most one finite native PCM frame and signed pitch")
        self._scale(self.state, float(np.exp2(semitones / 12.)))
        self.input_samples += len(block)
        output = self._feed(block, final)
        if self._initial:
            output = np.concatenate([*self._initial, output])
            self._initial.clear()
        if len(output) and self.first_output_after_samples is None:
            self.first_output_after_samples = self.input_samples
        self.output_samples += len(output)
        if final:
            if self._available(self.state) != -1:
                raise RuntimeError("Final continuous waveform did not finish")
            self.finished = True
        return output


def continuous_pitch(waveform, commands):
    """Preserve the uninterrupted output, including the actual final flush."""
    if waveform.ndim != 1 or not len(waveform) or len(commands) != (len(waveform) + HOP - 1) // HOP:
        raise ValueError("Use one signed command for each complete or final partial native frame")
    if not np.isfinite(waveform).all() or not np.isfinite(commands).all():
        raise ValueError("Native pitch input must be finite")
    if not commands.any():
        return waveform.copy(), {"bypass": True, "input_samples": len(waveform), "output_samples": len(waveform),
                                 "first_output_after_samples": 0}
    with ContinuousNativePitch(commands[0]) as stream:
        outputs = []
        for index, command in enumerate(commands):
            block = waveform[index * HOP:(index + 1) * HOP]
            outputs.append(stream.push(block, command, final=index + 1 == len(commands)))
        return np.concatenate(outputs), {
            "bypass": False, "input_samples": stream.input_samples, "output_samples": stream.output_samples,
            "startup_padding_samples": stream.padding, "startup_delay_samples": stream.delay,
            "first_output_after_samples": stream.first_output_after_samples,
        }
