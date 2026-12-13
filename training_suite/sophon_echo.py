"""An opt-in input for microphones with a sample-synchronized playback reference."""

from hashlib import sha256
import json
from math import log

from training_suite.sophon_vad import _INPUT_SAMPLES, _VAD_SAMPLES


class PlaybackAwareInput:
    def __init__(self, path, expected_sha256, stock_detector):
        import numpy as np

        data = path.read_bytes()
        if sha256(data).hexdigest() != expected_sha256:
            raise ValueError("The synchronized echo profile failed its SHA-256 check")
        plan = json.loads(data)
        route = plan["capture"]
        self.device = route["alsa_device"]
        self.sink = route["playback_sink"]
        self.channels = route["channels"]
        self.microphone = route["microphone_channel"]
        self.reference = route["reference_channel"]
        if (
            plan["schema"] != 1 or route["sample_rate_hz"] != 16000
            or not isinstance(self.device, str) or not self.device.startswith("hw:")
            or not isinstance(self.sink, str) or not self.sink
            or type(self.channels) is not int or not 2 <= self.channels <= 32
            or any(type(index) is not int or not 0 <= index < self.channels for index in (self.microphone, self.reference))
            or self.microphone == self.reference
        ):
            raise ValueError("The profile requires distinct microphone and playback channels on one 16 kHz hardware stream")

        self._impulse = np.asarray(plan["echo_filter"], dtype=np.float64)
        if self._impulse.ndim != 1 or not 1 <= len(self._impulse) <= 1024 or not np.isfinite(self._impulse).all():
            raise ValueError("The echo filter must have between 1 and 1024 finite causal taps")
        onset = plan["onset"]
        fitted = onset["fit"]
        center, scale, coefficient = (np.asarray(fitted[key], dtype=np.float64) for key in ("center", "scale", "coef"))
        intercept = np.asarray(fitted["intercept"], dtype=np.float64)
        if any(value.shape != (16,) or not np.isfinite(value).all() for value in (center, scale, coefficient)):
            raise ValueError("The playback-aware detector requires sixteen finite spectral features")
        if (scale <= 0).any() or intercept.shape != () or not np.isfinite(intercept):
            raise ValueError("The playback-aware detector has an invalid feature scale or intercept")
        threshold = onset["threshold"]
        self._floor = plan["playback_floor"]
        if not 0 < threshold < 1 or not 0 <= self._floor < 1:
            raise ValueError("The playback-aware threshold or playback floor is outside its valid range")
        self._scaled_coefficient = coefficient / scale
        self._intercept = float(intercept) - center @ self._scaled_coefficient
        self._threshold = log(threshold / (1 - threshold))
        self._stock = stock_detector
        self._window = np.hanning(_VAD_SAMPLES)
        frequencies = np.fft.rfftfreq(_VAD_SAMPLES, 1 / 16000)
        bands = (100, 350, 800, 1600, 3200, 7600)
        self._bands = [np.flatnonzero((frequencies >= lower) & (frequencies < upper)) for lower, upper in zip(bands, bands[1:])]
        self._filter_tail = np.zeros(len(self._impulse) - 1)
        self._residual = np.empty(0)
        self._estimated_echo = np.empty(0)
        self._playback_peak = np.empty(0)
        self._pending_pcm = None
        self._speech_active = False
        self._continuation = None
        self._continuation_pcm = b""
        continuation = plan.get("continuation")
        if continuation is not None:
            if continuation != "webrtc-mode-2":
                raise ValueError("Unknown playback-aware continuation detector")
            try:
                import webrtcvad
            except ImportError as error:
                raise ValueError("Install webrtcvad-wheels to use supplemental speech continuation") from error
            self._continuation = webrtcvad.Vad(2)

    @property
    def frame_bytes(self):
        return 2 * _INPUT_SAMPLES * self.channels

    def set_speech_active(self, active):
        self._speech_active = active

    def filter(self, packet):
        """Produce the next mono input frame and retain its synchronized evidence for scoring."""
        import numpy as np

        if self._pending_pcm is not None or len(packet) != self.frame_bytes:
            raise ValueError("Expected one synchronized hardware frame after scoring the previous frame")
        audio = np.frombuffer(packet, dtype="<i2").reshape(_INPUT_SAMPLES, self.channels)
        playback = audio[:, self.reference].astype(np.float64) / 32768
        history = np.concatenate((self._filter_tail, playback))
        estimate = np.convolve(history, self._impulse, mode="valid")
        self._filter_tail = history[_INPUT_SAMPLES:].copy()
        residual = audio[:, self.microphone] / 32768 - estimate
        self._residual = np.concatenate((self._residual, residual))
        self._estimated_echo = np.concatenate((self._estimated_echo, estimate))
        peak = np.maximum(np.abs(playback), np.abs(estimate))
        self._playback_peak = np.concatenate((self._playback_peak, peak))
        self._pending_pcm = np.rint(residual * 32768).clip(-32768, 32767).astype("<i2").tobytes()
        return self._pending_pcm

    def __call__(self, pcm):
        import numpy as np

        if pcm != self._pending_pcm or self._pending_pcm is None:
            raise ValueError("The speech detector must receive the matching echo-filtered frame")
        self._pending_pcm = None
        probabilities = list(self._stock(pcm))
        count = len(self._residual) // _VAD_SAMPLES
        if len(probabilities) != count:
            raise ValueError("The stock and playback-aware speech detectors must share the PCM clock")
        stop = count * _VAD_SAMPLES
        for number in range(count):
            samples = slice(number * _VAD_SAMPLES, (number + 1) * _VAD_SAMPLES)
            if self._playback_peak[samples].max() > self._floor:
                residual, estimate = self._residual[samples], self._estimated_echo[samples]
                residual_power = np.abs(np.fft.rfft(residual * self._window)) ** 2
                echo_power = np.abs(np.fft.rfft(estimate * self._window)) ** 2
                residual_bands = np.array([np.log10(residual_power[band].mean() + 1e-8) for band in self._bands])
                echo_bands = np.array([np.log10(echo_power[band].mean() + 1e-8) for band in self._bands])
                energy = np.log10((residual ** 2).mean() + 1e-12)
                features = np.concatenate(([energy], residual_bands, echo_bands, residual_bands - echo_bands))
                probabilities[number] = float(features @ self._scaled_coefficient + self._intercept >= self._threshold)

        self._residual = self._residual[stop:].copy()
        self._estimated_echo = self._estimated_echo[stop:].copy()
        self._playback_peak = self._playback_peak[stop:].copy()
        if self._continuation is not None:
            self._continuation_pcm += pcm
            for number in range(count):
                start = number * _VAD_SAMPLES * 2
                # WebRTC takes 30 ms blocks. Keep the end clock of the native 32 ms frame.
                speech = self._continuation.is_speech(self._continuation_pcm[start + 64:start + 1024], 16000)
                if self._speech_active and speech:
                    probabilities[number] = 1.0
            self._continuation_pcm = self._continuation_pcm[stop * 2:]
        return probabilities
