"""An opt-in input for microphones with a sample-synchronized playback reference."""

from hashlib import sha256
import json
from math import log

from training_suite.sophon_vad import _INPUT_SAMPLES, _VAD_FRAME_MS, _VAD_SAMPLES


def pcm16_bytes(audio):
    import numpy as np

    return np.rint(audio * 32768).clip(-32768, 32767).astype("<i2").tobytes()


def caller_normalization(frames, peak=0.0):
    """Apply the fitted detector's causal per-frame level envelope."""
    import numpy as np

    energy = np.mean(frames ** 2, axis=1)
    envelope = []
    for power in energy:
        peak = max(power, 0.9 * peak)
        envelope.append(peak)
    gain = np.clip(0.04 / np.sqrt(np.maximum(envelope, 1e-8)), 1, 24)
    return gain, energy, peak


def caller_features(raw, normalized, energy, echo, gain):
    import numpy as np

    odds = [np.log(np.clip(p, 1e-5, 1) / np.clip(1 - p, 1e-5, 1)) for p in (raw, normalized)]
    return np.column_stack((*odds, np.log10(energy + 1e-9), np.log10(echo + 1e-9), np.log(gain)))


class PlaybackAwareInput:
    def __init__(self, path, expected_sha256, stock_detector):
        import numpy as np

        data = path.read_bytes()
        if sha256(data).hexdigest() != expected_sha256:
            raise ValueError("The synchronized echo profile failed its SHA-256 check")
        plan = json.loads(data)
        schema = plan["schema"]
        if type(schema) is not int or schema not in (1, 2):
            raise ValueError("Unsupported synchronized echo profile schema")
        route = plan["capture"]
        self.device = route["alsa_device"]
        self.sink = route["playback_sink"]
        self.channels = route["channels"]
        self.reference = route["reference_channel"]
        microphones = route["microphone_channels"] if schema == 2 else [route["microphone_channel"]]
        if (
            route["sample_rate_hz"] != 16000
            or not isinstance(self.device, str) or not self.device.startswith("hw:")
            or not isinstance(self.sink, str) or not self.sink
            or type(self.channels) is not int or not 2 <= self.channels <= 32
            or not isinstance(microphones, list) or len(microphones) != schema
            or any(type(index) is not int or not 0 <= index < self.channels for index in (*microphones, self.reference))
            or len({*microphones, self.reference}) != len(microphones) + 1
        ):
            raise ValueError("The profile requires distinct microphone and playback channels on one 16 kHz hardware stream")
        self.microphone = microphones[0]
        self._microphones = microphones

        impulse_arrays = plan["echo_filters"] if schema == 2 else [plan["echo_filter"]]
        self._impulses = tuple(np.asarray(impulse, dtype=np.float64) for impulse in impulse_arrays)
        if len(self._impulses) != schema or any(
            impulse.ndim != 1 or not 1 <= len(impulse) <= 1024 or not np.isfinite(impulse).all()
            for impulse in self._impulses
        ):
            raise ValueError("Each microphone requires between 1 and 1024 finite causal taps")
        onset = plan["onset"]
        fitted = onset["fit"]
        center, scale, coefficient = (np.asarray(fitted[key], dtype=np.float64) for key in ("center", "scale", "coef"))
        intercept = np.asarray(fitted["intercept"], dtype=np.float64)
        feature_count = 10 if schema == 2 else 16
        if any(value.shape != (feature_count,) or not np.isfinite(value).all() for value in (center, scale, coefficient)):
            raise ValueError(f"The playback-aware detector requires {feature_count} finite features")
        if (scale <= 0).any() or intercept.shape != () or not np.isfinite(intercept):
            raise ValueError("The playback-aware detector has an invalid feature scale or intercept")
        threshold = onset["threshold"]
        self._floor = plan["playback_floor"] if schema == 1 else plan.get("playback_floor")
        if (not 0 < threshold < 1 or (self._floor is None and schema == 1)
                or (self._floor is not None and not 0 <= self._floor < 1)):
            raise ValueError("The playback-aware threshold or playback floor is outside its valid range")
        hold_ms = plan.get("playback_hold_ms", 0)
        if type(hold_ms) is not int or hold_ms < 0 or (hold_ms and (schema != 2 or self._floor is None)):
            raise ValueError("A playback hold requires a two-channel profile with a measured playback floor")
        self._hold_frames = (hold_ms + _VAD_FRAME_MS - 1) // _VAD_FRAME_MS
        self._hold_remaining = 0
        self._last_pair_selected = False
        self._pair_turn = False
        self._scaled_coefficient = coefficient / scale
        self._intercept = float(intercept) - center @ self._scaled_coefficient
        self._threshold = log(threshold / (1 - threshold))
        self._stock = stock_detector
        self._caller_streams = None
        if schema == 2:
            self._caller_streams = ((stock_detector, stock_detector.fork()), (stock_detector.fork(), stock_detector.fork()))
            self._caller_peaks = [0.0, 0.0]
        else:
            self._window = np.hanning(_VAD_SAMPLES)
            frequencies = np.fft.rfftfreq(_VAD_SAMPLES, 1 / 16000)
            bands = (100, 350, 800, 1600, 3200, 7600)
            self._bands = [np.flatnonzero((frequencies >= low) & (frequencies < high)) for low, high in zip(bands, bands[1:])]
        self._filter_tail = np.zeros(max(len(impulse) for impulse in self._impulses) - 1)
        self._residual = np.empty((0, schema))
        self._estimated_echo = np.empty((0, schema))
        self._playback_peak = np.empty(0)
        self._pending_pcm = None
        self._speech_active = False
        self._continuation = None
        self._continuation_pcm = b""
        continuation = plan.get("continuation")
        if continuation is not None:
            if schema != 1 or continuation != "webrtc-mode-2":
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
        self._pair_turn = bool(active and self._last_pair_selected)

    def filter(self, packet):
        """Produce the next mono input frame and retain its synchronized evidence for scoring."""
        import numpy as np

        if self._pending_pcm is not None or len(packet) != self.frame_bytes:
            raise ValueError("Expected one synchronized hardware frame after scoring the previous frame")
        audio = np.frombuffer(packet, dtype="<i2").reshape(_INPUT_SAMPLES, self.channels)
        playback = audio[:, self.reference].astype(np.float64) / 32768
        history = np.concatenate((self._filter_tail, playback))
        estimate = np.column_stack([
            np.convolve(history[-(_INPUT_SAMPLES + len(impulse) - 1):], impulse, mode="valid")
            for impulse in self._impulses
        ])
        self._filter_tail = history[_INPUT_SAMPLES:].copy()
        residual = audio[:, self._microphones] / 32768 - estimate
        self._residual = np.concatenate((self._residual, residual))
        self._estimated_echo = np.concatenate((self._estimated_echo, estimate))
        if self._floor is not None:
            peak = np.maximum(np.abs(playback), np.max(np.abs(estimate), axis=1))
            self._playback_peak = np.concatenate((self._playback_peak, peak))
        self._pending_pcm = pcm16_bytes(residual[:, 0])
        return self._pending_pcm

    def _paired_scores(self, stop):
        import numpy as np

        if not stop:
            return []
        features = []
        raw_scores = []
        for channel, (raw_stream, scaled_stream) in enumerate(self._caller_streams):
            residual = self._residual[:stop, channel].reshape(-1, _VAD_SAMPLES)
            echo = self._estimated_echo[:stop, channel].reshape(-1, _VAD_SAMPLES)
            gain, energy, self._caller_peaks[channel] = caller_normalization(residual, self._caller_peaks[channel])
            raw = np.asarray(raw_stream(pcm16_bytes(residual)))
            scaled = np.asarray(scaled_stream(pcm16_bytes(residual * gain[:, None])))
            if raw.shape != energy.shape or scaled.shape != energy.shape:
                raise ValueError("Both raw and normalized detectors must share the microphone frame clock")
            raw_scores.append(raw)
            features.append(caller_features(raw, scaled, energy, np.mean(echo ** 2, axis=1), gain))
        logits = np.column_stack(features) @ self._scaled_coefficient + self._intercept
        learned = (logits >= self._threshold).astype(float)
        if self._floor is not None:
            active = self._playback_peak[:stop].reshape(-1, _VAD_SAMPLES).max(axis=1) > self._floor
            if self._hold_frames:
                for index, playing in enumerate(active):
                    if playing:
                        self._hold_remaining = self._hold_frames
                    # Playback can stop as soon as a caller interrupts. Keep that turn on the same detector.
                    self._last_pair_selected = bool(playing or self._hold_remaining or self._pair_turn)
                    active[index] = self._last_pair_selected
                    if not playing and self._hold_remaining:
                        self._hold_remaining -= 1
            learned = np.where(active, learned, raw_scores[0])
        return learned.tolist()

    def _spectral_scores(self, pcm, count):
        import numpy as np

        probabilities = list(self._stock(pcm))
        if len(probabilities) != count:
            raise ValueError("The stock and playback-aware speech detectors must share the PCM clock")
        for number in range(count):
            samples = slice(number * _VAD_SAMPLES, (number + 1) * _VAD_SAMPLES)
            if self._playback_peak[samples].max() > self._floor:
                residual, estimate = self._residual[samples, 0], self._estimated_echo[samples, 0]
                residual_power = np.abs(np.fft.rfft(residual * self._window)) ** 2
                echo_power = np.abs(np.fft.rfft(estimate * self._window)) ** 2
                residual_bands = np.array([np.log10(residual_power[band].mean() + 1e-8) for band in self._bands])
                echo_bands = np.array([np.log10(echo_power[band].mean() + 1e-8) for band in self._bands])
                energy = np.log10((residual ** 2).mean() + 1e-12)
                features = np.concatenate(([energy], residual_bands, echo_bands, residual_bands - echo_bands))
                probabilities[number] = float(features @ self._scaled_coefficient + self._intercept >= self._threshold)
        return probabilities

    def __call__(self, pcm):
        if pcm != self._pending_pcm or self._pending_pcm is None:
            raise ValueError("The speech detector must receive the matching echo-filtered frame")
        self._pending_pcm = None
        count = len(self._residual) // _VAD_SAMPLES
        stop = count * _VAD_SAMPLES
        if self._caller_streams is None:
            probabilities = self._spectral_scores(pcm, count)
        else:
            probabilities = self._paired_scores(stop)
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
