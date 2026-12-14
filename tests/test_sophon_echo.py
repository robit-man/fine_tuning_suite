import asyncio
from hashlib import sha256
import json
import sys
from types import SimpleNamespace

import pytest

from training_suite.sophon_echo import PlaybackAwareInput

np = pytest.importorskip("numpy")


def profile(tmp_path):
    file = tmp_path / "echo.json"
    manifest = {
        "schema": 1,
        "capture": {"alsa_device": "hw:USB", "playback_sink": "usb-speaker", "sample_rate_hz": 16000,
                    "channels": 2, "microphone_channel": 0, "reference_channel": 1},
        "echo_filter": [0.25, 0.5],
        "onset": {"threshold": 0.5, "fit": {"center": [0] * 16, "scale": [1] * 16,
                                         "coef": [0] * 16, "intercept": -2}},
        "playback_floor": 0,
    }
    file.write_text(json.dumps(manifest))
    return file, sha256(file.read_bytes()).hexdigest()


def test_filter_keeps_the_reference_clock_through_native_chunks(tmp_path):
    path, checksum = profile(tmp_path)
    buffered = 0

    def stock(frame):
        nonlocal buffered
        count, buffered = divmod(buffered + len(frame) // 2, 512)
        return [0.9] * count

    processor = PlaybackAwareInput(path, checksum, stock)
    reference = np.zeros(4 * 320, dtype="<i2")
    reference[:320] = 400
    near = np.arange(len(reference), dtype="<i2")
    echo = np.convolve(reference, [0.25, 0.5], mode="full")[:len(near)]
    interleaved = np.column_stack((near + echo, reference)).astype("<i2")
    outputs, scores = [], []
    for start in range(0, len(near), 320):
        output = processor.filter(interleaved[start:start + 320].tobytes())
        outputs.append(output)
        scores.extend(processor(output))
    assert b"".join(outputs) == near.tobytes()
    assert scores == [0.0, 0.9]


def test_filter_checks_profile_identity_and_frame_order(tmp_path):
    path, checksum = profile(tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        PlaybackAwareInput(path, "0" * 64, lambda _: [])
    processor = PlaybackAwareInput(path, checksum, lambda _: [])
    output = processor.filter(bytes(processor.frame_bytes))
    with pytest.raises(ValueError, match="previous frame"):
        processor.filter(bytes(processor.frame_bytes))
    with pytest.raises(ValueError, match="matching"):
        processor(bytes(len(output) - 1))
    assert processor(output) == []


@pytest.mark.parametrize(("playback_floor", "hold_ms", "expected"), [
    (None, 0, [1.0, 1.0, 0.0]),
    (1 / 32768, 0, [1.0, 0.1, 0.1]),
    (1 / 32768, 32, [1.0, 1.0, 0.1]),
])
def test_paired_profile_scores_both_channels_and_sends_only_primary_residual(tmp_path, playback_floor, hold_ms, expected):
    path, _ = profile(tmp_path)
    manifest = json.loads(path.read_text())
    manifest["schema"] = 2
    manifest["capture"].update(channels=3, reference_channel=2, microphone_channels=[0, 1])
    impulses = ([0.25, 0.5], [0.125, 0.5, 0.25])
    manifest["echo_filters"] = impulses
    manifest["onset"]["fit"] = {"center": [0] * 10, "scale": [1] * 10,
                               "coef": [0] * 5 + [1] + [0] * 4, "intercept": 0}
    if playback_floor is None:
        manifest.pop("playback_floor")
    else:
        manifest["playback_floor"] = playback_floor
    manifest["playback_hold_ms"] = hold_ms
    path.write_text(json.dumps(manifest))

    class Detector:
        def fork(self):
            return Detector()

        def __call__(self, pcm):
            signal = np.frombuffer(pcm, dtype="<i2").reshape(-1, 512)
            return np.where(np.max(signal, axis=1) >= 1000, 0.9, 0.1).tolist()

    processor = PlaybackAwareInput(path, sha256(path.read_bytes()).hexdigest(), Detector())
    reference = np.zeros(6 * 320, dtype="<i2")
    reference[:128] = 400
    primary = (np.arange(len(reference)) % 1000).astype("<i2")
    secondary = np.full_like(reference, 1600)
    secondary[1024:] = 0
    microphones = [near + np.convolve(reference, taps)[:len(reference)]
                   for near, taps in zip((primary, secondary), impulses, strict=True)]
    recorded = np.column_stack((*microphones, reference)).astype("<i2")
    outputs, scores = [], []
    for start in range(0, len(reference), 320):
        output = processor.filter(recorded[start:start + 320].tobytes())
        outputs.append(output)
        scores.extend(processor(output))
    assert b"".join(outputs) == primary.tobytes()
    assert scores == expected


def test_supplemental_continuation_cannot_start_an_idle_turn(tmp_path, monkeypatch):
    path, _ = profile(tmp_path)
    manifest = json.loads(path.read_text())
    manifest["continuation"] = "webrtc-mode-2"
    path.write_text(json.dumps(manifest))
    fake = SimpleNamespace(is_speech=lambda packet, rate: len(packet) == 960 and rate == 16000)
    monkeypatch.setitem(sys.modules, "webrtcvad", SimpleNamespace(Vad=lambda mode: fake))
    pending = 0

    def stock(pcm):
        nonlocal pending
        count, pending = divmod(pending + len(pcm) // 2, 512)
        return [0.0] * count

    processor = PlaybackAwareInput(path, sha256(path.read_bytes()).hexdigest(), stock)
    packet = bytes(processor.frame_bytes)
    assert processor(processor.filter(packet)) == []
    assert processor(processor.filter(packet)) == [0.0]
    processor.set_speech_active(True)
    assert processor(processor.filter(packet)) == []
    assert processor(processor.filter(packet)) == [1.0]
    processor.set_speech_active(False)
    assert processor(processor.filter(packet)) == [0.0]


def test_native_client_uses_the_registered_capture_and_speaker(tmp_path, monkeypatch):
    from training_suite import sophon_live_client

    path, checksum = profile(tmp_path)
    captured = []
    events = []

    class Recorder:
        def __init__(self):
            self.stdout = self

        async def readexactly(self, count):
            captured.append(count)
            return bytes(count)

    async def spawn(*args, **kwargs):
        captured.append(args)
        return Recorder()

    async def stop(_process):
        captured.append("stopped")

    async def native(url, frames, boundaries, player, report, log, **settings):
        frame = await anext(frames)
        assert frame == bytes(640)
        assert boundaries.feed(0, frame) == []

    monkeypatch.setattr(sophon_live_client, "SileroSpeechProbability", lambda _: lambda _frame: [])
    monkeypatch.setattr(sophon_live_client, "run_live", native)
    monkeypatch.setattr(sophon_live_client, "stop_process", stop)
    monkeypatch.setattr(sophon_live_client.asyncio, "create_subprocess_exec", spawn)
    args = SimpleNamespace(echo_profile=path, echo_profile_sha256=checksum, source="@DEFAULT_SOURCE@",
                           sink="usb-speaker", vad_model=None, commit_silence_ms=512,
                           url="ws://localhost/acoustic", trace_tools=False, token_file=None, playback_prebuffer_ms=0)
    asyncio.run(sophon_live_client.microphone(args, events.append))
    assert captured == [
        ("arecord", "--quiet", "--file-type=raw", "--rate=16000", "--format=S16_LE", "--channels=2", "--device=hw:USB"),
        1280,
        "stopped",
    ]
    assert events == [{"type": "client.audio_route", "source": "hw:USB", "sink": "usb-speaker",
                       "echo_profile_sha256": checksum}]
