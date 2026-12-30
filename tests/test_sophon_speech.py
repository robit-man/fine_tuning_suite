from __future__ import annotations

import hashlib
import io
import json
import wave
from concurrent.futures import Future
from contextlib import contextmanager
from queue import SimpleQueue
from threading import Event
from types import SimpleNamespace

import pytest

from training_suite.models.audio import DEFAULT_AUDIO_CONTRACT
from training_suite.models.sophon_components import SCHEMA, SPEECH_FILES, extract_speech_assets
from training_suite.sophon_segment_pacing import SegmentPacing
from training_suite.sophon_speech import PCM_TYPE, SophonSpeech, SophonSpeechDeadlineExceeded, SophonSpeechError, create_app, speakable_prefix


class Socket:
    def __init__(self, frames):
        self.received = iter(frames)
        self.sent = []

    def send(self, value):
        self.sent.append(json.loads(value))

    def recv(self, *, timeout):
        assert timeout > 0
        return next(self.received)


class LocalWorker(SophonSpeech):
    def __init__(self, **kwargs):
        super().__init__("ws://127.0.0.1:8120/tts", **kwargs)
        self.sockets = []
        self.frames_to_return = [b"\x00\x10", b"\x00\x20", '{"type":"done"}']

    @contextmanager
    def connect(self):
        socket = Socket(self.frames_to_return)
        self.sockets.append(socket)
        yield socket


def test_learned_affect_is_metadata_and_not_spoken():
    worker = LocalWorker(allow_affect=True)
    worker.frames_to_return = [
        '{"type":"affect.ready","style":"sadness","grade":"light"}',
        b"\x00\x10", '{"type":"done"}',
    ]
    assert list(worker.frames("[affect=sadness:light] [sigh] I miss that place.", "en")) == [b"\x00\x10"]
    assert worker.sockets[0].sent == [
        {"type": "start", "lang": "en", "voice": "brand_en",
         "affect": {"style": "sadness", "grade": "light"}},
        {"type": "text", "t": "[sigh] I miss that place."},
        {"type": "end"},
    ]


@pytest.mark.parametrize("text", [
    "[affect=unknown:light] Hello.",
    "Hello. [affect=joy:light] Again.",
    "[affect=joy:strong] [affect=sadness:light] Hello.",
])
def test_wrong_affect_markup_never_opens_the_worker(text):
    worker = LocalWorker(allow_affect=True)
    response = create_app(worker).test_client().post("/synthesize/stream", json={"text": text})
    assert response.status_code == 422
    assert not worker.sockets


def test_wav_and_batch_passthrough():
    worker = LocalWorker()
    client = create_app(worker).test_client()
    response = client.post("/synthesize", json={"text": "The train has arrived."})
    assert response.status_code == 200
    with wave.open(io.BytesIO(response.data), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 24000)
        assert wav.readframes(2) == b"\x00\x10\x00\x20"

    response = client.post(
        "/synthesize/stream/batch",
        json={
            "blocks": ["<strong>駅</strong>です。", "[sigh] そうです。"],
            "locale": "ja-JP",
            "stream_frames": 8,
            "output": DEFAULT_AUDIO_CONTRACT.output.to_dict(),
        },
    )
    assert response.content_type == PCM_TYPE
    assert response.data == b"\x00\x10\x00\x20" * 2
    assert len(worker.sockets) == 3
    assert worker.sockets[1].sent == [
        {"type": "start", "lang": "ja", "voice": "brand_ja"},
        {"type": "text", "t": "<strong>駅</strong>です。"},
        {"type": "end"},
    ]


def test_explicit_pronunciation_changes_only_the_selected_spoken_occurrence():
    worker = LocalWorker()
    client = create_app(worker).test_client()
    request = {"text": "Record the recording, then check the <strong>'record'</strong>. I record every take.",
               "pronunciations": [{"text": "record", "spoken_as": "REH-kurd", "occurrence": 1}]}
    assert client.post("/synthesize/stream", json=request).status_code == 200
    assert worker.sockets[-1].sent[1] == {
        "type": "text", "t": "Record the recording, then check the <strong>'REH-kurd'</strong>. I record every take.",
    }


@pytest.mark.parametrize("overrides", [
    [{"text": "read", "spoken_as": "reed"}],
    [{"text": "reading", "spoken_as": "[laughter]"}],
    [{"text": "reading", "spoken_as": "!"}],
    [{"text": "read", "spoken_as": "reed", "occurrence": 0}],
    [{"text": "the reading", "spoken_as": "the report"}, {"text": "reading", "spoken_as": "ree-ding"}],
])
def test_invalid_pronunciation_never_starts_the_worker(overrides):
    worker = LocalWorker()
    response = create_app(worker).test_client().post(
        "/synthesize", json={"text": "I read the reading before they read it.", "pronunciations": overrides},
    )
    assert response.status_code == 422
    assert not worker.sockets


def test_optional_endpoint_fade_changes_only_final_samples_across_frames():
    import struct

    worker = LocalWorker(end_fade_ms=8)
    signal = struct.pack("<500h", *([2000] * 500))
    worker.frames_to_return = [signal[:300], signal[300:850], signal[850:], '{"type":"done"}']
    chunks = list(worker.frames("The voice trails off.", "en"))
    audio = b"".join(chunks)
    samples = struct.unpack("<500h", audio)
    assert len(audio) == len(signal) and len(chunks) > 1
    assert audio[:-384] == signal[:-384]
    assert samples[-192] == 2000 and samples[-1] == 0
    assert all(a >= b for a, b in zip(samples[-192:], samples[-191:]))


def test_cancel_discards_pcm_held_for_endpoint_fade():
    cancelled = Event()
    worker = LocalWorker(end_fade_ms=8)
    worker.frames_to_return = [b"\x00\x10" * 500, '{"type":"done"}']
    output = worker.frames("Stop here.", "en", cancelled=cancelled)
    assert len(next(output)) == (500 - 192) * 2
    cancelled.set()
    assert list(output) == []
    assert worker.sockets[0].sent[-1] == {"type": "cancel"}


@pytest.mark.parametrize(
    "payload",
    [
        {"text": "<think>Private reasoning</think>Here is the answer."},
        {"text": "First <tool_call>get_info</tool_call>"},
        {"text": 'Here are the arguments {"city":"Seattle"}'},
        {"text": "[unknown_tag] something"},
        {"text": "<laughter>hi</strong>"},
        {"text": "Hello.", "seed": 123},
        {"text": "Hello.", "speaker_file": "/tmp/private.wav"},
        {"text": "Hello.", "language": "en", "locale": "zh-TW"},
    ],
)
def test_reject_unsupported_speech_before_opening_backend(payload):
    worker = LocalWorker()
    response = create_app(worker).test_client().post("/synthesize/stream", json=payload)
    assert response.status_code == 422
    assert not worker.sockets


def test_client_close_cancels_current_synthesis():
    worker = LocalWorker()
    client = create_app(worker).test_client()
    response = client.post("/synthesize/stream", json={"text": "Hello."}, buffered=False)
    assert next(iter(response.response)) == b"\x00\x10"
    response.close()
    assert worker.sockets[0].sent[-1] == {"type": "cancel"}


def test_native_long_reply_streams_in_one_worker_session():
    worker = LocalWorker()
    text = " ".join(["The arriving train stops at the central station."] * 14)
    assert len(text) > 512
    assert list(worker.frames(text, "en")) == [b"\x00\x10", b"\x00\x20"]
    assert worker.sockets[0].sent == [
        {"type": "start", "lang": "en", "voice": "brand_en"}, {"type": "text", "t": text}, {"type": "end"},
    ]
    response = create_app(worker).test_client().post("/synthesize/stream", json={"text": text})
    assert response.status_code == 422
    with pytest.raises(ValueError, match="unsupported markup"):
        list(worker.frames(text + "<think>Private reasoning</think>", "en"))
    assert len(worker.sockets) == 1


def test_progressive_talker_keeps_one_connection_for_the_first_sentence_and_the_rest():
    worker = LocalWorker()
    final_text = Future()
    sentence = "The arriving train stops at the central station."
    stream = worker.continuing_frames(sentence, final_text, "en", cancelled=Event())
    assert next(stream) == b"\x00\x10"
    assert worker.sockets[0].sent == [
        {"type": "start", "lang": "en", "voice": "brand_en"},
        {"type": "text", "t": sentence + " "},
    ]
    final_text.set_result(sentence + " The next train arrives at noon.")
    assert list(stream) == [b"\x00\x20"]
    assert len(worker.sockets) == 1
    assert worker.sockets[0].sent[-2:] == [
        {"type": "text", "t": "The next train arrives at noon."}, {"type": "end"},
    ]


def test_incremental_talker_streams_stable_words_before_the_sentence_completes():
    assert speakable_prefix("The garden is quiet bec") == "The garden is quiet"
    assert speakable_prefix("The temperature is 12 deg") is None
    worker = LocalWorker()
    worker.frames_to_return.insert(2, b"\x00\x30")
    final_text = Future()
    updates = SimpleQueue()
    stream = worker.continuing_frames("The garden", final_text, "en", cancelled=Event(), updates=updates)
    assert next(stream) == b"\x00\x10"
    updates.put("The garden is quiet")
    assert next(stream) == b"\x00\x20"
    assert worker.sockets[0].sent[-1] == {"type": "text", "t": "is quiet "}
    final_text.set_result("The garden is quiet this morning.")
    assert list(stream) == [b"\x00\x30"]
    assert worker.sockets[0].sent[-2:] == [
        {"type": "text", "t": "this morning."}, {"type": "end"},
    ]
    assert len(worker.sockets) == 1


def test_progressive_pacing_requires_worker_confirmation():
    pace = {"style": "sad", "strength": 0.5}
    worker = LocalWorker(segment_pacing=SegmentPacing(**pace))
    worker.frames_to_return.insert(0, json.dumps({"type": "segment_pacing.ready", **pace}))
    final_text = Future()
    sentence = "The arriving train stops at the central station."
    stream = worker.continuing_frames(sentence, final_text, "en", cancelled=Event())
    assert next(stream) == b"\x00\x10"
    assert worker.sockets[0].sent == [
        {"type": "start", "lang": "en", "voice": "brand_en", "segment_pacing": pace},
        {"type": "text", "t": sentence + " "},
    ]
    final_text.set_result(sentence + " The next train arrives at noon.")
    assert list(stream) == [b"\x00\x20"]
    worker.frames_to_return = ['{"type":"segment_pacing.error","detail":"English required"}']
    with pytest.raises(SophonSpeechError, match="English required"):
        list(worker.frames(sentence, "en"))
    assert [event["type"] for event in worker.sockets[1].sent] == ["start", "cancel"]


@pytest.mark.parametrize("voice_first", [True, False])
def test_configured_voice_and_pacing_wait_for_both_acknowledgements(voice_first):
    pace = {"style": "enunciated", "strength": 1.5}
    worker = LocalWorker(voice="synthetic_a", segment_pacing=SegmentPacing(**pace))
    voice = {"type": "voice.ready", "voice": worker.voice, "language": "en"}
    pacing = {"type": "segment_pacing.ready", **pace}
    events = [voice, pacing] if voice_first else [pacing, voice]
    worker.frames_to_return[:0] = [json.dumps(event) for event in events]
    assert list(worker.frames("The lights are on. Please come in.", "en")) == [b"\x00\x10", b"\x00\x20"]
    assert [event["type"] for event in worker.sockets[0].sent] == ["start", "text", "end"]
    worker.frames_to_return = [json.dumps(events[0]), b"\x00\x10"]
    with pytest.raises(SophonSpeechError, match="did not confirm"):
        list(worker.frames("The lights are on. Please come in.", "en"))
    assert [event["type"] for event in worker.sockets[1].sent] == ["start", "cancel"]


def test_progressive_talker_does_not_send_control_markup_from_the_final_turn():
    worker = LocalWorker()
    final_text = Future()
    sentence = "The arriving train stops at the central station."
    stream = worker.continuing_frames(sentence, final_text, "en", cancelled=Event())
    assert next(stream) == b"\x00\x10"
    final_text.set_result(sentence + " <think>private</think>")
    with pytest.raises(ValueError, match="unsupported markup"):
        next(stream)
    assert worker.sockets[0].sent == [
        {"type": "start", "lang": "en", "voice": "brand_en"},
        {"type": "text", "t": sentence + " "},
        {"type": "cancel"},
    ]


def test_flat_delivery_removes_supported_cues_after_validation():
    worker = LocalWorker(allow_expression=False)
    assert list(worker.frames("[gasp] We should leave <strong>now</strong>.", "en"))
    assert worker.sockets[0].sent[1]["t"] == "We should leave now."
    for text in ("[gasp]", "[soft sigh] Tomorrow is another day.", "<think>Private reasoning</think>"):
        with pytest.raises(ValueError):
            list(worker.frames(text, "en"))
    assert len(worker.sockets) == 1


def test_english_speech_reads_explicit_integer_multiplication_without_changing_other_notation():
    worker = LocalWorker()
    assert list(worker.frames("19 x 23 = 437. The decimal is 1.9 x 2 = 3.8.", "en"))
    assert worker.sockets[-1].sent[1]["t"] == (
        "Nineteen times twenty-three equals four hundred thirty-seven. The decimal is 1.9 x 2 = 3.8."
    )
    assert list(worker.frames("Result: +2 × −3 = −6.", "en"))
    assert worker.sockets[-1].sent[1]["t"] == "Result: plus two times minus three equals minus six."
    assert list(worker.frames("8,125 × 290 = 2,356,250.", "en"))
    assert worker.sockets[-1].sent[1]["t"] == (
        "Eight thousand one hundred twenty-five times two hundred ninety. "
        "The result is two million three hundred fifty-six thousand two hundred fifty."
    )
    assert list(worker.frames("19 x 23 = 437.", "ja"))
    assert worker.sockets[-1].sent[1]["t"] == "19 x 23 = 437."


def test_verified_integer_speech_keeps_decimals_and_identifiers_intact():
    worker = LocalWorker()
    line = "The balance is −312. File ID408 and version 408.2 stay literal. (408)"
    assert worker.format_verified_integers(line, "en", {-312, 408}) == (
        "The balance is minus three hundred twelve. File ID408 and version 408.2 stay literal. (four hundred eight)"
    )
    assert worker.format_verified_integers(line, "ja", {-312, 408}) == line
    assert worker.format_verified_integers("17 x 24 = 408. Both totals are 408.", "en", {408}) == (
        "Seventeen times twenty-four equals four hundred eight. Both totals are four hundred eight."
    )


def test_configured_voice_is_bound_to_the_speech_connection():
    a = LocalWorker(voice="synthetic_a")
    b = LocalWorker(voice="synthetic_b")
    for worker in (a, b):
        worker.frames_to_return.insert(0, json.dumps({"type": "voice.ready", "voice": worker.voice, "language": "en"}))
    for worker in (a, b, a):
        assert list(worker.frames("Hello.", "en")) == [b"\x00\x10", b"\x00\x20"]
    assert [socket.sent[0]["voice"] for socket in a.sockets] == ["synthetic_a", "synthetic_a"]
    assert b.sockets[0].sent[0]["voice"] == "synthetic_b"


def test_configured_voice_waits_for_acknowledgement_before_submitting_text():
    worker = LocalWorker(voice="synthetic_a")
    with pytest.raises(SophonSpeechError, match="did not confirm the configured voice"):
        list(worker.frames("Hello.", "en"))
    assert worker.sockets[0].sent == [
        {"type": "start", "lang": "en", "voice": "synthetic_a"}, {"type": "cancel"},
    ]


def test_speech_cancellation_is_observed_while_waiting_for_first_pcm(monkeypatch):
    from threading import Event

    cancelled = Event()

    def waiting(_socket, *, timeout):
        assert 0 < timeout <= 0.05
        cancelled.set()
        raise TimeoutError

    monkeypatch.setattr(Socket, "recv", waiting)
    worker = LocalWorker()
    assert list(worker.frames("Hello.", "en", cancelled=cancelled)) == []
    assert worker.sockets[0].sent[-1] == {"type": "cancel"}


def test_synthesis_deadline_after_pcm_is_a_distinct_failure(monkeypatch):
    clock = iter([0.0, 1.0, 46.0])
    monkeypatch.setattr("training_suite.sophon_speech.time", SimpleNamespace(monotonic=lambda: next(clock)))
    worker = LocalWorker(timeout_s=45)
    frames = worker.frames("A reply that has begun.", "en", cancelled=Event())
    assert next(frames) == b"\x00\x10"
    with pytest.raises(SophonSpeechDeadlineExceeded):
        next(frames)
    assert worker.sockets[0].sent[-1] == {"type": "cancel"}


@pytest.mark.parametrize(("refresh", "delays", "completes"), [
    (False, [24, 21, 6], False),
    (True, [24, 21, 6], True),
    (True, [24, 50], False),
    (True, [24, 30, 30, 25], False),
])
def test_pcm_progress_can_extend_only_an_active_bounded_stream(monkeypatch, refresh, delays, completes):
    from types import SimpleNamespace

    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr("training_suite.sophon_speech.time", SimpleNamespace(monotonic=lambda: clock.now))
    delay_for_frame = iter(delays)

    def paced_recv(socket, *, timeout):
        delay = next(delay_for_frame)
        clock.now += min(delay, timeout)
        if delay > timeout:
            raise TimeoutError
        return next(socket.received)

    monkeypatch.setattr(Socket, "recv", paced_recv)
    worker = LocalWorker(timeout_s=45, refresh_on_pcm=refresh)
    pcm = [b"\x00\x10"] * (len(delays) - 1)
    worker.frames_to_return = [*pcm, '{"type":"done"}']
    frames = worker.frames("A longer utterance with continuously arriving speech.", "en")
    if completes:
        assert list(frames) == pcm
        assert worker.sockets[0].sent[-1] == {"type": "end"}
    else:
        with pytest.raises(SophonSpeechDeadlineExceeded):
            list(frames)
        assert worker.sockets[0].sent[-1] == {"type": "cancel"}


def test_live_playback_does_not_spend_the_synthesis_budget_between_frames(monkeypatch):
    from types import SimpleNamespace

    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr("training_suite.sophon_speech.time", SimpleNamespace(monotonic=lambda: clock.now))
    worker = LocalWorker(timeout_s=1, exclude_consumer_wait=True)
    frames = worker.frames("Keep reading at the player's pace.", "en")
    assert next(frames) == b"\x00\x10"
    clock.now = 2.0
    assert list(frames) == [b"\x00\x20"]
    assert worker.sockets[0].sent[-1] == {"type": "end"}


def test_empty_backend_success_is_an_http_failure():
    worker = LocalWorker()
    worker.frames_to_return = ['{"type":"done"}']
    client = create_app(worker).test_client()
    assert client.post("/synthesize", json={"text": "Hello."}).status_code == 502


def test_verified_layout_contains_no_thinker_weights(tmp_path):
    snapshot = tmp_path / "snapshot"
    files = {}
    for name in SPEECH_FILES:
        file = snapshot / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(name.encode())
        files[name] = {"size": len(name), "sha256": hashlib.sha256(name.encode()).hexdigest()}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": SCHEMA,
        "standalone_speech": {"repository": "fixture", "revision": "fixture", "files": files},
    }))
    output = tmp_path / "output"
    extract_speech_assets(snapshot, manifest, output)
    assert (output / "base/config.json").resolve() == snapshot / "thinker/config.json"
    assert (output / "talker220/model.safetensors").is_symlink()
    assert not (output / "thinker").exists()

    (snapshot / "e2/config.json").write_bytes(b"x" * len("e2/config.json"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        extract_speech_assets(snapshot, manifest, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("variant", ["iq4-xs", "iq3-xs"])
def test_preservation_bundle_verifies_with_source_directories_removed(tmp_path, variant):
    from training_suite.models.sophon_bundle import LANGUAGE_VARIANTS, stage_bundle, verify_bundle

    source = tmp_path / "upstream"
    assets = {}
    for name in SPEECH_FILES:
        source_path = source / name
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_bytes(name.encode())
        assets[name] = {"size": len(name), "sha256": hashlib.sha256(name.encode()).hexdigest()}
    language = source / "language.gguf"
    language.write_bytes(b"frozen language data")
    projector = source / "projector.gguf"
    projector.write_bytes(b"frozen projector data")
    projector_digest = {"combined_projector_sha256": hashlib.sha256(projector.read_bytes()).hexdigest()}
    repo = "adventists-ai/Sophon-Realtime-4B-E2E"
    manifest = source / "sources.json"
    manifest.write_text(json.dumps({
        "schema": SCHEMA,
        "standalone_speech": {"repository": repo, "revision": "a" * 40, "files": assets},
        "ollama": {f"inkling-2-mini-omni-{variant}": {"manifest_sha256": "a" * 64, "layers": [{
            "mediaType": "application/vnd.ollama.image.model",
            "digest": "sha256:" + hashlib.sha256(language.read_bytes()).hexdigest(), "size": language.stat().st_size,
        }]}},
        "datasets": {"inkling_published_holdout": projector_digest},
        **({"inkling_preservation_projectors": {variant: projector_digest}} if variant == "iq3-xs" else {}),
        "hub": {repo: {"license": "apache-2.0"}, "thinkingmachines/Inkling-2-Mini": {"license": "apache-2.0"}},
        "git": {"adventists-ai/sophon-realtime": "b" * 40},
        "local_runtime": {"inkling_release_llama_cpp": "c" * 40, "sophon_standalone": {"python": "3.12"}},
    }))
    bundle = tmp_path / "candidate"
    result = stage_bundle(
        snapshot=source, source_manifest=manifest, language=language, projector=projector,
        suite_revision="d" * 40, output=bundle, inkling_variant=variant,
    )
    source.rename(tmp_path / "upstream-offline")
    assert verify_bundle(bundle) == result
    assert result["qualification"] == "experimental"
    assert not any(path.is_symlink() for path in bundle.rglob("*"))

    (bundle / LANGUAGE_VARIANTS[variant]).write_bytes(b"changed local weights")
    with pytest.raises(ValueError, match="digest or size mismatch"):
        verify_bundle(bundle)


def test_trained_audio_envelope_speaks_only_transcript():
    worker = LocalWorker()
    client = create_app(worker).test_client()
    response = client.post(
        "/synthesize/stream/batch",
        json={"blocks": [
            "<speech_transcript>Hello there.</speech_transcript>"
            "<audio_observation>The room is quiet.</audio_observation>"
        ]},
    )
    assert response.data
    assert worker.sockets[0].sent[1] == {"type": "text", "t": "Hello there."}


def test_sophon_expands_english_temperature_before_synthesis():
    pytest.importorskip("num2words")
    worker = LocalWorker()
    assert list(worker.frames("It is 17°C. Last night was −1.05 °F.", "en"))
    assert worker.sockets[0].sent[1]["t"] == (
        "It is seventeen degrees Celsius. Last night was minus one point zero five degrees Fahrenheit."
    )
    assert list(worker.frames("気温は 17°C です。", "ja"))
    assert worker.sockets[1].sent[1]["t"] == "気温は 17°C です。"


def test_sophon_speaks_ipv4_addresses_without_changing_other_numeric_notation():
    worker = LocalWorker()
    text = (
        "Use 192.0.2.104:8080. The subnet is 198.51.100.0/24. "
        "Leave 1.2.3, 2.75, 256.1.2.3 and 192.0.2.1/99."
    )
    assert list(worker.frames(text, "en"))
    assert worker.sockets[0].sent[1]["t"] == (
        "Use one nine two dot zero dot two dot one zero four port eight zero eight zero. "
        "The subnet is one nine eight dot five one dot one zero zero dot zero slash two four. "
        "Leave 1.2.3, 2.75, 256.1.2.3 and 192.0.2.1/99."
    )
    assert list(worker.frames("アドレスは 192.0.2.104 です。", "ja"))
    assert worker.sockets[1].sent[1]["t"] == "アドレスは 192.0.2.104 です。"


def test_sophon_expands_numeric_temperatures_with_spelled_units():
    pytest.importorskip("num2words")
    worker = LocalWorker()
    assert list(worker.frames(
        "In Seattle, there is light rain with a temperature of 17 degrees Celsius. "
        "It fell to -1.05 degree fahrenheit. Turn the dial 17 degrees.", "en",
    ))
    assert worker.sockets[0].sent[1]["t"] == (
        "In Seattle, there is light rain with a temperature of seventeen degrees Celsius. "
        "It fell to minus one point zero five degrees Fahrenheit. Turn the dial 17 degrees."
    )


def test_sophon_spells_explicit_english_clock_times_without_touching_other_numbers():
    pytest.importorskip("num2words")
    worker = LocalWorker()
    original = (
        "It opens at 10:30 a.m., the program starts at 8:05 PM, and doors close at 12:00 AM. "
        "At 12:00 p.m. or 1:00 PM, use code AB10:30. Keep 15:30 and ratio 1:05."
    )
    assert list(worker.frames(original, "en"))
    assert worker.sockets[0].sent[1]["t"] == (
        "It opens at ten thirty in the morning, the program starts at eight oh five in the evening, "
        "and doors close at midnight. At noon or one in the afternoon, use code AB10:30. "
        "Keep 15:30 and ratio 1:05."
    )
    assert list(worker.frames("開始は 10:30 AM です。", "ja"))
    assert worker.sockets[1].sent[1]["t"] == "開始は 10:30 AM です。"


def test_sophon_spells_clock_seconds_without_touching_durations_or_identifiers():
    pytest.importorskip("num2words")
    worker = LocalWorker()
    original = "It is 3:07:22 PM. It was 12:00:01 AM. Leave 00:09:13 and ID1:02:03 PM unchanged."
    assert list(worker.frames(original, "en"))
    assert worker.sockets[0].sent[1]["t"] == (
        "It is three oh seven and twenty-two seconds in the afternoon. "
        "It was twelve o'clock and one second in the morning. Leave 00:09:13 and ID1:02:03 PM unchanged."
    )


def test_native_audio_projection_masks_non_assistant_positions():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from training_suite.models.backplane import NativeAudioBackplane
    from training_suite.training.omni_encoder_bridge import BridgeOutput

    class Tokenizer:
        def apply_chat_template(self, messages, *, add_generation_prompt, **options):
            return "".join(
                f"{m['role']} {m['content']}\n" for m in messages
            ) + ("assistant " if add_generation_prompt else "")

        def encode(self, text, **options):
            return torch.tensor([[ord(c) for c in text]])

    table = torch.nn.Embedding(128, 3)
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen3", hidden_size=3, max_position_embeddings=128),
        get_input_embeddings=lambda: table,
    )
    backplane = NativeAudioBackplane(model, Tokenizer())
    feature = torch.ones((1, 2, 3), requires_grad=True)
    mask = torch.ones((1, 2), dtype=torch.bool)
    messages = [{"role": "user", "content": "Transcribe."}]
    packed = backplane.pack(messages, BridgeOutput(feature, mask), response="Hello")
    assert packed.labels[0, -6:].tolist() == [ord(c) for c in "Hello\n"]
    assert bool((packed.labels[0, :-6] == -100).all())
    packed.inputs_embeds.sum().backward()
    assert torch.equal(feature.grad, torch.ones_like(feature))


def test_sophon_dashboard_reports_local_evaluation():
    from training_suite.web import create_app

    client = create_app(store=object(), runner=object()).test_client()
    report = client.get("/api/omni/sophon").get_json()
    assert report["schema"] == "robit.sophon-omni-evaluations.v1"
    page = client.get("/sophon-omni")
    assert page.status_code == 200
    assert b"555 audio clips" in page.data
    assert b"Qwen3-4B-Instruct-2507" in page.data
    assert b"50/50 blend" in page.data
    assert b"8/12" in page.data


@pytest.mark.parametrize("cycle", [None, ["words", "silence", "words"]])
def test_acoustic_fit_resumes_at_the_same_step(tmp_path, cycle):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from training_suite.training.acoustic_projection import AcousticExample, fit_connector
    from training_suite.training.omni_encoder_bridge import (
        Qwen3AFinalProjectorBridge,
        Qwen3AFinalProjectorConfig,
    )

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output = torch.nn.Linear(2, 1, bias=False)
            self.output.weight.data.copy_(torch.tensor([[0.5, 0.5]]))

        def forward(self, *, inputs_embeds, labels, **kwargs):
            return SimpleNamespace(loss=(self.output(inputs_embeds).mean() - labels).square())

    class Backplane:
        model = Model()

        @staticmethod
        def pack(messages, span, *, response):
            return SimpleNamespace(
                inputs_embeds=span.embeddings, attention_mask=span.attention_mask,
                labels=torch.tensor(float(response)),
            )

    train = [
        AcousticExample([], "2", torch.tensor([[1.0, 2.0]]), target_kind="words"),
        AcousticExample([], "3", torch.tensor([[3.0, 5.0]]), target_kind="silence"),
    ]
    validation = [AcousticExample([], "2", torch.tensor([[3.0, 2.0]]))]
    opts = {"train": train, "validation": validation, "seed": 42, "rate": 1e-3, "sample_cycle": cycle}

    torch.manual_seed(42)
    uninterrupted = Qwen3AFinalProjectorBridge(Qwen3AFinalProjectorConfig(2, 2))
    fit_connector(Backplane(), uninterrupted, steps=4, **opts)

    torch.manual_seed(42)
    resumed = Qwen3AFinalProjectorBridge(Qwen3AFinalProjectorConfig(2, 2))
    state = tmp_path / "state.pt"
    fit_connector(Backplane(), resumed, steps=2, state_path=state, input_sha256="fixture", **opts)
    continued = fit_connector(
        Backplane(), resumed, steps=4, state_path=state, input_sha256="fixture", resume=True, save_every=3, **opts
    )

    assert [record["step"] for record in continued["steps"]] == [1, 2, 3, 4]
    if cycle:
        assert [record["target_kind"] for record in continued["steps"]] == [*cycle, cycle[0]]
    assert all(torch.equal(a, b) for a, b in zip(resumed.parameters(), uninterrupted.parameters()))


def test_acoustic_features_are_reused_only_with_matching_audio_and_extractor(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from training_suite.training.acoustic_feature_cache import AcousticFeatureCache

    source = tmp_path / "clip.wav"
    source.write_bytes(b"frozen fixture")
    clip_identity = hashlib.sha256(source.read_bytes()).hexdigest()
    features = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3)
    cache = AcousticFeatureCache(tmp_path, extractor_sha256="a" * 64, output_width=3)

    first = cache.get(source, audio_sha256=clip_identity, encode=lambda _path: features)
    resumed = cache.get(source, audio_sha256=clip_identity, encode=lambda _path: pytest.fail("cache hit re-encoded audio"))
    assert torch.equal(first, resumed)
    assert resumed.is_cpu and resumed.dtype is torch.bfloat16

    changed_cache = AcousticFeatureCache(tmp_path, extractor_sha256="b" * 64, output_width=3)
    changed = changed_cache.get(source, audio_sha256=clip_identity, encode=lambda _path: features + 1)
    assert torch.equal(changed, features + 1)

    source.write_bytes(b"changed fixture")
    with pytest.raises(ValueError, match="frozen source hash"):
        cache.get(source, audio_sha256=clip_identity, encode=lambda _path: pytest.fail("invalid audio was encoded"))


def test_continuous_live_speech_can_exceed_the_default_aggregate_pcm_limit():
    from training_suite.sophon_speech import MAX_AUDIO_BYTES

    pcm = bytes(MAX_AUDIO_BYTES)
    tail = b"\x00\x10"
    default = LocalWorker()
    default.frames_to_return = [pcm, tail, '{"type":"done"}']
    frames = default.frames("A long reply.", "en")
    assert next(frames) == pcm
    with pytest.raises(SophonSpeechError, match="configured utterance duration"):
        next(frames)
    assert default.sockets[0].sent[-1] == {"type": "cancel"}
    live = LocalWorker(max_audio_seconds=None, refresh_on_pcm=True, exclude_consumer_wait=True)
    live.frames_to_return = [pcm, tail, '{"type":"done"}']
    assert list(live.frames("A long reply.", "en")) == [pcm, tail]
    assert len(live.sockets) == 1
    assert live.sockets[0].sent[-1] == {"type": "end"}


def test_uncapped_live_stream_chains_unpunctuated_text_at_word_boundaries():
    worker = LocalWorker(max_audio_seconds=None)
    original = " ".join(["lantern"] * 100)
    assert b"".join(worker.frames(original, "en")) == b"\x00\x10\x00\x20"
    sent = worker.sockets[0].sent[1]["t"]
    assert sent.split() == original.split()
    assert "\n" in sent
    assert all(len(line) <= 275 for line in sent.splitlines())
    assert len(worker.sockets) == 1


def test_uncapped_live_stream_preserves_existing_short_natural_boundaries():
    worker = LocalWorker(max_audio_seconds=None)
    original = "First, the lantern shines. Next, the keeper cleans it."
    list(worker.frames(original, "en"))
    assert worker.sockets[0].sent[1]["t"] == original
