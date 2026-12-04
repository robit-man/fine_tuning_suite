import hashlib
import json
import shutil
import time
import wave
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_native_turn_runtime import ScriptedBackplane
from test_sophon_speech import LocalWorker, Socket


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    if not shutil.which("ffmpeg") or not shutil.which("espeak-ng"):
        pytest.skip("the fixed acoustic fixture uses local espeak-ng and ffmpeg")
    location = Path(__file__).resolve().parents[1] / "experiments" / "sophon-omni-native"
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(location))
        probe = import_module("probe_acoustic_tool_turn")
        directory = tmp_path_factory.mktemp("sophon-acoustic-probe")
        first = directory / "first.json"
        second = directory / "second.json"
        assert probe.prepare_fixture(first) == probe.prepare_fixture(second)
        assert first.with_suffix(".wav").read_bytes() == second.with_suffix(".wav").read_bytes()
        yield probe, probe.load_fixture(first)


def _embed(pcm, _cancelled):
    torch = pytest.importorskip("torch")
    from training_suite.training.omni_encoder_bridge import BridgeOutput

    assert pcm and len(pcm) % 640 == 0
    return BridgeOutput(torch.ones((1, 3, 2)), torch.ones((1, 3), dtype=torch.bool))


def _backplane(architecture, *, continue_after_call=True):
    payload = '{"name":"get_weather","arguments":{"city":"Seattle"}}'
    final = "Seattle is seventeen degrees Celsius with light rain."
    if architecture == "qwen3":
        call = f"Checking the weather.<tool_call>{payload}</tool_call><|im_end|>"
        completion = final + "<|im_end|>"
    else:
        payload = payload.replace('"arguments"', '"args"')
        header, end, stop = "<|message_model|>", "<|end_message|>", "<|content_model_end_sampling|>"
        call = f"{header}<|content_text|>Checking the weather.{end}"
        call += f"{header}get_weather<|content_invoke_tool_json|>{payload}{end}{stop}"
        completion = f"{header}<|content_text|>{final}{end}{stop}"
    model = ScriptedBackplane(call, *([completion] if continue_after_call else []))
    model.signature = SimpleNamespace(architecture=architecture)
    return model


@pytest.mark.parametrize("architecture,speak", [("qwen3", False), ("inkling2_loop_text", True)])
def test_prepared_audio_probe_records_native_continuation_and_separate_receipts(prepared, tmp_path, architecture, speak):
    pytest.importorskip("torch")
    probe, fixture = prepared
    speech = LocalWorker() if speak else None
    result = probe.run_probe(fixture, _backplane(architecture), _embed, speech, pace_input=False)
    assert result.summary["passed"], result.summary
    assert result.summary["encoded_span_matched"] and result.summary["grounded_text"]
    assert result.messages["input"][-1] == {"role": "user", "content": ""}
    first, second = result.messages["prompt_packs"]
    assert "Seattle" not in json.dumps(first)
    assert first["audio_index"] == second["audio_index"] == 1
    assert first["attended_audio_positions"] == second["attended_audio_positions"] == 3
    assert first["audio_shape"] == second["audio_shape"] == [1, 3, 2]
    call = result.messages["dispatches"][0]["call"]
    assert second["messages"][-1]["tool_call_id"] == call["id"]
    assert call["arguments"] == {"city": "Seattle"}
    assert result.audio["encoded_spans"][0]["pcm_sha256"] == fixture.receipt["committed_pcm_sha256"]
    marks = [row["event"] for row in result.timings["events"]]
    assert marks.index("last_committed_input_frame") < marks.index("commit_requested")
    assert marks.index("draft_gate_return") < marks.index("tool_dispatch") < marks.index("tool_callback_return")

    path = tmp_path / "replay.json"
    report = probe.write_receipts(path, result, {"execution": "cpu_fixture"})
    for entry in report["receipts"].values():
        receipt_path = tmp_path / entry["file"]
        assert hashlib.sha256(receipt_path.read_bytes()).hexdigest() == entry["sha256"]
    if speak:
        with wave.open(str(path.with_suffix(".wav")), "rb") as audio:
            assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (24_000, 1, 2)
            assert audio.readframes(audio.getnframes()) == result.pcm
    else:
        assert not path.with_suffix(".wav").exists()


def test_probe_can_discard_a_ready_native_draft(prepared):
    pytest.importorskip("torch")
    probe, fixture = prepared
    speech = LocalWorker()
    result = probe.run_probe(
        fixture, _backplane("qwen3", continue_after_call=False), _embed, speech, cancel_at="draft", pace_input=False,
    )
    assert result.summary["passed"] and result.summary["cancelled"]
    assert not result.summary["committed"]
    assert not result.messages["events"] and not result.messages["dispatches"] and not speech.sockets
    gate_return = next(row for row in result.timings["events"] if row["event"] == "draft_gate_return")
    assert gate_return["committed"] is False


def test_probe_can_interrupt_first_pcm_from_the_speech_transport(prepared):
    pytest.importorskip("torch")
    probe, fixture = prepared

    class WaitingSocket(Socket):
        def recv(self, *, timeout):
            first = next(self.received, None)
            if first is not None:
                return first
            time.sleep(timeout)
            raise TimeoutError

    class InterruptibleWorker(LocalWorker):
        @contextmanager
        def connect(self):
            socket = WaitingSocket([b"\x10\x00"])
            self.sockets.append(socket)
            yield socket

    speech = InterruptibleWorker()
    result = probe.run_probe(
        fixture, _backplane("qwen3"), _embed, speech, cancel_at="first-pcm", pace_input=False,
    )
    assert result.summary["passed"] and result.summary["committed"] and result.summary["cancelled"]
    assert result.messages["events"][-1]["type"] == "AcousticTurnCancelled"
    assert speech.sockets[0].sent[-1] == {"type": "cancel"}
    assert result.pcm == b"\x10\x00"
