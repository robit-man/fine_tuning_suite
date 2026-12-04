import base64
import io
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image

from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.models.ollama_backplane import OllamaChatBackplane
from training_suite.sophon_runtime import NativeSpeechFrame, NativeToolResult, NativeTurnRuntime

MODEL = "qwen4-test:local"
MESSAGES = [{"role": "user", "content": "What is the temperature at Lake Union?"}]
TOOLS = [{"type": "function", "function": {"name": "weather", "parameters": {
    "type": "object", "required": ["station"], "additionalProperties": False,
    "properties": {"station": {"type": "string"}},
}}}]


@contextmanager
def local_chat(reply):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/api/chat"
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            requests.append(body)
            result = reply(body)
            data = json.dumps(result).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            worker.join()


def response(text, *, reason="stop", **message):
    return {"model": MODEL, "done": True, "done_reason": reason,
            "message": {"role": "assistant", "content": text, "thinking": "private reasoning", **message}}


class RecordedSpeech:
    def __init__(self):
        self.sent = []

    def frames(self, text, language, *, cancelled):
        self.sent.append(text)
        yield b"\x01\x00"


def test_ollama_typed_call_and_result_share_a_sophon_turn():
    def reply(body):
        if body["messages"][-1]["role"] == "tool":
            return response("It is 17 degrees Celsius.")
        return response("I'll check.", tool_calls=[{
            "id": "reported-native-id", "function": {"index": 0, "name": "weather", "arguments": {"station": "lake-union"}},
        }])

    def dispatch(call, cancel):
        assert call.id == "reported-native-id"
        assert call.arguments == {"station": "lake-union"}
        return NativeToolResult(call, "ok", {"temperature": 17})

    with local_chat(reply) as (origin, requests):
        speech = RecordedSpeech()
        runtime = NativeTurnRuntime(OllamaChatBackplane(origin, MODEL), speech)
        events = list(runtime.run_committed_turn(MESSAGES, tools=TOOLS, dispatch=dispatch))
    assert [type(event) for event in events] == [
        NativeAssistantTurn, NativeSpeechFrame, NativeToolResult, NativeAssistantTurn, NativeSpeechFrame,
    ]
    assert speech.sent == ["I'll check.", "It is 17 degrees Celsius."]
    assert len(requests) == 2
    native_result = requests[-1]["messages"][-1]
    assert requests[-1]["messages"][-2]["tool_calls"][0]["id"] == native_result["tool_call_id"] == "reported-native-id"
    assert native_result["tool_name"] == "weather"
    assert json.loads(native_result["content"])["data"] == {"temperature": 17}
    assert requests[0]["tools"] == requests[1]["tools"] == TOOLS
    assert requests[0]["stream"] is False and requests[0]["think"] is False


def test_ollama_native_image_transport_keeps_decoded_pixels():
    messages = [{"role": "user", "content": [
        {"type": "image", "image": Image.new("RGB", (10, 10), (33, 44, 55))},
        {"type": "text", "text": "What do you see?"},
    ]}]
    with local_chat(lambda _: response("One colored square.")) as (origin, requests):
        results = list(NativeTurnRuntime(OllamaChatBackplane(origin, MODEL)).run_committed_turn(messages, speak=False))
    assert results == [NativeAssistantTurn("One colored square.", ())]
    assert requests[0]["messages"][0]["content"] == "What do you see?"
    with Image.open(io.BytesIO(base64.b64decode(requests[0]["messages"][0]["images"][0], validate=True))) as image:
        assert image.getpixel((4, 4)) == (33, 44, 55)


@pytest.mark.parametrize("reply,error", [
    (response("<parameter=station>bad</parameter>"), ValueError),
    (response("partial reply", reason="length"), RuntimeError),
    (response("", tool_calls=[{"function": {"name": "weather", "arguments": "{}"}}]), ValueError),
])
def test_ollama_withholds_markup_partial_outputs_and_untyped_calls(reply, error):
    with local_chat(lambda _: reply) as (origin, _):
        speech = RecordedSpeech()
        runtime = NativeTurnRuntime(OllamaChatBackplane(origin, MODEL), speech)
        with pytest.raises(error):
            list(runtime.run_committed_turn(MESSAGES))
    assert speech.sent == []


def test_ollama_cancellation_fences_a_pending_http_turn():
    started, release, cancelled, done = (threading.Event() for _ in range(4))

    def reply(_):
        started.set()
        release.wait(2)
        return response("This was canceled.")

    with local_chat(reply) as (origin, _):
        speech = RecordedSpeech()
        runtime = NativeTurnRuntime(OllamaChatBackplane(origin, MODEL), speech)
        events = []

        def run():
            events.extend(runtime.run_committed_turn(MESSAGES, cancelled=cancelled))
            done.set()

        task = threading.Thread(target=run)
        task.start()
        try:
            assert started.wait(2)
            cancelled.set()
            assert done.wait(1)
        finally:
            release.set()
            task.join(3)
    assert events == [] and speech.sent == []
