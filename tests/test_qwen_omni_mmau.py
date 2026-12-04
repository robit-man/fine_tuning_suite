from __future__ import annotations

import base64
import threading
from types import SimpleNamespace

import httpx

from training_suite.evals.mmau_mini import Sample, build_request, score_choice
from training_suite.evals.qwen_omni_mmau import MODEL, generate_answer, make_server


def test_canonical_request_reaches_real_loopback_and_preserves_native_answer():
    audio = b"RIFF" + bytes(8) + b"data"
    sample = Sample(
        ordinal=1,
        id="00000000-0000-0000-0000-000000000001",
        domain="sound",
        question="Which sound?",
        choices=("(A) drum", "(B) guitar"),
        answer="B",
        audio=audio,
        audio_format="wav",
    )
    payload = build_request(sample, MODEL, max_tokens=512)
    calls = []

    def decode(conversation):
        calls.append(conversation)
        return "B."

    with make_server(0, decode, lambda: {"peak_reserved_bytes": 0}, "unit") as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            url = f"{base}/v1/chat/completions"
            with httpx.Client(trust_env=False, timeout=5) as client:
                assert client.get(f"{base}/health").json()["ready"] == "unit"
                assert client.post(url, json={**payload, "max_tokens": 32}).status_code == 400
                assert client.post(url, json=payload, headers={"Origin": "https://example.test"}).status_code == 403
                result = client.post(url, json=payload).json()
        finally:
            server.shutdown()
            thread.join(timeout=5)

    assert not thread.is_alive()
    assert calls == [[
        payload["messages"][0],
        {"role": "user", "content": [
            {"type": "audio", "audio": f"data:audio/wav;base64,{base64.b64encode(audio).decode('ascii')}"},
            {"type": "text", "text": "Which sound?\n(A) drum\n(B) guitar"},
        ]},
    ]]
    prediction = result["choices"][0]["message"]["content"]
    assert prediction == "B."
    assert score_choice(prediction, sample.letters) is None


def test_native_decoding_excludes_prompt_tokens_and_never_requests_audio():
    class Batch(dict):
        def to(self, value):
            transfers.append(value)
            return self

    class Tokens:
        def __getitem__(self, key):
            assert key == (slice(None), slice(3, None))
            return ["new-token"]

    transfers = []
    wire = Batch(input_ids=SimpleNamespace(shape=(1, 3)), input_features="features")

    def generate(**kwargs):
        assert kwargs["input_ids"] is wire["input_ids"]
        assert kwargs["input_features"] == "features"
        assert kwargs["thinker_max_new_tokens"] == 512
        assert kwargs["thinker_do_sample"] is kwargs["return_audio"] is kwargs["use_audio_in_video"] is False
        assert kwargs["thinker_return_dict_in_generate"] is True
        return SimpleNamespace(sequences=Tokens()), None

    def decode(new_tokens):
        assert new_tokens == ["new-token"]
        return "A."

    processor = SimpleNamespace(decode=decode)
    model = SimpleNamespace(device="cuda:0", dtype="bf16", generate=generate)
    assert generate_answer(model, processor, wire) == "A."
    assert transfers == ["cuda:0", "bf16"]
