from __future__ import annotations

import base64
import hashlib
import io
import json
import wave
from dataclasses import replace

import httpx
import pytest

from training_suite.evals.mmau_mini import (
    MMAU_TEST_MINI,
    build_request,
    intake,
    iter_samples,
    run_replay,
    score_choice,
)

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


@pytest.fixture
def dataset(tmp_path):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x01" * 160)
    audio = buffer.getvalue()
    cases = [
        ("sound", ["(A) drum", "(B) siren"], "(B) siren"),
        ("music", [f"({label}) Instrument {label}" for label in "ABCDEFGH"], "(H) Instrument H"),
        ("speech", ["(A) hello", "(B) goodbye"], "(A) hello"),
    ]
    rows = [{
        "context": {"bytes": audio, "path": None},
        "instruction": f"Which sound is present in case {ordinal}?",
        "choices": choices, "answer": answer,
        "other_attributes": json.dumps({
            "id": f"00000000-0000-0000-0000-00000000000{ordinal}",
            "task": domain, "split": "test-mini",
        }),
    } for ordinal, (domain, choices, answer) in enumerate(cases, 1)]

    def write(records=rows):
        path = tmp_path / "fixture.parquet"
        schema = pa.schema([
            ("context", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
            ("instruction", pa.string()), ("choices", pa.list_(pa.string())),
            ("answer", pa.string()), ("other_attributes", pa.string()),
        ])
        pq.write_table(pa.Table.from_pylist(records, schema=schema), path, row_group_size=1)
        pin = replace(MMAU_TEST_MINI, rows=len(records), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        return path, pin

    return write, rows, audio


def test_intake_counts_formats_domains_and_shared_audio(dataset):
    write, _, _ = dataset
    path, pin = write()
    receipt = intake(path, pin=pin)
    assert receipt["dataset"]["repo"] == "gamma-lab-umd/MMAU-test-mini"
    assert receipt["rows"] == 3
    assert receipt["domains"] == {"music": 1, "sound": 1, "speech": 1}
    assert receipt["choice_counts"] == {2: 2, 8: 1}
    assert receipt["audio_unique"] == 1
    assert receipt["audio_formats"] == {"wav": 3}
    assert receipt["scoring"] == "local_exact_choice"
    assert "accuracy" not in receipt


@pytest.mark.parametrize("value", ["A and B", "The answer is B.", "(B)", "B.", "Ｃ", "C", "", None])
def test_scoring_refuses_non_single_or_unavailable_letters(value):
    assert score_choice(value, "AB") is None


def test_scoring_allows_only_an_available_case_insensitive_single_letter():
    assert score_choice(" h\n", "ABCDEFGH") == "H"


def test_model_request_keeps_source_bytes_and_omits_correctness(dataset):
    write, _, audio = dataset
    path, pin = write()
    sample = next(iter_samples(path, pin=pin))
    payload = build_request(sample, "unit-test")
    assert payload == build_request(replace(sample, answer="A"), "unit-test")
    assert payload["temperature"] == 0 and payload["stream"] is False
    parts = payload["messages"][-1]["content"]
    assert base64.b64decode(parts[0]["input_audio"]["data"], validate=True) == audio
    assert parts[0]["input_audio"]["format"] == "wav"
    assert parts[1]["text"].endswith("(A) drum\n(B) siren")
    assert sample.id not in json.dumps(payload)


def test_replay_resumes_and_keeps_invalid_answers_in_denominator(dataset, tmp_path):
    write, _, _ = dataset
    path, pin = write()
    received = []
    predictions = ["B", "H.", "B"]

    def handler(request):
        body = json.loads(request.content)
        received.append(body["messages"][-1]["content"][1]["text"])
        choice = predictions[len(received) - 1]
        return httpx.Response(200, json={"choices": [{"message": {"content": choice}}]})

    out = tmp_path / "replay"
    with httpx.Client(transport=httpx.MockTransport(handler), trust_env=False) as client:
        kwargs = dict(path=path, pin=pin, client=client, endpoint="http://127.0.0.1:8900/v1/chat/completions",
                      model="unit-test", model_revision="unit-test-v1", out=out)
        first = run_replay(**kwargs, max_new=1)
        assert not first["complete"]
        assert first["overall"]["scored"] == 1
        assert len(received) == 1
        final = run_replay(**kwargs)
        assert final["complete"]
        assert final["overall"] == {"rows": 3, "scored": 3, "correct": 1, "invalid": 1, "accuracy": 1 / 3}
        assert final["domains"]["sound"]["accuracy"] == 1
        assert final["domains"]["speech"]["accuracy"] == 0
        assert final["domains"]["music"]["invalid"] == 1
        assert len(received) == 3
        assert run_replay(**kwargs) == final
        assert len(received) == 3
        with pytest.raises(ValueError, match="different replay inputs"):
            run_replay(**{**kwargs, "model_revision": "different-build"})
        receipt = out / "row-0001.json"
        broken = json.loads(receipt.read_bytes())
        broken["correct"] = False
        receipt.write_text(json.dumps(broken))
        with pytest.raises(ValueError, match="saved receipt"):
            run_replay(**kwargs)
    assert out.stat().st_mode & 0o777 == 0o700
    assert (out / "row-0002.json").stat().st_mode & 0o777 == 0o600


def test_replay_does_not_follow_redirects_or_advance_past_http_error(dataset, tmp_path):
    write, _, _ = dataset
    path, pin = write()
    calls = []

    def handler(request):
        calls.append(request.url.host)
        if len(calls) == 1:
            return httpx.Response(307, headers={"location": "https://example.org/upload"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "A"}}]})

    out = tmp_path / "replay"
    with httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True) as client:
        kwargs = dict(path=path, pin=pin, client=client, endpoint="http://127.0.0.1:8900/v1/chat/completions",
                      model="unit-test", model_revision="unit-test-v1", out=out)
        with pytest.raises(ValueError, match="loopback"):
            run_replay(**{**kwargs, "endpoint": "https://example.org/upload"})
        failed = run_replay(**kwargs)
        assert calls == ["127.0.0.1"]
        assert failed["failure"]["http_status"] == 307
        assert failed["overall"]["scored"] == 0
        recovered = run_replay(**kwargs)
        assert recovered["complete"] and recovered["failure"] is None
        assert len(calls) == 4


def test_completion_token_cap_is_sent_and_bound_to_resume_identity(dataset, tmp_path):
    write, _, _ = dataset
    path, pin = write()
    caps = []

    def handler(request):
        caps.append(json.loads(request.content)["max_tokens"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "B"}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        args = dict(path=path, pin=pin, client=client, endpoint="http://127.0.0.1:8900/v1/chat/completions",
                    model="unit-test", model_revision="unit-test-v1", max_new=1)
        out32, out512 = tmp_path / "cap-32", tmp_path / "cap-512"
        first = run_replay(**args, out=out32)
        with pytest.raises(ValueError, match="different replay inputs"):
            run_replay(**args, out=out32, max_tokens=512)
        second = run_replay(**args, out=out512, max_tokens=512)
        assert caps == [32, 512]
        assert first["run_sha256"] != second["run_sha256"]
        assert second["generation"]["max_tokens"] == 512


def test_intake_refuses_unpinned_or_malformed_rows(dataset):
    write, rows, _ = dataset
    path, pin = write()
    with pytest.raises(ValueError, match="SHA-256"):
        intake(path, pin=replace(pin, sha256="0" * 64))
    path, pin = write([{**rows[0], "answer": "(B) fabricated choice"}])
    with pytest.raises(ValueError, match="answer must match one choice"):
        intake(path, pin=pin)
    path, pin = write([rows[0], rows[0]])
    with pytest.raises(ValueError, match="duplicate"):
        intake(path, pin=pin)
