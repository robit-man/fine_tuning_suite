from __future__ import annotations

import hashlib
import json

import httpx
import pytest

from training_suite.evals.inkling_preservation import PROMPT_SHA256, run_holdout
from training_suite.training.audio_bridge_data import AUDIO_BRIDGE_DATASET_SCHEMA


def test_holdout_retains_successful_receipts_when_the_worker_fails(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    published = tmp_path / "published.json"
    out = tmp_path / "replay"
    output = "<speech_transcript>blue door</speech_transcript><audio_observation></audio_observation>"
    records = []
    for identifier in ("first", "second", "third"):
        audio = tmp_path / f"{identifier}.wav"
        audio.write_bytes(identifier.encode())
        records.append({
            "schema": AUDIO_BRIDGE_DATASET_SCHEMA, "id": identifier, "split": "test",
            "audio": audio.name, "transcript": "blue door", "current_visual_input": False,
        })
    manifest.write_text("".join(json.dumps(row) + "\n" for row in records))
    published.write_text(json.dumps({
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "comprehension_prompt_sha256": PROMPT_SHA256,
        "combined_projector_sha256": "projector-fixture",
        "metrics": {"samples": 3, "speech_wer": 0.0},
        "results": [{"id": row["id"], "raw_content": output} for row in records],
    }))
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        if len(requests) == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {"content": output}}]})

    kwargs = {
        "endpoint": "http://127.0.0.1/v1/chat/completions", "model": "local-audio-bridge",
        "manifest": manifest, "published": published, "out": out,
    }
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            run_holdout(client=client, **kwargs)
        assert (out / "clip-0001.json").is_file()
        assert (out / "failure-0002.json").is_file()
        recovered = run_holdout(client=client, **kwargs)
        assert recovered["complete"]
        assert recovered["rerun"]["exact_raw_matches"] == 3
        assert len(requests) == 4

        (tmp_path / "first.wav").write_bytes(b"changed input")
        with pytest.raises(ValueError, match="saved clip receipt"):
            run_holdout(client=client, **kwargs)
