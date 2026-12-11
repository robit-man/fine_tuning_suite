import asyncio
from hashlib import sha256
from importlib import util
import json
from pathlib import Path
from types import SimpleNamespace
import wave

import pytest


def report_builder():
    script = Path(__file__).resolve().parents[1] / "experiments/sophon-voice/presentation/build_report.py"
    spec = util.spec_from_file_location("voice_evaluation_report", script)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build


def test_published_report_verifies_sources_and_copies_only_selected_audio(tmp_path):
    score = tmp_path / "private-score.json"
    score.write_text(json.dumps({"correct": 28, "registered": 66, "private": "unpublished receipt material"}))
    sample = tmp_path / "private-source-name.wav"
    with wave.open(str(sample), "wb") as output:
        output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        output.writeframes(b"\x00\x00" * 480)
    digest = lambda file: sha256(file.read_bytes()).hexdigest()
    spec = {"schema": 1, "title": "Pinned voice", "date": "2026-12-11", "scope": "Fixed-frame replay",
            "summary": "Replay summary", "setup": [], "arms": {"baseline": "Stock", "candidate": "Trained"},
            "method": [], "qualifications": [],
            "sources": {"score": {"path": score.name, "label": "Exact replay score", "sha256": digest(score)}},
            "metrics": [{"group": "Registered checks", "name": "Graded ordering", "detail": "Split fixed in advance",
                         "candidate": {"value": {"source": "score", "pointer": "/correct"},
                                       "denominator": {"source": "score", "pointer": "/registered"}},
                         "gate": {"operator": ">=", "target": .75, "display": "At least 75%"}}],
            "audio": {"selection": "Frozen examples", "examples": [{"id": "test", "reference": "<sample>",
                      "tracks": [{"path": sample.name, "label": "Stock", "sha256": digest(sample)}]}]}}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(spec))
    result = tmp_path / "report"
    build = report_builder()
    build(manifest, result, tmp_path)
    html = (result / "index.html").read_text()
    published = (result / "results.json").read_text()
    assert "28/66" in html and "&lt;sample&gt;" in html and "Component gate missed" in html
    assert "unpublished receipt material" not in html + published
    assert sample.name not in html + published and score.name not in html + published
    assert 'data-observatory-state="api/training-state"' in (result / "training.html").read_text()
    assert (result / "observatory-app.js").is_file()
    copied = result / "audio/example-01-01.wav"
    assert copied.read_bytes() == sample.read_bytes()
    score.write_text('{}')
    with pytest.raises(ValueError, match="Unexpected SHA-256"):
        build(manifest, tmp_path / "corrupt", tmp_path)
    assert not (tmp_path / "corrupt").exists()


def test_keyed_share_link_requires_preview_authentication_and_its_origin(tmp_path, monkeypatch):
    test_utils = pytest.importorskip("aiohttp.test_utils")
    script = Path(__file__).resolve().parents[1] / "experiments/sophon-voice/presentation/serve_lab.py"
    monkeypatch.syspath_prepend(str(script.parent))
    spec = util.spec_from_file_location("voice_evaluation_lab", script)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)

    report = tmp_path / "report"
    report.mkdir()
    (report / "index.html").write_text("Voice evaluation")
    (report / "results.json").write_text('{"examples": []}')
    (report / "training.html").write_text("Old training export")
    (report / "observatory-app.js").write_text("Old Observatory script")
    key_file = tmp_path / "key"
    key = "test-preview-share-key-with-url-safe-characters"
    key_file.write_text(key)
    key_file.chmod(0o600)
    origin = "https://preview.example.com"
    config = SimpleNamespace(report=report, state=tmp_path / "state", port=20870, share_origin=origin,
                             share_key_file=key_file, talker="ws://127.0.0.1:20871/tts", ollama="http://127.0.0.1:11434")

    async def check():
        async with test_utils.TestClient(test_utils.TestServer(module.app(config))) as client:
            headers = {"Host": "preview.example.com", "Origin": origin}
            async with client.post("/api/preview-share", headers=headers) as response:
                assert response.status == 401
            async with client.get("/api/training-state", headers=headers) as response:
                assert response.status == 401
            async with client.get("/lab.html?example=directed", headers=headers) as response:
                assert response.status == 200
                assert 'name="next"' in await response.text()
                assert response.headers["Cache-Control"] == "private, no-store"
            async with client.get("/results.json", headers=headers) as response:
                assert response.status == 401
            destination = "/lab.html?example=directed%2Fa#training-setup"
            async with client.post("/preview", headers=headers, data={"key": key, "next": destination},
                                   allow_redirects=False) as response:
                assert response.status == 303
                assert response.headers["Location"] == destination
            for unsafe in ("//example.com", "https://example.com", "/\\example.com", "/api/training-state"):
                async with client.post("/preview", headers=headers, data={"key": key, "next": unsafe},
                                       allow_redirects=False) as response:
                    assert response.status == 400
            async with client.post("/preview?view=training", headers=headers, data={"key": key}, allow_redirects=False) as response:
                assert response.status == 303
                assert response.headers["Location"] == "/training.html"
                cookie = response.cookies[module.SHARE_COOKIE]
                assert cookie["secure"] and cookie["httponly"]
                assert not cookie["max-age"] and not cookie["expires"]
            headers["Cookie"] = f"{cookie.key}={cookie.value}"
            async with client.get("/training.html", headers=headers) as response:
                assert response.status == 200
                assert await response.text() == module.training_page()
            async with client.get("/observatory-app.js", headers=headers) as response:
                assert response.status == 200
                assert await response.read() == (module.OBSERVATORY_STATIC / "app.js").read_bytes()
            async with client.get("/api/preview-share", headers=headers) as response:
                assert await response.json() == {"available": True}
            async with client.post("/api/preview-share", headers={**headers, "Origin": "https://other.example.com"}) as response:
                assert response.status == 403
            async with client.post("/api/preview-share?view=training", headers=headers) as response:
                assert response.status == 200
                assert (await response.json())["url"] == f"{origin}/preview?view=training#{key}"
                assert response.headers["Cache-Control"] == "private, no-store"

        async with test_utils.TestClient(test_utils.TestServer(module.app(config))) as restarted:
            headers.pop("Cookie")
            async with restarted.post("/preview?view=training", headers=headers, data={"key": key},
                                      allow_redirects=False) as response:
                assert response.status == 303
                assert response.cookies[module.SHARE_COOKIE].value == cookie.value

    asyncio.run(check())


def test_shared_training_state_preserves_progress_without_exposing_local_jobs(monkeypatch):
    pytest.importorskip("aiohttp")
    directory = Path(__file__).resolve().parents[1] / "experiments/sophon-voice/presentation"
    monkeypatch.syspath_prepend(str(directory))
    from training_mirror import shared_state

    snapshot = {"version": 7, "time": 100,
                "curricula": [{"id": "phosphor-voice", "running": ["fit"], "remaining_seconds": 360,
                               "stages": [{"id": "train", "status": "running", "eta_seconds": 360, "workflows": ["fit"],
                                           "eta_kind": "revised-estimate", "left_seconds": 330, "over_estimate": False,
                                           "estimated_workflow": "fit"},
                                          {"id": "earlier", "status": "running", "eta_kind": "estimate-elapsed",
                                           "left_seconds": 0, "over_estimate": True}]},
                              {"id": "other-training", "stages": []}],
                "workflows": {"fit": {"id": "fit", "curriculum": "phosphor-voice", "done": 25, "total": 60,
                                      "status": "running", "resources": ["gpu:0", "path:/eval/private", "port:20871"],
                                      "log": [[100, "Training from /eval/private, password=sample"],
                                              [101, "Share /training.html#preview-key=" + "x" * 40]]},
                              "private-job": {"id": "private-job", "curriculum": "other-training"}},
                "resources": {"time": 96, "ports": [{"port": 20871, "address": "127.0.0.1", "command": "private"},
                                        {"port": 11434, "command": "unrelated"}]},
                "sources": [{"command": "private"}]}
    state = shared_state(snapshot)
    assert [curriculum["id"] for curriculum in state["curricula"]] == ["phosphor-voice"]
    assert state["curricula"][0]["stages"] == snapshot["curricula"][0]["stages"]
    assert state["workflows"]["fit"]["done"] == 25
    assert state["workflows"]["fit"]["log"] == [[100, "Training from [local path] [redacted]"],
                                                [101, "Share /training.html#preview-key=[redacted]"]]
    assert state["workflows"]["fit"]["resources"] == ["gpu:0", "port:20871"]
    assert list(state["workflows"]) == ["fit"] and not state["sources"]
    assert state["resources"]["ports"] == [{"port": 20871, "address": "Local service"}]
    assert state["resources"]["time"] == 96
