from hashlib import sha256
from importlib import util
import json
from pathlib import Path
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
    copied = result / "audio/example-01-01.wav"
    assert copied.read_bytes() == sample.read_bytes()
    score.write_text('{}')
    with pytest.raises(ValueError, match="Unexpected SHA-256"):
        build(manifest, tmp_path / "corrupt", tmp_path)
    assert not (tmp_path / "corrupt").exists()
