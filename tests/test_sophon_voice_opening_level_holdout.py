import sys
from pathlib import Path
import wave

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from audit_opening_breath import digest, read_pinned
from score_opening_level_holdout import stage


@pytest.mark.parametrize("edited", [True, False])
def test_opening_comparison_keeps_untouched_pcm_from_same_render(tmp_path, edited):
    def write_audio(name, amplitude):
        path = tmp_path / name
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            audio.writeframes(amplitude.to_bytes(2, "little") * 40)
        return {"file": path.name, "wav_sha256": digest(path)}

    source = {
        "stock": write_audio("repeated-stock.wav", 120),
        "causal": write_audio("candidate.wav", 20),
    }
    if edited:
        source["same-render-stock"] = write_audio("same-render-stock.wav", 100)
    panel = {"cases": [{"id": "reply", "language": "en", "reference": "Right.",
                        "role": "opening", "cohort": "fresh"}]}
    trace = {"rows": [{"id": "reply", "applied": int(edited), "same_render_scope_bit_exact": edited}]}
    rendered = {"rows": [{"id": "reply", "reference": "Right.", "arms": source}]}
    stage(tmp_path, panel, trace, rendered)
    catalog_path = tmp_path / "whisper-catalog.json"
    mapping_path = tmp_path / "lexical-pairs.json"
    mapped = read_pinned(mapping_path, digest(mapping_path))["rows"][0]["pair"]
    catalog = {case["id"]: case for case in read_pinned(catalog_path, digest(catalog_path))["cases"]}
    assert catalog[mapped["exact-stock"]]["file"] == ("same-render-stock.wav" if edited else "candidate.wav")
    assert catalog[mapped["stock-repeat"]]["file"] == "repeated-stock.wav"
    assert len(catalog) == (3 if edited else 2)
