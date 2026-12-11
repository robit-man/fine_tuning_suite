import hashlib
import json
import wave

import pytest

from training_suite.evals.sophon_voice import build_listening_packet
from training_suite.training.sophon_voice.audit import sha256, tensor_inventory, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import read_panel


def test_inventory_reads_shape_and_dtype_without_materializing_arrays(tmp_path):
    numpy = pytest.importorskip("numpy")
    from safetensors.numpy import save_file

    weights = tmp_path / "test.safetensors"
    save_file({"head": numpy.zeros((2, 3), dtype=numpy.float32)}, str(weights))
    assert tensor_inventory(weights) == {"head": {"shape": [2, 3], "dtype": "F32"}}


def test_speech_asset_verification_uses_pinned_conditioning_voice(tmp_path):
    voice = tmp_path / "voices/chelsie.safetensors"
    voice.parent.mkdir()
    voice.write_bytes(b"pinned clone")
    weights = tmp_path / "talker.safetensors"
    weights.write_bytes(b"original talker")
    audit = {"assets": {"talker.safetensors": {"sha256": sha256(weights)},
                        "voices/chelsie.safetensors": {"sha256": hashlib.sha256(b"published voice").hexdigest()}},
             "conditioning": {"sha256": sha256(voice)}}
    verify_speech_assets(tmp_path, audit)

    voice.write_bytes(b"published voice")
    with pytest.raises(ValueError, match="chelsie.safetensors"):
        verify_speech_assets(tmp_path, audit)


def test_panel_requires_content_pin_and_valid_native_tags(tmp_path):
    path = tmp_path / "panel.json"
    path.write_text(json.dumps([["test-1", "en", "[breath] I see it now."]]))
    pinned = hashlib.sha256(path.read_bytes()).hexdigest()
    assert read_panel(path, pinned)[0][0] == "test-1"
    path.write_text(json.dumps([["test-1", "en", "[unknown] I see it now."]]))
    with pytest.raises(ValueError, match="digest changed"):
        read_panel(path, pinned)
    with pytest.raises(ValueError):
        read_panel(path, sha256(path))


def test_blind_packet_keeps_failed_cases_and_checks_wav_digests(tmp_path):
    pytest.importorskip("numpy")
    arms = [tmp_path / "reference", tmp_path / "candidate"]
    panel = [["trial-a", "en", "Breathe slowly."], ["trial-b", "en", "[sigh] That's all right."]]
    for index, arm in enumerate(arms):
        arm.mkdir()
        rows = []
        for identifier, language, _ in panel:
            row = {"id": identifier, "lang": language}
            if index == 1 and identifier == "trial-b":
                row["error"] = "SophonSpeechError"
            else:
                audio = arm / f"{identifier}.wav"
                with wave.open(str(audio), "wb") as stream:
                    stream.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
                    stream.writeframes(b"\x00\x01" * 480)
                row.update(wav_sha256=sha256(audio), ttfa_ms=100 + index, xrt=0.5, max_inter_chunk_ms=30)
            rows.append(row)
        (arm / "renders.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    output = tmp_path / "listen"
    report = build_listening_packet(*arms, panel, output, 42)
    assert report["reference"]["completed"] == 2 and report["candidate"]["completed"] == 1
    assert report["listen_pairs"] == 1 and report["missing_pairs"] == ["trial-b"]
    assert "reference" not in (output / "index.html").read_text()
    (arms[0] / "trial-a.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest changed"):
        build_listening_packet(*arms, panel, tmp_path / "second", 42)
