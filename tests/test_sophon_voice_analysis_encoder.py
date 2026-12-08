import hashlib
import json
from pathlib import Path
import wave

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file

from training_suite.training.sophon_voice import analysis_encoder as encoder


def _write(path: Path, payload: dict) -> str:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def capture(tmp_path):
    source = {"sample_rate_hz": 24000, "decoder_steps": 2, "model": {"revision": "fixture"},
              "upstream_commit": "source", "voice_sha256": "voice"}
    _write(tmp_path / "source.json", source)
    weights = tmp_path / "normalization.safetensors"
    mean = torch.linspace(-.2, .3, 5120)
    scale = torch.linspace(.5, 1.5, 5120)
    save_file({"mu": mean, "sd": scale}, str(weights))
    audit = tmp_path / "audit.json"
    _write(audit, {
        "model": source["model"], "source_revision": "source", "conditioning": {"sha256": "voice"},
        "representation": {"native_latent_width": 5120, "sample_rate_hz": 24000},
        "assets": {"talker220/model.safetensors": {"sha256": encoder.sha256(weights)}},
    })
    rows = []
    for group in range(3):
        for index in range(2):
            key = f"native-{group:02d}-variant-{index}"
            count = 5 + group + index
            samples = encoder.frame_boundary_samples(torch.tensor(count)).item()
            pulse = (torch.arange(samples).float() * (.02 + .003 * group)).sin()
            wav, replay = (tmp_path / f"{key}{tail}.wav" for tail in ("", "-replay"))
            with wave.open(str(wav), "wb") as stream:
                stream.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                stream.writeframes((pulse * 4000).short().numpy().tobytes())
            replay.write_bytes(wav.read_bytes())
            latent = tmp_path / f"{key}.safetensors"
            frames = mean + scale * torch.linspace(-.2 + group / 10, .3, count)[:, None]
            save_file({"frames": frames}, str(latent))
            rows.append({
                "id": key, "audio_seconds": samples / 24000, "latent_shape": list(frames.shape),
                "native_replay_exact": True, "latent_sha256": encoder.sha256(latent),
                "waveform_sha256": encoder.sha256(wav), "replay_sha256": encoder.sha256(replay),
            })
    summary = _write(tmp_path / "summary.json", {"rows": rows, "completed": 6, "planned": 6, "replay_exact": 6})
    return tmp_path, summary, audit, weights


def test_native_frames_keep_the_exact_cadence():
    count = 14
    endpoint = encoder.frame_boundary_samples(torch.tensor(count)).item()
    waveform = torch.linspace(-.1, .1, endpoint)
    features = encoder.native_features(waveform)
    assert features.shape == (count, 8 * 81)
    row_mask = features[:, -8:].bool()
    assert row_mask.sum(dim=-1).tolist() == [8] * 6 + [6] + [8] * 5 + [6, 8]
    assert row_mask[6].tolist() == [True, True, False, False, True, True, True, True]
    assert row_mask[12].tolist() == [True] * 6 + [False, False]
    assert torch.count_nonzero(features[:, :640].reshape(count, 8, 80)[~row_mask]) == 0
    with pytest.raises(ValueError, match="native 24 kHz frame cadence"):
        encoder.native_features(waveform[:-1])


def test_read_only_admits_complete_byte_exact_pairs(capture):
    root, summary, audit_path, weights = capture
    audit = json.loads(audit_path.read_text())
    mean, scale = encoder.native_scale(weights, audit)
    pairs, rejected, _ = encoder.read_native_pairs(root, summary, audit, mean, scale, .01)
    assert len(pairs) == 6 and not rejected
    torch.testing.assert_close(pairs[0].target[:, 0], torch.linspace(-.2, .3, 5))
    train, heldout = encoder.group_split(pairs, 1, 7)
    assert set(pair.group for pair in train).isdisjoint(pair.group for pair in heldout)
    assert sorted(len(rows) for rows in (train, heldout)) == [2, 4]

    missing = json.loads((root / "summary.json").read_text())
    missing["planned"] += 1
    changed = _write(root / "summary.json", missing)
    with pytest.raises(ValueError, match="complete terminal capture"):
        encoder.read_native_pairs(root, changed, audit, mean, scale, .01)
    missing["planned"] -= 1
    changed = _write(root / "summary.json", missing)
    (root / "native-00-variant-0-replay.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="native replay artifact digest"):
        encoder.read_native_pairs(root, changed, audit, mean, scale, .01)


def test_resume_reproduces_model_and_optimizer_and_freezes_native_scale(capture):
    root, summary, audit, weights = capture
    common = dict(device=torch.device("cpu"), heldout_groups=1, width=8, batch_size=2, seed=258)
    full = encoder.fit(root, summary, audit, weights, root / "full", epochs=2, **common)
    part = encoder.fit(root, summary, audit, weights, root / "resumed", epochs=1, **common)
    resumed = encoder.fit(root, summary, audit, weights, root / "resumed", epochs=2, resume=True, **common)
    assert part["epochs_completed"] == 1
    assert resumed["epochs_completed"] == full["epochs_completed"] == 2
    assert resumed["metrics"]["normalized_mse"] == full["metrics"]["normalized_mse"]
    assert resumed["metrics"]["train_interpolation_mse"] == full["metrics"]["train_interpolation_mse"]
    first = torch.load(root / "full" / "checkpoint.pt", weights_only=True)
    second = torch.load(root / "resumed" / "checkpoint.pt", weights_only=True)
    assert first["contract"] == second["contract"]
    assert all(torch.equal(first["model"][name], value) for name, value in second["model"].items())
    for key, state in first["optimizer"]["state"].items():
        assert all(torch.equal(value, second["optimizer"]["state"][key][name]) for name, value in state.items())
    mean, scale = encoder.native_scale(weights, json.loads(audit.read_text()))
    assert torch.equal(second["model"]["mean"], mean)
    assert torch.equal(second["model"]["scale"], scale)
    with pytest.raises(ValueError, match="changed on resume"):
        encoder.fit(root, summary, audit, weights, root / "resumed", epochs=3, resume=True, **{**common, "seed": 22})
