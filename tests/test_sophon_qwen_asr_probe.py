from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def probe(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-omni-native"
    monkeypatch.syspath_prepend(str(scripts))
    return run_path(str(scripts / "probe_sophon_qwen_asr.py"))


def test_sophon_alignment_removes_only_a_bounded_right_tail(probe):
    processor = SimpleNamespace(audio_features=lambda _: {
        "audio_values": torch.empty(1, 128, 432),
        "audio_lens": torch.tensor([432]),
    })
    states = torch.arange(54 * 896, dtype=torch.float32).reshape(1, 54, 896)

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.parameter = torch.nn.Parameter(torch.empty(1))

        def forward(self, mel, *, audio_len):
            assert mel.shape == (1, 128, 432) and audio_len.tolist() == [432]
            return SimpleNamespace(last_hidden_state=states)

    align = probe["aligned_sophon_features"]
    actual, tail, mel_frames = align(None, processor, Encoder(), 52)
    assert (tail, mel_frames) == (2, 432)
    torch.testing.assert_close(actual, states[0, :52])
    for bad in (51, 55):
        with pytest.raises(ValueError, match="right-padding"):
            align(None, processor, Encoder(), bad)
