from pathlib import Path

import pytest


def test_fixed_window_paired_pitch_prefixes_are_exact(monkeypatch):
    torch = pytest.importorskip('torch')
    pytest.importorskip('torchaudio')
    scripts = Path(__file__).resolve().parents[1] / 'experiments/sophon-voice'
    monkeypatch.syspath_prepend(str(scripts))
    from native_paired_pitch_model import CausalPitchEncoder, PairedMelPitch
    from native_paired_pitch_streaming import streaming_pitch_control, strict_control_precision

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(42)
        encoder = CausalPitchEncoder(hidden=16).eval()
        mapper = PairedMelPitch(hidden=24).eval()
        with torch.no_grad():
            mapper.output.weight.normal_(0., .02)
            mel = torch.randn(1, 80, 39) - 4.
            command = 8. * torch.sin(torch.arange(39)[None, None] * .15)
            full, pitch, voice = streaming_pitch_control(encoder, mapper, mel, command, tile=8)
            for end in (1, 7, 14, 15, 16, 22, 23, 31, 38):
                partial, p, v = streaming_pitch_control(encoder, mapper, mel[..., :end],
                                                        command[..., :end], tile=8)
                torch.testing.assert_close(partial, full[..., :end], atol=0, rtol=0)
                torch.testing.assert_close(p, pitch[..., :end], atol=0, rtol=0)
                torch.testing.assert_close(v, voice[..., :end], atol=0, rtol=0)
            zero, _, _ = streaming_pitch_control(encoder, mapper, mel, torch.zeros_like(command), tile=8)
            torch.testing.assert_close(zero, mel, atol=0, rtol=0)
            with strict_control_precision():
                p, v = encoder.estimate(encoder(mel))
                reference = mapper(mel, p, v, command)
            torch.testing.assert_close(full, reference, atol=1e-4, rtol=0)
    finally:
        torch.set_num_threads(previous_threads)
