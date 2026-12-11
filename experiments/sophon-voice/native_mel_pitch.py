"""Move high-quefrency pitch detail in the original Talker log-mel input."""

from hashlib import sha256

import numpy as np
from scipy.fft import dct
import torch
from torchaudio.functional import melscale_fbanks


class MelPitch:
    """Shift harmonic detail in the pseudo-cepstrum while retaining low coefficients."""

    def __init__(self, device):
        # The original reference front end uses Slaney-normalized 80-band log magnitude.
        sample_rate, fft_size = 24000, 1920
        basis = melscale_fbanks(fft_size // 2 + 1, 0., sample_rate / 2, 80, sample_rate,
                                norm="slaney", mel_scale="slaney").T.contiguous().numpy()
        self.filter_sha256 = sha256(basis.tobytes()).hexdigest()
        basis = basis.astype(np.float64)
        self.analysis = torch.as_tensor(dct(np.linalg.pinv(basis), axis=0, norm="ortho"), device=device, dtype=torch.float32)
        self.synthesis = torch.as_tensor(dct(basis, axis=1, norm="ortho"), device=device, dtype=torch.float32)
        self.quefrency = torch.arange(basis.shape[1], device=device, dtype=torch.float32)
        # Keep the spectral envelope below 2 ms, with a transition out to 2.4 ms.
        edge = ((self.quefrency - .002 * sample_rate) / (.0004 * sample_rate)).clamp(0, 1)
        self.lifter = (.5 - .5 * torch.cos(torch.pi * edge))[None, :, None]

    def __call__(self, speech_feat, semitones):
        cepstrum = self.analysis @ speech_feat.float()
        source = cepstrum * self.lifter
        ratio = torch.exp2(semitones[:, None].float() / 12)
        locations = self.quefrency[None, :, None] * ratio
        final = cepstrum.shape[1] - 1
        lower = locations.floor().long().clamp(0, final - 1)
        fraction = (locations - lower).clamp(0, 1)
        moved = torch.lerp(source.gather(1, lower), source.gather(1, lower + 1), fraction)
        moved = torch.where(locations <= final, moved * ratio, 0.)
        delta = self.synthesis @ (self.lifter * (moved - source))
        return speech_feat + delta.to(speech_feat)
