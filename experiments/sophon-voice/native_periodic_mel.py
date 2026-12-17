"""Control pitch-synchronous periodic detail in a positive native mel projection."""

from hashlib import sha256

import numpy as np
from scipy.fft import dct
import torch
from torchaudio.functional import melscale_fbanks

from native_mel_pitch import periodic_lifter


class PeriodicMel:
    """Change periodic contrast while preserving the relative mel endpoint."""

    def __init__(self, device):
        self.sample_rate = 24000
        fft_size = 1920
        bins = fft_size // 2 + 1
        basis = melscale_fbanks(
            bins, 0., self.sample_rate / 2, 80, self.sample_rate,
            norm='slaney', mel_scale='slaney',
        ).T.contiguous().cpu().numpy()
        self.filter_sha256 = sha256(basis.tobytes()).hexdigest()
        self.basis = torch.as_tensor(basis, device=device, dtype=torch.float32)
        self.row_mass = self.basis.sum(1).clamp_min(1e-12)[None, :, None]
        columns = basis.sum(0)
        supported = np.flatnonzero(columns > 1e-12)
        nearest = supported[np.abs(np.arange(bins)[:, None] - supported).argmin(axis=1)]
        self.nearest = torch.as_tensor(nearest, device=device, dtype=torch.long)
        self.inverse_weights = self.basis.T / self.basis.sum(0).clamp_min(1e-12)[:, None]
        transform = dct(np.eye(bins, dtype=np.float32), axis=0, norm='ortho')
        self.analysis = torch.as_tensor(transform, device=device, dtype=torch.float32)
        self.synthesis = self.analysis.T.contiguous()
        self.quefrency = torch.arange(bins, device=device, dtype=torch.float32)
        edge = ((self.quefrency - .002 * self.sample_rate) / (.0004 * self.sample_rate)).clamp(0., 1.)
        self.lifter = (.5 - .5 * torch.cos(torch.pi * edge))[None, :, None]

    def reconstruct(self, mel):
        magnitude = torch.exp(mel.float()).clamp_min(1e-9)
        estimate = (self.inverse_weights @ (magnitude / self.row_mass)).clamp_min(1e-8)
        estimate = estimate[:, self.nearest]
        # Positive, frame-local inverse. Relative reprojection below cancels
        # the inverse approximation at the zero-control endpoint.
        for _ in range(8):
            projected = (self.basis @ estimate).clamp_min(1e-9)
            factor = (self.inverse_weights @ (magnitude / projected)).clamp(.25, 4.)
            estimate = (estimate * factor).clamp_min(1e-8)[:, self.nearest]
        return estimate

    def __call__(self, speech_feat, semitones, *, pitch_hz, contrast_db):
        if pitch_hz.shape != semitones.shape or contrast_db.shape != pitch_hz.shape:
            raise ValueError('Positive projection requires the original ready frame geometry')
        spectrum = self.reconstruct(speech_feat)
        cepstrum = self.analysis @ torch.log(spectrum)
        source = cepstrum * self.lifter * periodic_lifter(self.quefrency, pitch_hz, self.sample_rate)
        ratio = torch.exp2(semitones[:, None].float() / 12.)
        locations = self.quefrency[None, :, None] * ratio
        final = cepstrum.shape[1] - 1
        lower = locations.floor().long().clamp(0, final - 1)
        fraction = (locations - lower).clamp(0, 1)
        moved = torch.lerp(source.gather(1, lower), source.gather(1, lower + 1), fraction)
        moved = torch.where(locations <= final, moved * ratio, 0.)
        gain = torch.exp(contrast_db[:, None].float() * (np.log(10.) / 20.))
        delta = self.synthesis @ (self.lifter * (gain * moved - source))
        limit = 12. * np.log(10.) / 20.
        projected = (self.basis @ spectrum).clamp_min(1e-9)
        changed = (self.basis @ (spectrum * torch.exp(delta.clamp(-limit, limit)))).clamp_min(1e-9)
        correction = torch.log(changed) - torch.log(projected)
        active = (semitones != 0.) | (contrast_db != 0.)
        return torch.where(active[:, None], speech_feat + correction.to(speech_feat), speech_feat)
