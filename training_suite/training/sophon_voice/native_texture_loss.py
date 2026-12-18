"""Differentiable matched-source spectral texture and periodicity on native PCM."""

import torch
from torch.nn import functional as F

RATE = 24000
HOP = 480
RESOLUTIONS = (512, 1024, 2048)
BANDS = ((25,110),(110,300),(300,1000),(1000,3000),(3000,6000),(6000,10000),(10000,12001))


def frame_rms(waveform):
    pcm = waveform.reshape(-1).float()
    padded = F.pad(pcm[None,None], (HOP//2,HOP//2), mode='constant')[0,0]
    frames = padded.unfold(0,HOP,HOP)[:(len(pcm)+HOP-1)//HOP]
    return frames.square().mean(-1).clamp_min(1e-12).sqrt()


def spectral_texture(waveform):
    """Relative spectral envelopes and flatness on a shared 20 ms native clock."""
    pcm = waveform.reshape(-1).float()
    count = (len(pcm) + HOP - 1) // HOP
    features = []
    for size in RESOLUTIONS:
        window = torch.hann_window(size, device=pcm.device, dtype=pcm.dtype)
        spectrum = torch.stft(pcm,n_fft=size,hop_length=HOP,window=window,
                              center=True,pad_mode='constant',return_complex=True)[..., :count]
        power = spectrum.abs().square().clamp_min(1e-10)
        frequency = torch.arange(power.shape[0],device=pcm.device)*RATE/size
        total = power[frequency>=25].sum(0).clamp_min(1e-10)
        for low,high in BANDS:
            band = power[(frequency>=low)&(frequency<high)]
            features.append(10.*(band.sum(0)/total).clamp_min(1e-8).log10())
        for low,high in ((300,3000),(3000,10000)):
            band = power[(frequency>=low)&(frequency<high)]
            features.append((10./torch.log(pcm.new_tensor(10.)))*(band.log().mean(0)-band.mean(0).log()))
    # Suppress measurement variance from minor natural phoneme timing shifts.
    return F.avg_pool1d(torch.stack(features)[None],3,stride=1,padding=1,count_include_pad=False)[0]


def periodic_correlation(waveform, pitch):
    """Measure waveform periodicity at the independently supported F0."""
    pcm = waveform.reshape(-1).float()
    frames = (len(pcm)+HOP-1)//HOP
    if pitch.ndim != 1 or pitch.numel()!=frames:
        raise ValueError('Texture pitch and original PCM must share the native frame clock')
    samples = torch.arange(-HOP,HOP,device=pcm.device)[None,:] + torch.arange(frames,device=pcm.device)[:,None]*HOP
    local = pcm[samples.clamp(0,len(pcm)-1)]
    delayed = samples.float() - RATE/pitch.float().clamp_min(75.)[:,None]
    delayed = delayed.clamp(0,len(pcm)-1)
    lower = delayed.floor().long();upper=(lower+1).clamp_max(len(pcm)-1)
    fraction = delayed-lower.float()
    previous = torch.lerp(pcm[lower],pcm[upper],fraction)
    local=local-local.mean(-1,keepdim=True);previous=previous-previous.mean(-1,keepdim=True)
    denominator=(local.square().sum(-1)*previous.square().sum(-1)).clamp_min(1e-16).sqrt()
    return ((local*previous).sum(-1)/denominator).clamp(-1.,1.)


def matched_texture_losses(waveform, pitch, texture, periodicity, texture_mask, voiced_mask):
    """Measure actual source-relative texture without a global noise target."""
    observed = spectral_texture(waveform)
    if observed.shape != texture.shape or texture_mask.shape != observed.shape[-1:]:
        raise ValueError('Original native texture target clock changed')
    if texture_mask.any():
        # Normalize dB scales so spectral and periodicity terms have comparable
        # bounded magnitudes. Use both voiced and genuinely unvoiced regions.
        spectral = F.smooth_l1_loss(observed[:,texture_mask]/10., texture[:,texture_mask]/10.)
    else:
        spectral = observed.sum()*0.
    correlation = periodic_correlation(waveform,pitch)
    if periodicity.shape != correlation.shape or voiced_mask.shape != correlation.shape:
        raise ValueError('Original native periodicity target clock changed')
    harmonic = F.smooth_l1_loss(correlation[voiced_mask],periodicity[voiced_mask]) if voiced_mask.any() else correlation.sum()*0.
    return spectral,harmonic
