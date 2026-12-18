"""Differentiable native packet-phase envelope objective on actual original PCM."""

from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F
from scipy import signal

RATE = 24000
HOP = 480
PERIOD = 16


@lru_cache(maxsize=128)
def _filter_and_clock(samples, fft_size, band):
    sos = signal.butter(3, band, btype='bandpass', fs=RATE, output='sos')
    frequency = np.fft.rfftfreq(fft_size,1./RATE)
    _, transfer = signal.sosfreqz(sos,worN=frequency,fs=RATE)
    gain = torch.tensor(np.abs(transfer)**2,dtype=torch.float32)
    count = len(range(HOP//2,samples,HOP))
    clock = (np.arange(count)+.5)*2*np.pi/PERIOD
    design = np.column_stack((np.ones(count),np.linspace(-1,1,count),np.cos(clock),np.sin(clock)))
    projection = torch.tensor(np.linalg.pinv(design)[-2:],dtype=torch.float32)
    return gain, projection


def packet_phase_vector(waveform, band=(25,110)):
    """Approximate the independent zero-phase band-energy measurement, with gradients."""
    pcm = waveform.reshape(-1).float()
    if len(range(HOP//2,len(pcm),HOP)) < 2*PERIOD:
        return None
    padding = min(round(.32*RATE),len(pcm)-1)
    left = 2*pcm[0]-pcm[1:padding+1].flip(0)
    right = 2*pcm[-1]-pcm[-padding-1:-1].flip(0)
    padded = torch.cat((left,pcm,right))
    gain, projection = _filter_and_clock(len(pcm),len(padded),tuple(band))
    gain = gain.to(pcm.device)
    projection = projection.to(pcm.device)
    filtered = torch.fft.irfft(torch.fft.rfft(padded)*gain,n=len(padded))[padding:padding+len(pcm)]
    window = round(.018*RATE)
    power = F.pad(filtered.square()[None,None],(window//2,window-1-window//2),mode='reflect')
    energy = F.avg_pool1d(power[...,HOP//2:],kernel_size=window,stride=HOP)[0,0]
    level = 10*energy.clamp_min(1e-10).log10()
    if len(level)!=projection.shape[1]:
        raise ValueError('Differentiable packet phase feature clock changed')
    return projection@level


def packet_phase_loss(output, reference, bands=((25,110),(110,300))):
    """Match the original source phase coefficients rather than suppressing natural cadence."""
    terms = []
    for band in bands:
        prediction = packet_phase_vector(output,band)
        target = packet_phase_vector(reference,band)
        if prediction is not None and target is not None:
            terms.append(F.smooth_l1_loss(prediction,target.detach()))
    return torch.stack(terms).mean() if terms else output.sum()*0.
