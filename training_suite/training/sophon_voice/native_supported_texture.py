"""Source-supported acoustic texture, with preservation of unrecorded bandwidth."""

import torch
from torch.nn import functional as F

from .native_texture_loss import BANDS, HOP, RATE, RESOLUTIONS, spectral_texture


def partitioned_texture(waveform, cutoff):
    """Measure supported and complementary spectral shape on the native clock.

    A recording with a hard frequency cutoff cannot supervise the missing
    spectrum. The complementary features describe the original native output
    and serve as a preservation target. Full-band sources retain the original
    spectral texture implementation exactly.
    """
    if cutoff >= RATE // 2 + 1:
        supported = spectral_texture(waveform)
        return (supported, torch.zeros_like(supported),
                torch.ones(supported.shape[0], dtype=torch.bool, device=waveform.device),
                torch.zeros(supported.shape[0], dtype=torch.bool, device=waveform.device))
    pcm = waveform.reshape(-1).float()
    count = (len(pcm) + HOP - 1) // HOP
    features = [[], []]
    masks = [[], []]
    for size in RESOLUTIONS:
        window = torch.hann_window(size, device=pcm.device, dtype=pcm.dtype)
        spectrum = torch.stft(pcm, n_fft=size, hop_length=HOP, window=window,
                              center=True, pad_mode='constant', return_complex=True)[..., :count]
        power = spectrum.abs().square().clamp_min(1e-10)
        frequency = torch.arange(power.shape[0], device=pcm.device) * RATE / size
        native = frequency >= 25
        regions = ((frequency < cutoff) & native, (frequency >= cutoff) & native)
        totals = (power[regions[0]].sum(0).clamp_min(1e-10), power[native].sum(0).clamp_min(1e-10))
        for region, total, output, mask in zip(regions, totals, features, masks, strict=True):
            for low, high in BANDS:
                select = region & (frequency >= low) & (frequency < high)
                present = bool(select.any())
                output.append(10. * (power[select].sum(0) / total).clamp_min(1e-8).log10()
                              if present else power.new_zeros(count))
                mask.append(present)
            for low, high in ((300, 3000), (3000, 10000)):
                select = region & (frequency >= low) & (frequency < high)
                present = int(select.sum()) >= 2
                band = power[select]
                output.append((10. / torch.log(pcm.new_tensor(10.))) * (band.log().mean(0) - band.mean(0).log())
                              if present else power.new_zeros(count))
                mask.append(present)
    result = [F.avg_pool1d(torch.stack(values)[None], 3, stride=1, padding=1, count_include_pad=False)[0]
              for values in features]
    return (*result, *(torch.tensor(mask, dtype=torch.bool, device=pcm.device) for mask in masks))


def supported_texture_losses(waveform, cutoff, data):
    """Match recorded spectral regions and preserve unknown source frequencies."""
    observed, complementary, supported, unsupported = partitioned_texture(waveform, cutoff)
    if (not torch.equal(supported, data['supported_mask']) or not torch.equal(unsupported, data['unsupported_mask'])):
        raise ValueError('Measured source-supported frequency mask changed')
    voiced = data['voiced_mask']
    unvoiced = data['texture_mask'] & ~voiced
    terms = [F.smooth_l1_loss(observed[supported][:, mask] / 10.,
                             data['supported_reference'][supported][:, mask] / 10.)
             for mask in (voiced, unvoiced) if mask.any()]
    texture = torch.stack(terms).mean() if terms else waveform.sum() * 0.
    active = data['texture_mask']
    preserve = (F.smooth_l1_loss(complementary[unsupported][:, active] / 10.,
                                 data['unsupported_original'][unsupported][:, active] / 10.)
                if unsupported.any() and active.any() else waveform.sum() * 0.)
    return texture, preserve
