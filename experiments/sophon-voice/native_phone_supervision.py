"""Frozen acoustic phone targets on the original PCM word clock."""

import torch
from torch.nn import functional as F
from torchaudio.functional import resample

from audit_opening_breath import digest, read_pinned


def phone_teacher(path, receipt):
    from transformers import Wav2Vec2ForCTC

    model_dir = path.parent / "phone-model"
    for entry in receipt["files"]:
        file = model_dir / entry["name"]
        if file.stat().st_size != entry["size"] or digest(file) != entry["sha256"]:
            raise ValueError(f"The phonetic teacher changed: {entry['name']}")
    config = read_pinned(model_dir / "preprocessor_config.json",
                         next(row["sha256"] for row in receipt["files"] if row["name"] == "preprocessor_config.json"))
    if config["sampling_rate"] != 16000 or config["do_normalize"] is not True:
        raise ValueError("Expected the pinned normalized 16 kHz phone teacher")
    return Wav2Vec2ForCTC.from_pretrained(model_dir, local_files_only=True, use_safetensors=True).eval().requires_grad_(False)


def posterior(model, signal):
    samples = resample(signal, 24000, 16000)
    samples = (samples - samples.mean()) / (samples.var(correction=0) + 1e-7).sqrt()
    return model(samples[None]).logits[0].float().log_softmax(dim=-1)


def word_phone_mask(frame_count, intervals, stride, receptive_field):
    """Select phone-frame centers inside half-open original 24 kHz word spans."""
    centers = (2 * stride * torch.arange(frame_count, device=intervals.device) + receptive_field - 1) * 24000
    bounds = intervals * (2 * 16000)
    return ((centers >= bounds[:, :1]) & (centers < bounds[:, 1:])).any(dim=0)


def retention_kl(predicted, target):
    """Keep the original distribution over phones and the CTC blank."""
    return F.kl_div(predicted, target, log_target=True, reduction="batchmean")
