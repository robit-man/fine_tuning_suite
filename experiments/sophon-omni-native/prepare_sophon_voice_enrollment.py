"""Prepare a balanced decoder prompt and a three-recording speaker centroid."""

import argparse
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import onnxruntime
import soundfile as sf
import torch
import torchaudio
from sophon_realtime.clone import from_clip
from torch.nn import functional as F
from torchaudio.compliance.kaldi import fbank

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--frontend", type=Path, required=True)
parser.add_argument("--reference", type=Path, action="append", required=True)
args = parser.parse_args()
root, frontend, references = args.out, args.frontend, args.reference
if len(references) != 3:
    parser.error("provide --reference for each of three recordings")
root.mkdir(mode=0o700, parents=True, exist_ok=False)
sample_rate = 24000
window = sample_rate * 4
fade = int(sample_rate * 0.04)
torch.set_num_threads(2)
options = onnxruntime.SessionOptions()
options.intra_op_num_threads = 2
speaker = onnxruntime.InferenceSession(
    str(frontend / "campplus.onnx"),
    sess_options=options,
    providers=["CPUExecutionProvider"],
)


def load(path):
    values, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = torch.from_numpy(np.ascontiguousarray(values.mean(axis=1)))
    return (
        torchaudio.functional.resample(mono, rate, sample_rate)
        if rate != sample_rate
        else mono
    )


def segment(signal):
    step = sample_rate // 50
    chunks = signal[: signal.numel() // step * step].reshape(-1, step)
    rms = chunks.square().mean(dim=-1).sqrt()
    voiced = (rms >= max(float(rms.max()) * 0.10, 0.0015)).float()
    onset = torch.nonzero(voiced).flatten()
    if onset.numel() == 0:
        raise ValueError("reference has no measurable active audio")
    start = max(0, (int(onset[0]) - 4) * step)
    end = min(signal.numel(), (int(onset[-1]) + 5) * step)
    selected = signal
    offset = 0
    if signal.numel() > window:
        frames = window // step
        accumulated = F.pad(voiced.cumsum(0), (1, 0))
        scores = accumulated[frames:] - accumulated[:-frames]
        # Prefer windows containing speech and quiet cut points at their two ends.
        scores = scores - 0.25 * (
            voiced[: len(scores)] + voiced[frames - 1 : frames - 1 + len(scores)]
        )
        offset = int(scores.argmax()) * step
        selected = signal[offset : offset + window]
    active = signal[start:end]
    level = active.square().mean().sqrt().clamp_min(1e-4)
    selected = selected * (0.075 / level)
    selected = selected.clamp(-0.95, 0.95)
    return selected, active, offset


def voice_vector(signal):
    audio = torchaudio.functional.resample(signal, sample_rate, 16000).unsqueeze(0)
    rows = fbank(audio, num_mel_bins=80, dither=0, sample_frequency=16000)
    rows = rows - rows.mean(dim=0, keepdim=True)
    output = speaker.run(
        None, {speaker.get_inputs()[0].name: rows.unsqueeze(0).numpy()}
    )[0]
    return F.normalize(torch.from_numpy(output).reshape(1, -1), dim=-1)


regions = []
segments = []
vectors = []
for path in references:
    signal = load(path)
    clip, active, offset = segment(signal)
    vectors.append(voice_vector(active))
    segments.append(clip)
    regions.append(
        {
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "original_s": signal.numel() / sample_rate,
            "prompt_start_s": offset / sample_rate,
            "prompt_s": clip.numel() / sample_rate,
            "speaker_evidence_s": active.numel() / sample_rate,
        }
    )

blend = torch.linspace(0, 1, fade)
combined = segments[0]
for excerpt in segments[1:]:
    combined = torch.cat(
        (
            combined[:-fade],
            combined[-fade:] * (1 - blend) + excerpt[:fade] * blend,
            excerpt[fade:],
        )
    )
voice_prompt = root / "combined-reference.wav"
sf.write(voice_prompt, combined.numpy(), sample_rate, subtype="PCM_16")
with torch.inference_mode():
    profile = from_clip(str(voice_prompt), str(frontend))
    speaker_rows = torch.cat(vectors)
    profile["embedding"] = F.normalize(speaker_rows.mean(dim=0, keepdim=True), dim=-1)
assert all(bool(torch.isfinite(value).all()) for value in profile.values())
assert profile["speech_token"].shape[1] >= 116
assert profile["speech_feat"].shape[1] == profile["speech_token"].shape[1] * 2
payload = root / "conditioning.pt"
torch.save(profile, payload)
result = {
    "samples": regions,
    "combined_prompt_s": combined.numel() / sample_rate,
    "combined_prompt_sha256": sha256(voice_prompt.read_bytes()).hexdigest(),
    "conditioning_sha256": sha256(payload.read_bytes()).hexdigest(),
    "speaker_method": "Equal-weight normalized mean of three independently extracted CAM++ embeddings",
    "pairwise_speaker_cosine": (speaker_rows @ speaker_rows.T).tolist(),
    "embedding_cosine_to_each_reference": (profile["embedding"] @ speaker_rows.T)[
        0
    ].tolist(),
    "tensors": {key: list(value.shape) for key, value in profile.items()},
}
(root / "conditioning.json").write_text(json.dumps(result, indent=2) + "\n")
print(
    json.dumps(
        {
            key: result[key]
            for key in (
                "combined_prompt_s",
                "pairwise_speaker_cosine",
                "embedding_cosine_to_each_reference",
            )
        }
    )
)
