"""Score digest-bound waveform catalogs against the bundled Phosphor speaker."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median
import wave

import numpy as np
import onnxruntime as ort
from safetensors.torch import load_file
import torch
from torchaudio.compliance.kaldi import fbank
from torchaudio.functional import resample

from audit_opening_breath import digest, read_pinned, write_json


def enrollment_vector(path):
    vector = load_file(path)["spk.en"].float().numpy().reshape(-1)
    norm = np.linalg.norm(vector)
    if vector.shape != (192,) or not np.isfinite(norm) or norm == 0:
        raise ValueError("the enrolled voice must use the original CAM++ embedding")
    return vector / norm


def embeds(session, path):
    name, = [item.name for item in session.get_inputs()]
    with wave.open(str(path), "rb") as reader:
        if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (24000, 1, 2):
            raise ValueError(f"expected native-rate signed PCM in {path}")
        values = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2").astype(np.float32) / 32768
    waveform = resample(torch.from_numpy(values)[None], 24000, 16000)
    features = fbank(waveform, num_mel_bins=80, dither=0, sample_frequency=16000)
    features -= features.mean(0, keepdim=True)
    vector, = session.run(None, {name: features[None].numpy()})
    vector = vector.reshape(-1)
    norm = np.linalg.norm(vector)
    if vector.shape != (192,) or not np.isfinite(norm) or norm == 0:
        raise ValueError(f"invalid speaker embedding for {path}")
    return vector / norm


def run(args):
    if torch.cuda.is_available():
        raise RuntimeError("the pinned enrollment scorer requires explicit CPU execution")
    if digest(args.speaker_model) != args.speaker_model_sha256 or digest(args.voice) != args.voice_sha256:
        raise ValueError("the speaker model or baked enrollment changed")
    entry = read_pinned(args.catalog, args.catalog_sha256)
    cases = entry["cases"]
    if not cases or len({item["id"] for item in cases}) != len(cases):
        raise ValueError("use a complete catalog with unique case IDs")
    torch.set_num_threads(2)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.speaker_model), sess_options=options, providers=["CPUExecutionProvider"])
    enrollment = enrollment_vector(args.voice)
    rows = []
    metrics = defaultdict(list)
    base = args.catalog.parent.resolve()
    for item in cases:
        path = (base / item["file"]).resolve(strict=True)
        if not path.is_relative_to(base) or digest(path) != item["waveform_sha256"]:
            raise ValueError(f"speaker score waveform differs from the registered audio for {item['id']}")
        score = float(embeds(session, path) @ enrollment)
        metrics[item["arm"]].append(score)
        rows.append({"id": item["id"], "arm": item["arm"], "waveform_sha256": item["waveform_sha256"],
                     "enrollment_cosine": score})
    write_json(args.out, {
        "scope": "Direct CAM++ similarity to the original baked English speaker vector.",
        "catalog_sha256": args.catalog_sha256, "speaker_model_sha256": args.speaker_model_sha256,
        "voice_sha256": args.voice_sha256, "onnxruntime": ort.__version__,
        "arms": {arm: {"samples": len(values), "median_enrollment_cosine": median(values)}
                 for arm, values in metrics.items()},
        "rows": rows,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "speaker-model", "voice", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("catalog", "speaker-model", "voice"):
        parser.add_argument(f"--{name}-sha256", required=True)
    run(parser.parse_args())
