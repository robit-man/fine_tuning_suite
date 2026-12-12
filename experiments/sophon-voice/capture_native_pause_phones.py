"""Capture offline phone posteriors for the admitted pause-training waveforms."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_pause_interior import supplemental_clocks
from native_pause_support import bound_clocks, read_pcm, RATE


def convolution_clock(kernels, strides):
    """Return the input sample stride and receptive field of the acoustic encoder."""
    stride, field = 1, 1
    for kernel, hop in zip(kernels, strides, strict=True):
        field += (kernel - 1) * stride
        stride *= hop
    return stride, field


def capture(args):
    import torch
    from torchaudio.functional import resample
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("Phone capture requires one broker-scoped accelerator")
    cap = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(cap)
    torch.set_num_threads(2)
    primary, stock, reviewed, _, _ = bound_clocks(args)
    extra, extra_rows, _, _, _ = supplemental_clocks(args, primary)
    model_receipt = read_pinned(args.model_manifest, args.model_manifest_sha256)
    model_dir = args.model_manifest.with_name("phone-model")
    for entry in model_receipt["files"]:
        path = model_dir / entry["name"]
        if path.stat().st_size != entry["size"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Phone model asset changed: {entry['name']}")
    model = Wav2Vec2ForCTC.from_pretrained(model_dir, local_files_only=True, use_safetensors=True,
                                           torch_dtype=torch.float16).eval().cuda()
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir, local_files_only=True)
    stride, field = convolution_clock(model.config.conv_kernel, model.config.conv_stride)
    vocabulary = {int(index): symbol for symbol, index in
                  read_pinned(model_dir / "vocab.json", next(item["sha256"] for item in model_receipt["files"]
                                                           if item["name"] == "vocab.json")).items()}
    blank = model.config.pad_token_id
    if set(vocabulary) != set(range(model.config.vocab_size)) or vocabulary[blank] != "<pad>":
        raise ValueError("Unexpected phone or blank vocabulary")
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    audio_rows = [(row, stock[row["parent"]], "primary") for row in reviewed]
    audio_rows.extend((row, extra[row["parent"]], "supplemental") for row in extra_rows)
    results = []
    phone_counts = Counter()
    input_rate = extractor.sampling_rate
    with torch.inference_mode():
        for done, (row, original, cohort) in enumerate(audio_rows, 1):
            key = row["parent"]
            path = Path(row["playback"]["file"])
            checksum = digest(path)
            pcm = read_pcm(path)
            if checksum != original["waveform_sha256"] or len(pcm) != original["replay_samples"]:
                raise ValueError(f"Phone teacher input differs from the original Talker replay: {key}")
            wav = resample(torch.from_numpy(pcm.astype(np.float32) / 32768), RATE, input_rate)
            features = extractor(wav.numpy(), sampling_rate=input_rate, return_tensors="pt").input_values
            posteriors = model(features.to(device="cuda", dtype=torch.float16)).logits[0].float().softmax(-1).cpu().numpy()
            expected = (len(wav) - field) // stride + 1
            if posteriors.shape != (expected, len(vocabulary)) or not np.isfinite(posteriors).all():
                raise ValueError(f"Unexpected phone lattice for {key}")
            output = args.out / f"{key}.safetensors"
            save_file({"posterior": posteriors}, str(output))
            phone_counts.update(vocabulary[n] for n in posteriors.argmax(axis=1) if n != blank)
            results.append({"case": key, "cohort": cohort, "pcm_sha256": checksum, "frames": expected,
                            "posterior_sha256": digest(output)})
            print(f"progress {done}/{len(audio_rows)} {key}", flush=True)
    pins = ("registration", "stock", "source", "ctc", "whisper_plan", "whisper", "supplemental")
    write_json(args.out / "summary.json", {
        "scope": "Offline acoustic phone evidence from training captures only",
        "teacher_sha256": args.model_manifest_sha256, "source_sha256": digest(Path(__file__)),
        "input_sha256": {name: getattr(args, f"{name}_sha256") for name in pins},
        "device": args.gpu, "precision": "float16 logits with float32 posterior",
        "input_rate": input_rate, "input_stride": stride, "input_receptive_field": field, "blank_id": blank,
        "vocabulary": vocabulary, "predicted_phone_frames": phone_counts, "rows": results,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("stock", "registration", "ctc", "whisper-plan", "whisper", "supplemental", "model-manifest"):
        cli.add_argument(f"--{name}", type=Path, required=True)
        cli.add_argument(f"--{name}-sha256", required=True)
    for name in ("voice", "source"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    cli.set_defaults(split="train")
    capture(cli.parse_args())
