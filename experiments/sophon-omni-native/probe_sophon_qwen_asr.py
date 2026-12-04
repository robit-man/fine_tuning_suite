"""Compare three frozen acoustic paths through the trained native Qwen ASR connector."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import soundfile
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn import functional as F
from transformers import AutoFeatureExtractor, AutoTokenizer

from probe_audio_representation import DONOR_SHA256, QWEN_META, QWEN_REVISION, RATE, check_sha, load_sophon, sha_file
from probe_sophon_qwen_affine import MANIFEST_SHA
from training_suite.evals.audio_bridge import word_error_rate
from training_suite.models.acoustic_input import encode_qwen_waveform
from training_suite.models.backplane import load_cuda_backplane
from training_suite.training.acoustic_projection import load_acoustic_connector
from training_suite.training.omni_encoder_bridge import load_omni_audio_encoder_from_gguf

GPU = "GPU-fc9d264d-8a20-bf8c-eb72-72a6dcbdaf2a"
ALLOCATOR_MIB = 15200
NATIVE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
NATIVE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
CHECKPOINT_HISTORY_SHA = "c9294e53981d371b205a70825d1467e47b3ecdeed3ab7e06399459cfb78dda44"
CONNECTOR_SHA = "d7521872c82db350bc8b0079ce6118d8a97f1d1142839fa3ca85658f904fce9d"
CONNECTOR_CONFIG_SHA = "0b697c885e817f6138269fe72e64aa61fee34fe6da4f4c4e4258d13859f021f5"
AFFINE_SHA = "cbac91dbe2aef8cf49c847982609b646d12ad72b4e353101877effc4ad50e99d"
AFFINE_CONFIG_SHA = "0bbd96edd96534f45b8e7715d6f3c87298a58163eaaf36343285441956a69d21"
NATIVE_EXTRA = {
    "generation_config.json": "835fffe355c9438e7a25be099b3fccaa98350b83451f9fd2d99512e74f1ade48",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
ROW_COUNT = 24
MAX_NEW_TOKENS = 120
SEED = 42
MESSAGES = [{"role": "user", "content": "What words were spoken in this audio?"}]
ARMS = ("qwen", "sophon_affine", "equal_blend")


@dataclass(frozen=True)
class Example:
    id: str
    sha256: str
    path: Path
    samples: int
    reference: str
    prior: dict


def _json_file(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def frozen_examples(manifest: Path, checkpoint_history: Path) -> tuple[list[Example], dict]:
    check_sha(manifest, MANIFEST_SHA)
    check_sha(checkpoint_history, CHECKPOINT_HISTORY_SHA)
    previous = _json_file(checkpoint_history)
    settings = previous["training"]["provenance"]
    if previous["prompt"] != MESSAGES or settings["model_revision"] != NATIVE_REVISION:
        raise ValueError("native prompt or model differs from the original run")
    if len(previous["training"]["steps"]) != 5000:
        raise ValueError("expected the 5,000-step native connector training receipt")
    with manifest.open(encoding="utf-8") as stream:
        validation = [row for line in stream if (row := json.loads(line))["split"] == "validation"]
    if len(validation) != 512:
        raise ValueError("unexpected validation count in the pinned corpus")
    originals = previous["validation_transcription"]["after"][:ROW_COUNT]
    if len(originals) != ROW_COUNT:
        raise ValueError("the original connector receipt is missing its matched decodes")
    media = (manifest.parent / "audio").resolve(strict=True)
    result = []
    for row, original in zip(validation[:ROW_COUNT], originals, strict=True):
        if row["transcript"] != original["reference"]:
            raise ValueError("validation order differs from the original 24 controls")
        path = Path(row["audio"]).resolve(strict=True)
        if path.parent != media or path.name != f"{row['id']}.flac":
            raise ValueError("validation audio escaped the pinned media tree")
        check_sha(path, row["sha256"])
        result.append(Example(row["id"], row["sha256"], path, row["frames"], row["transcript"], original))
    if len({item.sha256 for item in result}) != ROW_COUNT:
        raise ValueError("the matched validation prefix repeats a waveform")
    return result, settings


def verify_model(model: Path, manifest: Path) -> dict:
    model = model.resolve(strict=True)
    record = _json_file(manifest)["hub"][NATIVE_MODEL]
    if model.name != NATIVE_REVISION or record["revision"] != NATIVE_REVISION:
        raise ValueError("unexpected native Qwen language snapshot")
    receipts = {name: check_sha(model / name, digest) for name, digest in NATIVE_EXTRA.items()}
    for name, info in record["sha256_inventory"].items():
        file = model / name
        expected = info["sha256"]
        if file.stat().st_size != info["size"]:
            raise ValueError(f"native Qwen model manifest size differs for {name}")
        if file.suffix == ".safetensors":
            if not file.is_symlink() or file.resolve().name != expected:
                raise ValueError(f"native Qwen shard is not the pinned content-addressed blob for {name}")
            receipts[name] = expected
        else:
            receipts[name] = check_sha(file, expected)
    return {"revision": NATIVE_REVISION, "artifacts_sha256": receipts,
            "weight_verification": "pinned content-addressed blob IDs and byte lengths"}


def load_mapper(path: Path, device):
    check_sha(path / "affine.safetensors", AFFINE_SHA)
    check_sha(path / "affine_config.json", AFFINE_CONFIG_SHA)
    config = _json_file(path / "affine_config.json")
    with safe_open(path / "affine.safetensors", framework="pt", device="cpu") as weights:
        if weights.metadata()["lineage_sha256"] != config["lineage_sha256"]:
            raise ValueError("affine weights do not match the pinned fit lineage")
    mapper = torch.nn.Linear(896, 1280)
    mapper.load_state_dict(load_file(path / "affine.safetensors", device="cpu"), strict=True)
    return mapper.to(device=device, dtype=torch.float32).requires_grad_(False).eval(), config


def read_waveform(example: Example):
    samples, rate = soundfile.read(example.path, dtype="float32")
    if samples.shape != (example.samples,) or rate != RATE:
        raise ValueError("decoded held-out audio differs from the pinned frame count or sample rate")
    return samples


def qwen_features(waveform, extractor, encoder):
    """Capture both boundaries in one stock forward while keeping the original baseline intact."""
    pre = []
    lens = []
    boundary = encoder.proj1.register_forward_pre_hook(lambda _module, args: pre.append(args[0]))
    length_hook = encoder.register_forward_pre_hook(
        lambda _module, _args, kwargs: lens.extend(kwargs["feature_lens"].tolist()), with_kwargs=True,
    )
    try:
        before_proj2 = encode_qwen_waveform(waveform, extractor, encoder)
    finally:
        length_hook.remove()
        boundary.remove()
    if len(pre) != 1 or len(lens) != 1:
        raise ValueError("expected a single native Qwen feature span")
    return pre[0], before_proj2, lens[0]


def original_gelu_projection(encoder, pre_proj1):
    weight = encoder.proj1.weight
    return F.gelu(encoder.proj1(pre_proj1.to(device=weight.device, dtype=weight.dtype)), approximate="none")


def aligned_sophon_features(waveform, processor, encoder, frames: int):
    native = processor.audio_features([waveform])
    if native["audio_values"].shape[0] != 1:
        raise ValueError("the pinned validation probe expects single native Sophon chunks")
    parameter = next(encoder.parameters())
    mel = native["audio_values"].to(parameter)
    lens = native["audio_lens"].to(parameter.device)
    hidden = encoder(mel, audio_len=lens).last_hidden_state[0]
    extra = hidden.shape[0] - frames
    if hidden.shape[1] != 896 or not 0 <= extra <= 2:
        raise ValueError("Sophon time support differs beyond the native right-padding allowance")
    return hidden[:frames], extra, int(lens[0])


def timed(device, operation, *args):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter_ns()
    result = operation(*args)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return result, (perf_counter_ns() - start) / 1e6


def frontends(args, settings, device):
    donor = args.qwen_snapshot.resolve(strict=True)
    if donor.name != QWEN_REVISION:
        raise ValueError("expected the pinned Qwen Omni donor config")
    donor_metadata = {name: check_sha(donor / name, digest) for name, digest in QWEN_META.items()}
    check_sha(args.qwen_gguf, DONOR_SHA256)
    extractor = AutoFeatureExtractor.from_pretrained(donor, local_files_only=True)
    extractor_sha = hashlib.sha256(extractor.to_json_string().encode()).hexdigest()
    if extractor_sha != settings["feature_extractor"]["processor_sha256"]:
        raise ValueError("frozen donor preprocessor differs from the original validation control")
    qwen, qwen_report = load_omni_audio_encoder_from_gguf(
        args.qwen_gguf, omni_source=str(donor), dtype=torch.bfloat16, device=str(device),
    )
    processor, sophon, sophon_report = load_sophon(args.sophon_thinker, args.sophon_source, args.source_manifest)
    sophon = sophon.to(device=device, dtype=torch.bfloat16)
    mapper, affine = load_mapper(args.mapper, device)
    fitted_source = affine["models"]["sophon"]
    for key in ("checkpoint_revision", "source_revision", "raw_tensor_sha256", "raw_tensor_count",
                "feature_extractor_sha256"):
        if sophon_report[key] != fitted_source[key]:
            raise ValueError(f"the Sophon encoder differs from the fitted affine's source for {key}")
    if (qwen_report["mapped_parameter_tensors"] != 525
            or affine["models"]["qwen"]["gguf_sha256"] != DONOR_SHA256
            or affine["source_manifest_sha256"] != MANIFEST_SHA):
        raise ValueError("the Qwen capture or the corpus differs from the pinned affine fit")
    check_sha(args.connector / "bridge.safetensors", CONNECTOR_SHA)
    check_sha(args.connector / "bridge_config.json", CONNECTOR_CONFIG_SHA)
    bridge = load_acoustic_connector(args.connector, device=str(device), dtype=torch.float32)
    bridge.requires_grad_(False)
    provenance = {
        "qwen_audio": {**qwen_report, "model_revision": QWEN_REVISION, "sha256": DONOR_SHA256,
                       "metadata_sha256": donor_metadata, "feature_extractor_sha256": extractor_sha},
        "sophon_audio": sophon_report,
        "mapper": {"sha256": AFFINE_SHA, "config_sha256": AFFINE_CONFIG_SHA, "lineage_sha256": affine["lineage_sha256"]},
        "connector": {"sha256": CONNECTOR_SHA, "config_sha256": CONNECTOR_CONFIG_SHA, "training_steps": 5000},
    }
    return extractor, qwen, processor, sophon, mapper, bridge, provenance


@torch.inference_mode()
def compare(example: Example, device, extractor, qwen, processor, sophon, mapper, bridge, backend=None):
    waveform = read_waveform(example)
    (qpre, qpost, qmel), qwen_ms = timed(device, qwen_features, waveform, extractor, qwen)
    check = original_gelu_projection(qwen, qpre)
    if not torch.equal(check, qpost):
        raise ValueError("explicit Qwen proj1/GELU differs from the stock before-proj2 capture")
    length = qpre.shape[0]
    (source, trim, smel), sophon_ms = timed(device, aligned_sophon_features, waveform, processor, sophon, length)
    if not 0 <= smel - qmel <= 16:
        raise ValueError("the inputs differ by more than one native Sophon mel padding step")
    mapped, mapper_ms = timed(device, lambda: mapper(source.float()))
    if qpre.shape != qpost.shape or qpre.shape != mapped.shape or mapped.shape[1] != 1280:
        raise ValueError("the native and mapped feature spans disagree in length or width")
    sophon_post, sophon_proj_ms = timed(device, original_gelu_projection, qwen, mapped)
    blended, blend_proj_ms = timed(device, lambda: original_gelu_projection(qwen, (qpre.float() + mapped) * 0.5))
    row = {
        "id": example.id, "audio_sha256": example.sha256, "samples": example.samples, "reference": example.reference,
        "qwen_mel_frames": qmel, "sophon_mel_frames": smel, "qwen_frames": length, "sophon_frames_raw": length + trim,
        "sophon_right_padding_frames_removed": trim, "qwen_proj1_explicit_equals_stock": True,
        "timing_ms": {"qwen_encoder": qwen_ms, "sophon_encoder": sophon_ms, "sophon_affine": mapper_ms,
                      "sophon_qwen_proj1_gelu": sophon_proj_ms, "blend_and_qwen_proj1_gelu": blend_proj_ms},
        "arms": {},
    }
    for name, features in zip(ARMS, (qpost, sophon_post, blended), strict=True):
        if not bool(torch.isfinite(features).all()):
            raise ValueError("nonfinite connector input in the paired ASR probe")
        span = bridge(features[None].float())
        audio_tokens = int(span.attention_mask.sum())
        if audio_tokens != length or span.embeddings.shape[-1] != 2560:
            raise ValueError("the trained connector changed the native acoustic token span")
        receipt = {"audio_tokens": audio_tokens, "connector_input_width": features.shape[1],
                   "native_language_width": span.embeddings.shape[-1]}
        if backend is not None:
            packed = backend.pack(MESSAGES, span)
            tokens, decode_ms = timed(device, lambda: backend.generate(packed, max_new_tokens=MAX_NEW_TOKENS)[0])
            hypothesis = backend.tokenizer.decode(tokens, skip_special_tokens=True)
            receipt.update(
                prompt_tokens=int(packed.attention_mask.sum()), generation_tokens=int(tokens.numel()),
                transcription=hypothesis, word_error_rate=word_error_rate(example.reference, hypothesis),
                decode_ms=decode_ms,
            )
            if name == "qwen":
                receipt["original_control_exact_decode_match"] = hypothesis == example.prior["transcription"]
                receipt["original_control_wer"] = example.prior["word_error_rate"]
        row["arms"][name] = receipt
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu-preflight", "gpu"))
    for flag in ("manifest", "checkpoint-history", "model", "sophon-thinker", "sophon-source", "source-manifest",
                 "qwen-snapshot", "qwen-gguf", "connector", "mapper", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    is_gpu = args.mode == "gpu"
    device = torch.device("cuda:0" if is_gpu else "cpu")
    if is_gpu:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU or torch.cuda.device_count() != 1:
            raise ValueError(f"expected the exact broker GPU2 lease for {GPU}")
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(ALLOCATOR_MIB * 1024**2 / total, 0)

    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    data, previous = frozen_examples(args.manifest, args.checkpoint_history)
    if torch.__version__ != previous["feature_extractor"]["torch"]:
        raise ValueError("PyTorch build differs from the original BF16 audio control")
    if version("transformers") != previous["feature_extractor"]["transformers"]:
        raise ValueError("Transformers version differs from the original audio control")
    native = verify_model(args.model, args.source_manifest)
    extractor, qwen, processor, sophon, mapper, bridge, provenance = frontends(args, previous, device)
    if is_gpu:
        backend, attention = load_cuda_backplane(args.model)
        backend.model.requires_grad_(False)
        torch.cuda.synchronize(device)
        _save(args.out / "ready.json", {"cuda_device": GPU, "allocator_mib": ALLOCATOR_MIB, "weights_loaded": True})
    else:
        backend, attention = None, None
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        tokenizer.apply_chat_template(MESSAGES, tokenize=False, add_generation_prompt=True)
    identity = {
        "schema": "robit.sophon-qwen-native-asr-affine-probe.v1", "mode": args.mode, "seed": SEED,
        "native_model": native, "attention": attention, "prompt": MESSAGES, "generation": {"greedy": True,
                                                                                           "max_new_tokens": 120},
        "manifest_sha256": MANIFEST_SHA, "original_control_sha256": CHECKPOINT_HISTORY_SHA,
        "ordered_ids": [sample.id for sample in data], "ordered_audio_sha256": [sample.sha256 for sample in data],
        "provenance": provenance, "probe_sha256": sha_file(Path(__file__)),
        "source_revision": os.environ.get("SOPHON_QWEN_ASR_CODE_REVISION"),
        "toolchain": {"torch": torch.__version__, **{name: version(name) for name in ("transformers", "gguf", "soundfile")}},
        "alignment": "full recordings; keep native Qwen sequence length; drop only Sophon right padding",
        "blend": "arithmetic mean in float32 before stock Qwen proj1 and exact GELU",
        "dtypes": {"towers_and_qwen_proj1": "bfloat16", "mapper_blend_and_trained_connector": "float32"},
        "timing": "sequential wall time including processor and CUDA synchronization for each measured stage",
    }
    _save(args.out / "inputs.json", identity)
    rows = []
    for number, example in enumerate(data, 1):
        row = compare(example, device, extractor, qwen, processor, sophon, mapper, bridge, backend)
        _save(args.out / f"row-{number:02d}.json", row)
        rows.append(row)
        print(f"{number}/{ROW_COUNT} {example.id} {row['qwen_frames']} native tokens", flush=True)
    summary = {
        "count": len(rows), "all_original_projection_matches": True,
        "all_native_audio_token_counts_match": all(len({arm["audio_tokens"] for arm in row["arms"].values()}) == 1
                                                   for row in rows),
        "sophon_padding_frames_removed": sum(row["sophon_right_padding_frames_removed"] for row in rows),
        "mean_stage_ms": {key: sum(row["timing_ms"][key] for row in rows) / len(rows)
                          for key in rows[0]["timing_ms"]},
    }
    if is_gpu:
        summary["macro_wer"] = {name: sum(row["arms"][name]["word_error_rate"] for row in rows) / len(rows)
                                for name in ARMS}
        summary["original_control_reproduced_exact_decodes"] = sum(
            row["arms"]["qwen"]["original_control_exact_decode_match"] for row in rows
        )
        summary["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 1024**2
        summary["cuda_peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 1024**2
    _save(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
