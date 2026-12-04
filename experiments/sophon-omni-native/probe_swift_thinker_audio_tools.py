"""Replay held-out native tool turns with Sophon's upstream Transformers Thinker."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from probe_sophon_thinker_audio_tools import parse_message, probe_rounds


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def runner(model, processor, wav: Path):
    import numpy as np
    import torch

    pcm = subprocess.check_output([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(wav), "-ac", "1",
        "-ar", "16000", "-f", "f32le", "pipe:1",
    ])
    features = processor.audio_features([np.frombuffer(pcm, dtype="<f4")])
    token_count, = features.pop("tokens_per_clip")
    features = {key: value.to("cuda:0") for key, value in features.items()}
    audio_marker = processor.tokenizer.convert_ids_to_tokens(model.config.audio_token_index)
    if not audio_marker or processor.tokenizer.convert_tokens_to_ids(audio_marker) != model.config.audio_token_index:
        raise ValueError("Thinker checkpoint and tokenizer disagree on the audio marker")

    @torch.inference_mode()
    def request_round(messages, tools):
        native = []
        for message in messages:
            if isinstance(message["content"], list):
                parts = message["content"]
                if len(parts) != 1 or parts[0]["type"] != "input_audio":
                    raise ValueError("expected one audio-only user input")
                native.append({**message, "content": audio_marker * token_count})
            else:
                native.append(message)
        prompt = processor.tokenizer.apply_chat_template(native, tools=tools, tokenize=False, add_generation_prompt=True)
        ids = processor.tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt").to("cuda:0")
        if int((ids == model.config.audio_token_index).sum()) != token_count:
            raise ValueError("native prompt did not retain the exact audio token span")
        started = time.monotonic()
        output = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=240, **features,
        )[0, ids.shape[1]:]
        elapsed = 1_000 * (time.monotonic() - started)
        text = processor.tokenizer.decode(output, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        message = {"role": "assistant", "content": text}
        stop_ids = model.generation_config.eos_token_id
        stop_ids = stop_ids if isinstance(stop_ids, list) else [stop_ids]
        finish = "stop" if len(output) and output[-1].item() in stop_ids else "length"
        record = {"elapsed_ms": elapsed, "response": {"message": message, "finish_reason": finish},
                  "usage": {"prompt_tokens": ids.shape[1], "completion_tokens": len(output), "acoustic_positions": token_count}}
        try:
            visible, calls = parse_message(message)
            record.update(visible_text=visible, native_calls=[asdict(call) for call in calls])
        except ValueError as exc:
            record["invalid_native_output"] = str(exc)
        return record

    return request_round


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "upstream-finetune", "fixtures", "out", "ready"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--variant", choices=("stock", "unmerged", "mixed"), required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int, default=15_200)
    args = parser.parse_args()
    manifest = args.fixtures / "manifest.json"
    if digest(manifest) != args.manifest_sha256:
        parser.error("frozen spoken and nonverbal fixture inventory hash does not match")
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
        parser.error("a single broker-scoped GPU UUID is required")
    rows = json.loads(manifest.read_text())["rows"]
    for row in rows:
        for name in ("audio", "scenario"):
            if digest(args.fixtures / row[f"{name}_file"]) != row[f"{name}_sha256"]:
                parser.error(f"fixture hash mismatch for {row['id']} {name}")

    import torch

    sys.path.insert(0, str(args.upstream_finetune.resolve(strict=True)))
    from sophon_swift.modeling_duplexjev import DuplexJevForConditionalGeneration
    from sophon_swift.processing import SophonRealtimeProcessor

    if torch.cuda.device_count() != 1:
        parser.error("the Thinker control requires one CUDA device")
    limit = args.cuda_memory_limit_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < limit <= 1:
        parser.error("allocator limit must fit the scoped GPU")
    torch.cuda.set_per_process_memory_fraction(limit, device=0)
    torch.manual_seed(42)
    thinker = args.model.resolve(strict=True)
    model, loading = DuplexJevForConditionalGeneration.from_pretrained(
        thinker, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="eager", output_loading_info=True,
    )
    missing = set(loading.get("missing_keys", ()))
    if model.config.text_config.tie_word_embeddings:
        model.language_model.tie_weights()
        if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
            raise RuntimeError("the native Qwen language head is not tied to the loaded embedding")
        missing.discard("language_model.lm_head.weight")
    if missing or any(loading.get(key) for key in ("unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Thinker checkpoint does not exactly match the pinned native graph: {loading}")
    if any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise RuntimeError("the Thinker did not load entirely on CUDA")
    model.eval()
    processor = SophonRealtimeProcessor.from_pretrained(str(thinker), config=model.config, local_files_only=True)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    args.ready.write_text("ready\n")
    scored = []
    for row in rows:
        wav = args.fixtures / row["audio_file"]
        scenario = json.loads((args.fixtures / row["scenario_file"]).read_text())
        report = probe_rounds(runner(model, processor, wav), args.variant, wav.read_bytes(), scenario)
        report["runtime"] = "pinned Sophon Swift Transformers Thinker, BF16 CUDA, eager attention, native text-only output"
        result_file = args.out / f"{row['id']}.json"
        result_file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        scored.append({"id": row["id"], "passed": report["passed"], "report_sha256": digest(result_file)})
    summary = {"fixture_manifest_sha256": args.manifest_sha256, "variant": args.variant, "cases": scored,
               "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved(0) / 1024**2}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"variant": args.variant, "passed": sum(row["passed"] for row in scored), "total": len(scored)}))


if __name__ == "__main__":
    main()
