"""Read the original DuplexJev turn probabilities on causal, labeled ICSI audio.

The fixed ICSI meeting partitions are inherited from the existing duplex
curriculum.  Each row retains its independent label, causal PCM digest,
checkpoint revision and full four-way teacher distribution.  This collector
runs a single next-token forward, with the original Sophon question and the
4B checkpoint's full acoustic length.  It can resume from completed rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import wave

import numpy as np


OPTIONS = ("finished, the assistant can reply", "not finished, still talking",
           "just a backchannel, not taking the turn", "hesitating or asking to wait")
LABELS = ("finished", "continuing", "backchannel", "waiting")
LETTERS = "ABCD"
RATE = 16000


def original_question(marker, tokens):
    key = "\x1f".join(["turn", "\x1e".join(OPTIONS), "0"])
    order = list(range(len(OPTIONS)))
    random.Random(int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big")).shuffle(order)
    question = "The user said: " + marker * tokens + "\n\nQuestion: Has the user finished speaking?\n\nOptions:\n"
    question += "\n".join(f"{letter}. {OPTIONS[index]}" for letter, index in zip(LETTERS, order))
    return question + "\n\nAnswer with only the letter of the correct option.", order


def causal_examples(receipt, inventory, *, partition, limit, seconds, pause_ms=200):
    tracks = {(row["meeting"], row["channel"]): row for row in json.loads(inventory.read_text())["tracks"]}
    registration = json.loads(receipt.read_text())
    rows = [row for row in registration["examples"] if row["split"] == partition]
    # A deterministic, balanced prefix is suitable for the initial pilot.
    groups = {kind: [row for row in rows if row["kind"] == kind] for kind in ("within_act_pause", "speaker_handoff")}
    for group in groups.values():
        random.Random(42).shuffle(group)
    if registration.get("preserve_class_counts"):
        selected = rows
    else:
        selected = [row for pair in zip(*groups.values()) for row in pair]
    for row in selected[:limit or None]:
        track = tracks[row["meeting"], row["channel"]]
        end_s = min(row["boundary_s"] + pause_ms / 1000, row["next_speech_s"], track["frames"] / RATE)
        end = round(end_s * RATE)
        start = max(0, end - round(seconds * RATE))
        with wave.open(str(inventory.parent / track["path"])) as audio:
            if audio.getparams()[:3] != (1, 2, RATE) or audio.getnframes() != track["frames"]:
                raise ValueError("headset does not match its pinned inventory")
            audio.setpos(start)
            pcm = audio.readframes(end - start)
        if not pcm or len(pcm) != 2 * (end - start):
            raise ValueError("incomplete causal audio window")
        identity = row["act_id"] + ":" + str(row["boundary_s"])
        if pause_ms != 200 or seconds != 6.:
            identity += f":{start}:{end}"
        yield {"id": identity, "partition": partition,
               "meeting": row["meeting"], "channel": row["channel"], "label": row["kind"],
               "start_sample": start, "end_sample": end, "checkpoint_delay_ms": round((end / RATE - row["boundary_s"]) * 1000, 3),
               "pcm_sha256": hashlib.sha256(pcm).hexdigest(), "headset_sha256": track["sha256"]}, pcm


def backchannel_examples(index, split, inventory, *, partition, limit):
    meetings = set(json.loads(split.read_text())["splits"][partition]["meetings"])
    tracks = {(row["meeting"], row["channel"]): row for row in json.loads(inventory.read_text())["tracks"]}
    rows = [row for row in json.loads(index.read_text())["rows"] if row["meeting"] in meetings
            and row["label"] == "backchannel" and (row["meeting"], row["channel"]) in tracks]
    random.Random(42).shuffle(rows)
    for row in rows[:limit or None]:
        track = tracks[row["meeting"], row["channel"]]
        start = max(0, round((row["start_s"] - .1) * RATE))
        end = min(track["frames"], round((row["end_s"] + .2) * RATE))
        with wave.open(str(inventory.parent / track["path"])) as audio:
            if audio.getparams()[:3] != (1, 2, RATE) or audio.getnframes() != track["frames"]:
                raise ValueError("backchannel source does not match its inventory")
            audio.setpos(start)
            pcm = audio.readframes(end - start)
        if not pcm or len(pcm) != 2 * (end - start):
            raise ValueError("truncated backchannel audio")
        yield {"id": row["act_id"] + ":backchannel", "partition": partition, "meeting": row["meeting"],
               "channel": row["channel"], "label": "backchannel", "start_sample": start, "end_sample": end,
               "pcm_sha256": hashlib.sha256(pcm).hexdigest(), "headset_sha256": track["sha256"]}, pcm


def natural_examples(receipt, inventory, *, partition, limit, seconds, delays):
    """Distill original teacher probabilities from independent natural training recordings."""
    if partition != "train":
        raise ValueError("unreviewed natural windows can only supply soft training supervision")
    recordings = {row["recording_id"]: row for row in json.loads(inventory.read_text())["files"]}
    candidates = [row for line in receipt.read_text().splitlines() if (row := json.loads(line))["split"] == partition]
    candidates = candidates[:limit or None]
    by_recording = {}
    for row in candidates:
        by_recording.setdefault(row["recording_id"], []).append(row)
    for recording_id, rows in by_recording.items():
        source = recordings[recording_id]
        path = inventory.parent / source["file"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != source["sha256"] or any(row["source_audio_sha256"] != digest for row in rows):
            raise ValueError(f"natural recording provenance changed: {recording_id}")
        pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-ar", str(RATE),
                                       "-ac", "1", "-f", "s16le", "pipe:1"])
        for row in rows:
            boundary = row["response_start_seconds"] - row["estimated_gap_seconds"]
            for delay in delays:
                end = min(len(pcm) // 2, round((boundary + delay / 1000) * RATE))
                start = max(0, round(row["context_start_seconds"] * RATE), end - round(seconds * RATE))
                window = pcm[start * 2:end * 2]
                if not window:
                    raise ValueError("empty natural causal prefix")
                identity = f"{recording_id}:{boundary:.4f}:{delay}"
                yield {"id": identity, "partition": partition, "meeting": recording_id,
                       "channel": "mono_mix", "label": "teacher_only", "window_kind": row["kind"],
                       "start_sample": start, "end_sample": end, "checkpoint_delay_ms": delay,
                       "pcm_sha256": hashlib.sha256(window).hexdigest(), "source_audio_sha256": digest}, window


def load_teacher(model_dir, source, threads, device="cpu"):
    import torch

    torch.set_num_threads(threads)
    sys.path.insert(0, str(source.resolve(strict=True)))
    from sophon_swift.modeling_duplexjev import DuplexJevForConditionalGeneration
    from sophon_swift.processing import SophonRealtimeProcessor

    model, loading = DuplexJevForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16, device_map={"": device},
        attn_implementation="eager", output_loading_info=True,
    )
    missing = set(loading.get("missing_keys", ()))
    if "language_model.lm_head.weight" in missing and model.language_model.config.tie_word_embeddings:
        if model.get_output_embeddings().weight is not model.get_input_embeddings().weight:
            raise RuntimeError("native language head was not tied to the loaded embedding")
        missing.remove("language_model.lm_head.weight")
    if missing or any(loading.get(key) for key in ("unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"incompatible original teacher checkpoint: {loading}")
    if not model.config.audio_full_length:
        raise RuntimeError("this collector expects the full-length 4B native acoustic encoder")
    model.eval()
    return model, SophonRealtimeProcessor.from_pretrained(str(model_dir), config=model.config, local_files_only=True)


def distribution(model, processor, pcm, *, capture_features=False, projected_capture=None, semantic_capture=None):
    import torch
    from sophon_swift.modeling_qwen3_asr_encoder import _get_feat_extract_output_lengths

    with torch.inference_mode():
        features = processor.audio_features([np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768])
        features.pop("tokens_per_clip")
        # Match the full-length path in Sophon's native MLX and vLLM engines:
        # ceil(real encoder frames / stack_factor), including the partial chunk.
        lengths = _get_feat_extract_output_lengths(features["audio_lens"], model.audio_tower.n_window)
        stack = model.config.stack_factor
        features["audio_token_len"] = (lengths + stack - 1) // stack
        count = int(features["audio_token_len"].sum())
        tokenizer = processor.tokenizer
        marker = tokenizer.convert_ids_to_tokens(model.config.audio_token_index)
        question, order = original_question(marker, count)
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=False)
        if int((ids == model.config.audio_token_index).sum()) != count:
            raise RuntimeError("teacher prompt lost its audio embeddings")
        device = model.get_input_embeddings().weight.device
        ids = ids.to(device)
        features = {key: value.to(device) for key, value in features.items()}
        captured = []
        def capture_encoder(_module, _inputs, output):
            captured.append(output.last_hidden_state[0, :int(lengths[0])].to(torch.float16).cpu().numpy())
        hook = model.audio_tower.register_forward_hook(capture_encoder) if capture_features else None
        projector_hook = None
        if projected_capture is not None:
            def capture_projector(_module, _inputs, output):
                projected_capture.append(output[0, :count].detach().cpu())
            projector_hook = model.multi_modal_projector.register_forward_hook(capture_projector)
        semantic_hook = None
        if semantic_capture is not None:
            def capture_semantics(_module, inputs):
                # Capture the exact final native language representation that
                # the original four-way turn question's output head reads.
                semantic_capture.append(inputs[0][0, -1].detach().float().cpu().numpy())
            semantic_hook = model.get_output_embeddings().register_forward_pre_hook(capture_semantics)
        try:
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                           logits_to_keep=1, **features).logits[0, -1].float()
        finally:
            if hook is not None:
                hook.remove()
            if projector_hook is not None:
                projector_hook.remove()
            if semantic_hook is not None:
                semantic_hook.remove()
        # The original server takes the highest log-probability token for each
        # option after stripping leading whitespace, then renormalizes.
        values = []
        for letter in LETTERS:
            candidates = {encoded[0] for spelling in (letter, " " + letter, "\n" + letter)
                          if len(encoded := tokenizer.encode(spelling, add_special_tokens=False)) == 1}
            if not candidates:
                raise RuntimeError(f"teacher tokenizer lacks letter {letter}")
            values.append(logits[list(candidates)].max())
        probabilities = torch.softmax(torch.stack(values), dim=0).tolist()
        return ({LABELS[index]: probability for index, probability in zip(order, probabilities)},
                count, tokenizer.decode([int(logits.argmax())]), captured[0] if captured else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "upstream-finetune", "receipt", "inventory", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--partition", choices=("train", "calibration", "test"), default="train")
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--seconds", type=float, default=6.)
    parser.add_argument("--pause-ms", type=int, default=200)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--features-dir", type=Path)
    parser.add_argument("--floor-index", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--natural-recordings", action="store_true")
    parser.add_argument("--causal-grid", action="store_true", help="collect all registered delays for manually annotated floor examples")
    parser.add_argument("--causal-delays", type=int, nargs="+", default=[200, 350, 500, 800])
    parser.add_argument("--exact-causal-checkpoints", action="store_true",
                        help="skip checks whose registered delay would extend beyond the next annotated speech")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.natural_recordings:
        examples = list(natural_examples(args.receipt, args.inventory, partition=args.partition, limit=args.limit,
                                         seconds=args.seconds, delays=args.causal_delays))
    elif args.floor_index is not None:
        if args.split is None:
            parser.error("backchannel examples require the pinned meeting split")
        examples = list(backchannel_examples(args.floor_index, args.split, args.inventory,
                                             partition=args.partition, limit=args.limit))
    else:
        delays = args.causal_delays if args.causal_grid else [args.pause_ms]
        examples = [example for delay in delays for example in causal_examples(
            args.receipt, args.inventory, partition=args.partition, limit=args.limit,
            seconds=args.seconds, pause_ms=delay)
            if not args.exact_causal_checkpoints or abs(example[0]["checkpoint_delay_ms"] - delay) < 1.]
    metadata = {"teacher_config_sha256": hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest(),
                "teacher_index_sha256": hashlib.sha256((args.model / "model.safetensors.index.json").read_bytes()).hexdigest(),
                "source_receipt_sha256": hashlib.sha256(args.receipt.read_bytes()).hexdigest(),
                "source_inventory_sha256": hashlib.sha256(args.inventory.read_bytes()).hexdigest()}
    if args.device != "cpu":
        metadata["teacher_device"] = args.device
    if args.exact_causal_checkpoints:
        metadata["exact_causal_checkpoints"] = True
    if args.floor_index is not None:
        metadata["floor_index_sha256"] = hashlib.sha256(args.floor_index.read_bytes()).hexdigest()
        metadata["meeting_split_sha256"] = hashlib.sha256(args.split.read_bytes()).hexdigest()
    completed = set()
    if args.features_dir is not None:
        args.features_dir.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            row = json.loads(line)
            if any(row.get(key) != value for key, value in metadata.items()):
                raise ValueError("teacher resume provenance mismatch")
            if args.features_dir is not None:
                feature = args.features_dir / row["feature_file"]
                if hashlib.sha256(feature.read_bytes()).hexdigest() != row["feature_sha256"]:
                    raise ValueError("teacher resume feature hash mismatch")
            completed.add(row["id"])
    print(json.dumps({"event": "loading", "completed": len(completed), "total": len(examples), **metadata}), flush=True)
    model, processor = load_teacher(args.model, args.upstream_finetune, args.threads, args.device)
    print(json.dumps({"event": "ready", "completed": len(completed), "total": len(examples)}), flush=True)
    with args.output.open("a", buffering=1) as output:
        for record, pcm in examples:
            if record["id"] in completed:
                continue
            start = time.monotonic()
            probabilities, count, token, acoustic = distribution(
                model, processor, pcm, capture_features=args.features_dir is not None)
            result = {**record, **metadata, "teacher_probabilities": probabilities, "audio_tokens": count,
                      "teacher_token": token, "elapsed_s": time.monotonic() - start}
            if acoustic is not None:
                name = hashlib.sha256(record["id"].encode()).hexdigest() + ".npy"
                feature = args.features_dir / name
                temporary = feature.with_suffix(".partial")
                with temporary.open("wb") as stream:
                    np.save(stream, acoustic, allow_pickle=False)
                temporary.replace(feature)
                result.update(feature_file=name, feature_sha256=hashlib.sha256(feature.read_bytes()).hexdigest())
            output.write(json.dumps(result, allow_nan=False) + "\n")
            completed.add(record["id"])
            print(json.dumps({"event": "scored", "completed": len(completed), "total": len(examples),
                              "label": record["label"], "probabilities": probabilities, "elapsed_s": result["elapsed_s"]}), flush=True)


if __name__ == "__main__":
    main()
