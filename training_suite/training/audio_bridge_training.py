from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from training_suite.training.audio_bridge_data import AUDIO_BRIDGE_DATASET_SCHEMA
from training_suite.sophon_speculative_response import (
    DIRECT_AUDIO_RESPONSE_INSTRUCTION,
    DIRECT_AUDIO_RESPONSE_PROMPT,
    DIRECT_AUDIO_RESPONSE_V2_PROMPT,
    DIRECT_AUDIO_RESPONSE_V3_PROMPT,
    NATIVE_ACOUSTIC_LIVE_PROMPT,
    NATIVE_ACOUSTIC_TURN_PROMPT,
)
from training_suite.training.omni_encoder_bridge import (
    FrozenOmniAudioLanguageAdapter,
    Qwen3AFinalProjectorBridge,
    Qwen3ATwoLayerProjectorBridge,
    load_bridge_checkpoint,
    load_omni_audio_encoder_from_gguf,
    save_bridge_checkpoint,
    tokenize_inkling_audio_turn,
)

TRAINING_SCHEMA = "robit.qwen3a-audio-bridge-training.v1"
MEDIA_SYSTEM_PROMPT = (
    "You are a media perception encoder, not a conversational assistant. "
    "Analyze only the supplied audio. Return exactly a speech_transcript XML "
    "element followed by an audio_observation XML element. The transcript is "
    "verbatim speech, or empty when no speech is intelligible. The observation "
    "contains only non-speech sound evidence and must never claim visual evidence. "
    "Write plain text inside both elements; never use nested tags, spans, timestamps, "
    "coordinates, Markdown, or code fences. Keep audio_observation strictly acoustic; "
    "never call a click a camera shutter."
)
MEDIA_INSTRUCTION = (
    "Analyze this audio. Output exactly <speech_transcript>verbatim speech, or "
    "empty if none</speech_transcript><audio_observation>objective non-speech "
    "evidence</audio_observation>, and nothing else. Use plain text inside both "
    "elements; never emit nested markup or timestamps. Keep audio_observation strictly "
    "acoustic; never call a click a camera shutter."
)
MEDIA_SUFFIX_PROMPT = (
    f"\n{MEDIA_INSTRUCTION}<|im_end|>\n"
    # Both supported target trunks use this exact generation prefill when
    # enable_thinking=false. Training against the live tokens prevents private
    # reasoning from consuming the bounded perception response budget.
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


@dataclass(frozen=True)
class AudioBridgeTrainingConfig:
    target_source: str
    omni_projector: str
    initial_checkpoint: str
    dataset_manifest: str
    output_dir: str
    omni_source: str = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    device: str = "cuda"
    dtype: str = "bfloat16"
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    max_steps: int = 800
    gradient_accumulation_steps: int = 4
    check_interval: int = 25
    validation_batches: int = 16
    gradient_clip_norm: float = 1.0
    seed: int = 42
    ready_file: str | None = None
    paired_text_weight: float = 0.0
    floor_teacher_weight: float = 0.0
    floor_release_weight: float = 0.0
    native_prefix_cache: bool = False
    cuda_memory_limit_mib: int | None = None
    train_input_projection: bool = False
    input_projection_lr_scale: float = 0.5
    sample_cycle: tuple[str, ...] = ()
    balanced_validation: bool = False
    native_live_prompt: bool = False
    native_attention_rank: int = 0
    native_answer_alignment: bool = False

    def __post_init__(self) -> None:
        if self.native_answer_alignment and not self.native_live_prompt:
            raise ValueError("native answer alignment requires the live speech and tool template")
        if self.native_attention_rank and (
            not 1 <= self.native_attention_rank <= 256 or self.native_prefix_cache or not self.native_live_prompt
        ):
            raise ValueError("native attention updates require the live template and uncached forwards")
        positive = {
            "learning_rate": self.learning_rate,
            "max_steps": self.max_steps,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "check_interval": self.check_interval,
            "validation_batches": self.validation_batches,
            "gradient_clip_norm": self.gradient_clip_norm,
        }
        invalid = [name for name, value in positive.items() if value <= 0]
        if invalid:
            raise ValueError("training values must be positive: " + ", ".join(invalid))
        if not math.isfinite(self.paired_text_weight) or self.paired_text_weight < 0:
            raise ValueError("paired text weight must be finite and nonnegative")
        if not math.isfinite(self.floor_teacher_weight) or self.floor_teacher_weight < 0:
            raise ValueError("floor teacher weight must be finite and nonnegative")
        if not math.isfinite(self.floor_release_weight) or self.floor_release_weight < 0:
            raise ValueError("floor release weight must be finite and nonnegative")
        if self.cuda_memory_limit_mib is not None and self.cuda_memory_limit_mib <= 512:
            raise ValueError("CUDA memory budget must leave room for CUDA overhead")
        if not math.isfinite(self.input_projection_lr_scale) or self.input_projection_lr_scale <= 0:
            raise ValueError("input projection learning-rate scale must be positive")


def load_audio_bridge_records(manifest: Path) -> list[dict[str, Any]]:
    path = manifest.expanduser().resolve()
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("schema") != AUDIO_BRIDGE_DATASET_SCHEMA:
            raise ValueError(f"line {line_number} has an unsupported dataset schema")
        if record.get("split") not in {"train", "validation", "test"}:
            raise ValueError(f"line {line_number} has an invalid split")
        if record.get("floor_label") == "teacher_only" and (
                record.get("objective") != "native_floor_decision" or record["split"] != "train"):
            raise ValueError(f"line {line_number} contains unreviewed floor evidence outside training")
        if record.get("current_visual_input") is not False:
            raise ValueError(f"line {line_number} violates audio-only visual provenance")
        if "<visual_observation" in str(record.get("assistant_target") or ""):
            raise ValueError(f"line {line_number} contains a visual observation")
        audio = (path.parent / str(record.get("audio") or "")).resolve()
        if not audio.is_file():
            raise FileNotFoundError(audio)
        record["audio_path"] = str(audio)
        records.append(record)
    if not records:
        raise ValueError("audio bridge manifest is empty")
    return records


def _pad_token_rows(rows: list[list[int]], *, pad_id: int, torch: Any):
    width = max(len(row) for row in rows)
    values = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.bool)
    for index, row in enumerate(rows):
        values[index, : len(row)] = torch.tensor(row, dtype=torch.long)
        mask[index, : len(row)] = True
    return values, mask


class AudioBridgeCollator:
    def __init__(self, feature_extractor: Any, tokenizer: Any, *, model_type: str = "", paired_text: bool = False,
                 native_live_prompt: bool = False) -> None:
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.pad_id = int(tokenizer.pad_token_id or tokenizer.eos_token_id or 0)
        self.inkling = model_type == "inkling2_loop_text"
        self.paired_text = paired_text
        self.native_live_prompt = native_live_prompt
        if self.inkling:
            return
        self.prefix_ids = tokenizer.encode(
            f"<|im_start|>system\n{MEDIA_SYSTEM_PROMPT}<|im_end|>\n"
            "<|im_start|>user\n",
            add_special_tokens=False,
        )
        self.suffix_prompt_ids = tokenizer.encode(
            MEDIA_SUFFIX_PROMPT,
            add_special_tokens=False,
        )
        self.end_ids = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)

    def _tokenize_target(self, target: str, objective: str = "media_perception") -> tuple[list[int], list[int], list[int]]:
        if objective not in {"media_perception", "direct_audio_response", "direct_audio_response_v2", "direct_audio_response_v3"}:
            raise ValueError(f"unknown audio bridge objective: {objective}")
        system_prompt = MEDIA_SYSTEM_PROMPT
        instruction = MEDIA_INSTRUCTION
        if objective != "media_perception":
            system_prompt = {"direct_audio_response": DIRECT_AUDIO_RESPONSE_PROMPT,
                             "direct_audio_response_v2": DIRECT_AUDIO_RESPONSE_V2_PROMPT,
                             "direct_audio_response_v3": DIRECT_AUDIO_RESPONSE_V3_PROMPT}[objective]
            instruction = DIRECT_AUDIO_RESPONSE_INSTRUCTION
        if self.inkling:
            return tokenize_inkling_audio_turn(
                self.tokenizer,
                instruction=instruction,
                answer=target,
                system_prompt=system_prompt,
                reasoning_effort="none",
            )
        prefix_ids = self.prefix_ids
        suffix_prompt_ids = self.suffix_prompt_ids
        if objective != "media_perception":
            # Keep the existing native audio embedding position and assistant
            # prefill. Only the supervised instruction/answer objective changes.
            prefix_ids = self.tokenizer.encode(
                f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n",
                add_special_tokens=False,
            )
            suffix_prompt_ids = self.tokenizer.encode(
                MEDIA_SUFFIX_PROMPT.replace(MEDIA_INSTRUCTION, instruction),
                add_special_tokens=False,
            )
        answer_ids = self.tokenizer.encode(target, add_special_tokens=False) + self.end_ids
        return (
            prefix_ids,
            suffix_prompt_ids + answer_ids,
            [-100] * len(suffix_prompt_ids) + answer_ids,
        )

    def _tokenize_native_turn(self, record):
        if self.inkling:
            raise ValueError("native acoustic turn requires the matching Qwen chat template")
        marker = "PHOSPHOR_AUDIO_MARKER"
        if record.get("objective") == "native_floor_decision":
            instruction = record["native_floor_instruction"]
            if not instruction or record["assistant_target"] not in {"A", "B", "C", "D"}:
                raise ValueError("invalid native acoustic floor decision")
            messages = [{"role": "user", "content": marker + "\n" + instruction}]
            options = {"tokenize": False, "enable_thinking": False}
        else:
            system = NATIVE_ACOUSTIC_LIVE_PROMPT if self.native_live_prompt else NATIVE_ACOUSTIC_TURN_PROMPT
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": marker + "\n" + DIRECT_AUDIO_RESPONSE_INSTRUCTION}]
            options = {"tools": record["tools"], "tokenize": False, "enable_thinking": False}
        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, **options)
        answer = {"role": "assistant", "content": record["assistant_target"]}
        if record.get("native_tool_calls"):
            answer["tool_calls"] = record["native_tool_calls"]
        complete = self.tokenizer.apply_chat_template([*messages, answer], add_generation_prompt=False, **options)
        if not complete.startswith(prompt) or prompt.count(marker) != 1:
            raise ValueError("native acoustic template no longer matches its generation prefill")
        prefix, suffix = prompt.split(marker)
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        suffix_ids = self.tokenizer.encode(suffix, add_special_tokens=False)
        answer_ids = self.tokenizer.encode(complete[len(prompt):], add_special_tokens=False)
        return prefix_ids, suffix_ids + answer_ids, [-100] * len(suffix_ids) + answer_ids

    def __call__(self, records: list[dict[str, Any]], *, training: bool = True) -> dict[str, Any]:
        import soundfile as sf
        import torch

        audio_values = []
        prefix_rows = []
        suffix_rows = []
        suffix_label_rows = []
        reference_rows = []
        reference_label_rows = []
        for record in records:
            samples, sample_rate = sf.read(
                record["audio_path"],
                dtype="float32",
                always_2d=False,
            )
            if int(sample_rate) != 16_000 or getattr(samples, "ndim", 1) != 1:
                raise ValueError(f"audio is not 16 kHz mono: {record['audio_path']}")
            audio_values.append(samples)
            if record.get("objective") in {"native_acoustic_turn", "native_floor_decision"}:
                prefix, suffix, labels = self._tokenize_native_turn(record)
            else:
                prefix, suffix, labels = self._tokenize_target(
                    str(record["assistant_target"]), record.get("objective", "media_perception")
                )
            prefix_rows.append(prefix)
            suffix_rows.append(suffix)
            suffix_label_rows.append(labels)
            if self.paired_text and training:
                transcript = record.get("transcript")
                if (record.get("objective") in {"direct_audio_response_v2", "direct_audio_response_v3"}
                        and transcript and record.get("decision") == "reply"):
                    spoken_words = self.tokenizer.encode("Words heard: " + transcript, add_special_tokens=False)
                    reference_rows.append(prefix + spoken_words + suffix)
                    # The verified decision is supervised by cross entropy.
                    # Distill the frozen Thinker's continuation conditioned on
                    # that decision, without copying its possible routing errors.
                    answer_start = next(index for index, token in enumerate(labels) if token != -100)
                    speech_boundary = str(record["assistant_target"]).index('"speech"') + len('"speech"')
                    route = self.tokenizer.encode(str(record["assistant_target"])[:speech_boundary], add_special_tokens=False)
                    shared = 0
                    for expected, actual in zip(route, labels[answer_start:]):
                        if expected != actual:
                            break
                        shared += 1
                    reference_label_rows.append([-100] * (len(prefix) + len(spoken_words) + answer_start + shared)
                                                + labels[answer_start + shared:])
                elif (record.get("objective") == "native_acoustic_turn" and transcript
                      and record.get("decision") in {"reply", "task"}):
                    spoken_words = self.tokenizer.encode("Words heard: " + transcript, add_special_tokens=False)
                    reference_rows.append(prefix + spoken_words + suffix)
                    # Preserve the independently verified native route through
                    # CE. Match the frozen text Thinker's continuation on the
                    # exact same teacher-forced reply or action tokens.
                    answer_start = next(index for index, token in enumerate(labels) if token != -100)
                    reference_label_rows.append([-100] * (len(prefix) + len(spoken_words) + answer_start + 1)
                                                + labels[answer_start + 1:])
                else:
                    reference_rows.append([self.pad_id])
                    reference_label_rows.append([-100])

        extracted = self.feature_extractor(
            audio_values,
            sampling_rate=16_000,
            padding="longest",
            truncation=False,
            return_attention_mask=True,
            return_tensors="pt",
        )
        prefix_ids, prefix_mask = _pad_token_rows(
            prefix_rows,
            pad_id=self.pad_id,
            torch=torch,
        )
        suffix_ids, suffix_mask = _pad_token_rows(
            suffix_rows,
            pad_id=self.pad_id,
            torch=torch,
        )
        suffix_labels, _ = _pad_token_rows(
            suffix_label_rows,
            pad_id=-100,
            torch=torch,
        )
        batch = {
            "input_features": extracted["input_features"],
            "feature_attention_mask": extracted["attention_mask"].bool(),
            "prefix_input_ids": prefix_ids,
            "prefix_attention_mask": prefix_mask,
            "suffix_input_ids": suffix_ids,
            "suffix_attention_mask": suffix_mask,
            "suffix_labels": suffix_labels,
        }
        if reference_rows and any(any(token != -100 for token in row) for row in reference_label_rows):
            reference_ids, reference_mask = _pad_token_rows(reference_rows, pad_id=self.pad_id, torch=torch)
            reference_labels, _ = _pad_token_rows(reference_label_rows, pad_id=-100, torch=torch)
            batch.update(reference_input_ids=reference_ids, reference_attention_mask=reference_mask,
                         reference_labels=reference_labels)
        return batch


def _move_batch(batch: dict[str, Any], device: str) -> dict[str, Any]:
    return {key: value.to(device) for key, value in batch.items()}


def _native_floor_losses(result, record, tokenizer, suffix_labels):
    """Distill native choices and focus manual supervision on difficult release decisions."""
    import torch

    descriptions = {
        "finished, the assistant can reply": "finished",
        "not finished, still talking": "continuing",
        "just a backchannel, not taking the turn": "backchannel",
        "hesitating or asking to wait": "waiting",
    }
    choices = {}
    for line in record["native_floor_instruction"].splitlines():
        letter, separator, description = line.partition(". ")
        if separator and letter in ("A", "B", "C", "D") and description in descriptions:
            choices[letter] = descriptions[description]
    if len(choices) != 4 or set(choices.values()) != set(descriptions.values()):
        raise ValueError("native floor teacher requires the original four registered choices")
    probabilities = record["teacher_probabilities"]
    if set(probabilities) != set(choices.values()):
        raise ValueError("original teacher distribution differs from the native choices")
    letter_tokens = [tokenizer.encode(letter, add_special_tokens=False) for letter in "ABCD"]
    if any(len(tokens) != 1 for tokens in letter_tokens) or len({tokens[0] for tokens in letter_tokens}) != 4:
        raise ValueError("native floor answer choices must be distinct single tokens")
    token_ids = [tokens[0] for tokens in letter_tokens]
    first_target = suffix_labels[0][suffix_labels[0] != -100][0].item()
    if first_target != token_ids["ABCD".index(record["assistant_target"])]:
        raise ValueError("native floor target does not start with its registered choice token")
    if result.logits.shape[0] != 1 or not hasattr(result, "selected_positions"):
        raise ValueError("native floor teacher requires a single selectively projected answer")
    student = result.logits[0, 0, token_ids].float()
    teacher = torch.tensor([probabilities[choices[letter]] for letter in "ABCD"], device=student.device,
                           dtype=torch.float32)
    if not bool(torch.isfinite(teacher).all()) or bool((teacher < 0).any()) or not math.isclose(
        float(teacher.sum()), 1.0, rel_tol=1e-4, abs_tol=1e-4
    ):
        raise ValueError("invalid original native floor teacher distribution")
    teacher_loss = torch.nn.functional.kl_div(torch.nn.functional.log_softmax(student, dim=-1), teacher,
                                               reduction="sum")
    label = record["floor_label"]
    if label == "teacher_only":
        return teacher_loss, None
    if label not in {"speaker_handoff", "within_act_pause", "backchannel"}:
        raise ValueError("native floor release training requires an independently annotated label")
    finished = next(index for index, letter in enumerate("ABCD") if choices[letter] == "finished")
    alternatives = [index for index in range(4) if index != finished]
    odds = student[finished] - torch.logsumexp(student[alternatives], dim=0)
    signed = odds if label == "speaker_handoff" else -odds
    # Focal binary release loss gives high-confidence incorrect holds and
    # missed handoffs more weight without changing their annotated targets.
    release_loss = torch.sigmoid(-signed).square() * torch.nn.functional.softplus(-signed)
    return teacher_loss, release_loss


def _sampling_group(record):
    if record.get("objective") == "native_floor_decision" and record.get("floor_label") == "teacher_only":
        return "native_floor_teacher_only"
    return record.get("decision") or record.get("objective", "media_perception")


def _select_validation_records(
    records: list[dict[str, Any]],
    *,
    limit: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Select a deterministic source- and speech-balanced validation slice."""
    if limit <= 0:
        raise ValueError("validation limit must be positive")
    if limit >= len(records):
        return list(records)

    buckets: dict[tuple[str, bool], list[dict[str, Any]]] = {}
    for record in records:
        source = str(record.get("source") or "unknown")
        if record.get("objective") == "native_floor_decision":
            source += ":" + record["floor_label"]
        key = (source, bool(record.get("transcript")))
        buckets.setdefault(key, []).append(record)
    rng = random.Random(seed)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    selected: list[dict[str, Any]] = []
    ordered_keys = sorted(buckets)
    while len(selected) < limit:
        added = False
        for key in ordered_keys:
            bucket = buckets[key]
            if bucket and len(selected) < limit:
                selected.append(bucket.pop())
                added = True
        if not added:
            break
    return selected


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    partial.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_provenance(manifest: Path) -> dict[str, Any]:
    report_path = manifest.expanduser().resolve().parent / "dataset_report.json"
    if not report_path.is_file():
        return {}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    allowed = (
        "schema",
        "vocabulary_size",
        "vocabulary_sha256",
        "maximum_numeral",
        "synthesis_count",
        "base_samples",
        "recovery_samples",
        "training_repeats",
        "short_variants",
        "sample_rate_hz",
        "split_counts",
        "nonspeech_additional_repeats",
        "nonspeech_source_samples",
        "nonspeech_added_samples",
        "train_nonspeech_samples",
    )
    return {key: report[key] for key in allowed if key in report}


def _signal_ready(path: str | None, *, model: str, device: str) -> None:
    if not path:
        return
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(
        destination,
        {
            "schema": TRAINING_SCHEMA,
            "status": "models-resident",
            "model": model,
            "device": device,
            "timestamp": time.time(),
        },
    )


def _validation_loss(
    adapter: Any,
    records: list[dict[str, Any]],
    collator: AudioBridgeCollator,
    *,
    device: str,
    batches: int,
    objective_losses: dict[str, float] | None = None,
    group_native_decisions: bool = False,
    on_batch=None,
) -> float:
    import torch

    if not records:
        raise ValueError("validation split is empty")
    losses = []
    grouped: dict[str, list[float]] = {}
    adapter.bridge.eval()
    for record in records[:batches]:
        with torch.no_grad():
            result = adapter(**_move_batch(collator([record], training=False), device),
                             selective_logits=record.get("objective") in {"native_acoustic_turn", "native_floor_decision"})
        value = float(result.loss.detach().cpu())
        losses.append(value)
        if on_batch is not None:
            on_batch(len(losses), value)
        if objective_losses is not None:
            objective = record.get("objective", "media_perception")
            if group_native_decisions and objective == "native_acoustic_turn":
                objective += ":" + record["decision"]
            elif group_native_decisions and objective == "native_floor_decision":
                objective += ":" + record["floor_label"]
            grouped.setdefault(objective, []).append(value)
    adapter.bridge.train()
    if objective_losses is not None:
        objective_losses.update({key: sum(values) / len(values) for key, values in grouped.items()})
    return sum(losses) / len(losses)


def train_audio_bridge(config: AudioBridgeTrainingConfig) -> dict[str, Any]:
    """Fine-tune only the deployable projector with periodic sanity gates."""
    import torch
    if config.cuda_memory_limit_mib is not None and torch.device(config.device).type == "cuda":
        device = torch.device(config.device)
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        capacity = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., (config.cuda_memory_limit_mib - 512) * 1024**2 / capacity), device=device)
    from transformers import AutoConfig, AutoFeatureExtractor, AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(config.seed)
    random.seed(config.seed)
    destination = Path(config.output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    dataset_manifest = Path(config.dataset_manifest).expanduser().resolve()
    records = load_audio_bridge_records(dataset_manifest)
    train_records = [record for record in records if record["split"] == "train"]
    if any(record.get("floor_label") == "teacher_only" for record in train_records) and not config.floor_teacher_weight:
        raise ValueError("unreviewed native floor training requires a nonzero teacher distillation weight")
    all_validation_records = [
        record for record in records if record["split"] == "validation"
    ]
    if not train_records or not all_validation_records:
        raise ValueError("training and validation splits must both be non-empty")
    validation_records = _select_validation_records(
        all_validation_records,
        limit=config.validation_batches,
        seed=config.seed,
    )
    validation_sources: dict[str, int] = {}
    for record in validation_records:
        source = str(record.get("source") or "unknown")
        validation_sources[source] = validation_sources.get(source, 0) + 1

    dtype = getattr(torch, config.dtype)
    feature_extractor = AutoFeatureExtractor.from_pretrained(config.omni_source)
    tokenizer = AutoTokenizer.from_pretrained(config.target_source)
    language_config = AutoConfig.from_pretrained(config.target_source)
    collator = AudioBridgeCollator(feature_extractor, tokenizer, model_type=language_config.model_type,
                                   paired_text=bool(config.paired_text_weight), native_live_prompt=config.native_live_prompt)
    language = AutoModelForCausalLM.from_pretrained(
        config.target_source,
        config=language_config,
        dtype=dtype,
        low_cpu_mem_usage=True,
        device_map={"": config.device},
        attn_implementation="eager" if collator.inkling else "sdpa",
        output_loading_info=collator.inkling,
    )
    if collator.inkling:
        language, loading_info = language
        failures = {key: value for key, value in loading_info.items() if value}
        unexpected = failures.pop("unexpected_keys", ())
        unexpected = [key for key in unexpected if not key.startswith("model.visual.")]
        if unexpected:
            failures["unexpected_keys"] = unexpected
        if failures:
            raise RuntimeError(f"incomplete frozen Inkling checkpoint: {failures}")
    language.requires_grad_(False)
    language.config.use_cache = False
    language.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    audio_encoder, encoder_report = load_omni_audio_encoder_from_gguf(
        Path(config.omni_projector),
        omni_source=config.omni_source,
        dtype=dtype,
        device=config.device,
    )
    bridge = load_bridge_checkpoint(
        Path(config.initial_checkpoint),
        device=config.device,
        dtype=torch.float32 if collator.inkling or any(
            row.get("objective") in {"direct_audio_response", "direct_audio_response_v2", "direct_audio_response_v3", "native_acoustic_turn", "native_floor_decision"}
            for row in train_records
        ) else dtype,
    )
    if config.train_input_projection and not isinstance(bridge, Qwen3ATwoLayerProjectorBridge):
        if not isinstance(bridge, Qwen3AFinalProjectorBridge):
            raise ValueError("input projection adaptation requires a native Qwen3A projector")
        bridge = Qwen3ATwoLayerProjectorBridge.from_final_projection(bridge, audio_encoder.proj1)
    adapter = FrozenOmniAudioLanguageAdapter(audio_encoder, language, bridge)
    adapter.bridge.train()
    # Gradient checkpointing is active only in train mode. The weights remain
    # frozen, and these target architectures use zero dropout in the text trunk.
    adapter.language_model.train()
    attention = {}
    if config.native_attention_rank:
        from training_suite.models.qwen4_tool_adapter import adapter_parameters, install_adapter
        if language.config.model_type != "qwen3_5_text":
            raise ValueError("native GGUF attention export requires the Ornith text trunk")
        rank = config.native_attention_rank
        layers = install_adapter(language, depth=4, rank=rank, alpha=rank, full_attention_only=True)
        attention = adapter_parameters(layers)
        adapter.reference_layers = tuple(layers.values())
    _signal_ready(
        config.ready_file,
        model=config.target_source,
        device=config.device,
    )
    parameters = adapter.bridge.parameters()
    if isinstance(bridge, Qwen3ATwoLayerProjectorBridge):
        parameters = [
            {"params": bridge.projection.parameters()},
            {"params": bridge.input_projection.parameters(), "lr": config.learning_rate * config.input_projection_lr_scale},
        ]
    if attention:
        parameters = [{"params": parameters}] if not isinstance(parameters, list) else parameters
        parameters.append({"params": list(attention.values()), "lr": 4 * config.learning_rate})
    optimizer = torch.optim.AdamW(
        parameters,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    cache_verification = None
    if config.native_prefix_cache:
        native_records = [row for row in train_records if row.get("objective") == "native_acoustic_turn"]
        if not native_records:
            raise ValueError("native prefix cache requires native acoustic turn training records")
        samples = [next((row for row in native_records if row.get("decision") == decision), None)
                   for decision in ("reply", "task", "elsewhere")]
        samples = [row for row in samples if row is not None] or native_records[:1]
        adapter.language_model.eval()
        results = []
        with torch.no_grad():
            for sample in samples:
                sample_batch = _move_batch(collator([sample], training=False), config.device)
                adapter.native_prefix_cache_enabled = False
                before = adapter(**sample_batch, selective_logits=True)
                adapter.native_prefix_cache_enabled = True
                after = adapter(**sample_batch, selective_logits=True)
                loss_delta = abs(float(before.loss) - float(after.loss))
                argmax_equal = torch.equal(before.logits.argmax(-1), after.logits.argmax(-1))
                max_logit_delta = float((before.logits.float() - after.logits.float()).abs().max())
                matches = loss_delta <= .001 and argmax_equal and torch.allclose(before.logits, after.logits, rtol=.008, atol=.004)
                results.append({"record": sample["id"], "loss_delta": loss_delta, "argmax_equal": argmax_equal,
                                "max_logit_delta": max_logit_delta, "passed": bool(matches)})
                del before, after, sample_batch
        passed = all(row["passed"] for row in results)
        adapter.native_prefix_cache_enabled = bool(passed)
        if not passed:
            adapter._native_prefix_cache = None
        cache_verification = {"record": results[0]["record"], "loss_delta": max(row["loss_delta"] for row in results),
                              "argmax_equal": all(row["argmax_equal"] for row in results),
                              "max_logit_delta": max(row["max_logit_delta"] for row in results),
                              "samples": results, "enabled": bool(passed)}
        print(json.dumps({"event": "native_prefix_cache_verification", **cache_verification}), flush=True)
        adapter.language_model.train()

    def validation_progress(step):
        path = destination / f"validation-{step:06d}.jsonl"
        total = len(validation_records)
        started = time.monotonic()

        def report(done, loss=None):
            with path.open("a", buffering=1) as stream:
                stream.write(json.dumps({"step": step, "done": done, "total": total,
                                         "loss": loss, "elapsed_s": time.monotonic() - started}) + "\n")

        report(0)
        return report

    initial_objectives: dict[str, float] = {}
    initial_validation = _validation_loss(
        adapter,
        validation_records,
        collator,
        device=config.device,
        batches=config.validation_batches,
        objective_losses=initial_objectives,
        group_native_decisions=config.balanced_validation,
        on_batch=validation_progress(0),
    )
    best_validation = initial_validation
    best_selection = 1.0 if config.balanced_validation else best_validation
    best_step = 0
    initial_event = {
        "step": 0,
        "validation_loss": initial_validation,
        "validation_objective_losses": initial_objectives,
        "sanity_check": "pass",
        "checkpoint_role": "initialized-rollback",
    }
    if cache_verification is not None:
        initial_event["native_prefix_cache_verification"] = cache_verification
    if config.balanced_validation:
        if any(value <= 0 for value in initial_objectives.values()):
            raise ValueError("balanced validation requires positive initial losses")
        initial_event["selection_score"] = best_selection

    def save_candidate(destination, event):
        save_bridge_checkpoint(destination, adapter.bridge, manifest={"schema": TRAINING_SCHEMA, "event": event})
        if attention:
            from safetensors.torch import save_file
            tensors = {}
            for name, layer in layers.items():
                for part, matrix in (("A", layer.down), ("B", layer.up)):
                    key = f"base_model.model.{name}.lora_{part}.weight"
                    tensors[key] = matrix.detach().cpu().contiguous()
            save_file(tensors, destination / "adapter_model.safetensors")
            _atomic_json(destination / "adapter_config.json", {
                "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": rank, "lora_alpha": rank,
                "target_modules": list(layers), "base_model_name_or_path": config.target_source,
            })

    save_candidate(destination / "best", initial_event)
    progress_path = destination / "progress.jsonl"
    started = time.time()
    order = list(range(len(train_records)))
    sample_counts = Counter()
    if config.sample_cycle:
        from training_suite.training.acoustic_projection import scheduled_examples
        groups = [SimpleNamespace(target_kind=_sampling_group(row)) for row in train_records]
        order = scheduled_examples(groups, list(config.sample_cycle),
                                   config.max_steps * config.gradient_accumulation_steps, config.seed)
    cursor = 0
    optimizer.zero_grad(set_to_none=True)

    for step in range(1, config.max_steps + 1):
        accumulated_loss = 0.0
        accumulated_paired_loss = 0.0
        paired_records = 0
        accumulated_floor_teacher_loss = 0.0
        floor_teacher_records = 0
        accumulated_floor_release_loss = 0.0
        floor_release_records = 0
        for _ in range(config.gradient_accumulation_steps):
            if cursor == 0 and not config.sample_cycle:
                random.shuffle(order)
            record = train_records[order[cursor]]
            cursor = (cursor + 1) % len(order)
            sample_counts[_sampling_group(record)] += 1
            batch = _move_batch(collator([record]), config.device)
            native = record.get("objective") in {"native_acoustic_turn", "native_floor_decision"}
            mutation_context = (torch.autograd.graph.allow_mutation_on_saved_tensors()
                                if native and adapter.native_prefix_cache_enabled else nullcontext())
            with mutation_context:
                result = adapter(**batch, selective_logits=native)
                paired_loss = getattr(result, "paired_text_loss", None)
                if paired_loss is not None:
                    accumulated_paired_loss += float(paired_loss.detach().cpu())
                    paired_records += 1
                combined_loss = result.loss if paired_loss is None else result.loss + config.paired_text_weight * paired_loss
                if config.native_answer_alignment and record.get("objective") == "native_acoustic_turn":
                    first = batch["suffix_labels"][0]
                    first = first[first != -100][:1]
                    combined_loss = combined_loss + torch.nn.functional.cross_entropy(result.logits[0, :1].float(), first)
                if (config.floor_teacher_weight or config.floor_release_weight) and record.get("objective") == "native_floor_decision":
                    floor_loss, release_loss = _native_floor_losses(result, record, tokenizer, batch["suffix_labels"])
                    accumulated_floor_teacher_loss += float(floor_loss.detach().cpu())
                    floor_teacher_records += 1
                    weighted_floor_loss = config.floor_teacher_weight * floor_loss
                    # Unreviewed natural conversation supplies only a soft
                    # original teacher distribution, never a manual endpoint.
                    combined_loss = (weighted_floor_loss if record.get("floor_label") == "teacher_only"
                                     else combined_loss + weighted_floor_loss)
                    if release_loss is not None and config.floor_release_weight:
                        accumulated_floor_release_loss += float(release_loss.detach().cpu())
                        floor_release_records += 1
                        combined_loss = combined_loss + config.floor_release_weight * release_loss
                loss = combined_loss / config.gradient_accumulation_steps
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"non-finite training loss at step {step}")
                loss.backward()
            accumulated_loss += float(loss.detach().cpu())

        if attention:
            attention_norm = torch.nn.utils.clip_grad_norm_(attention.values(), config.gradient_clip_norm,
                                                            error_if_nonfinite=True)
            if not attention_norm:
                raise RuntimeError("no gradient reached the native language adapter")
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            adapter.bridge.parameters(),
            config.gradient_clip_norm,
        )
        if not bool(torch.isfinite(gradient_norm)):
            raise RuntimeError(f"non-finite bridge gradient at step {step}")
        if float(gradient_norm.detach().cpu()) <= 0:
            raise RuntimeError(f"zero bridge gradient at step {step}")
        optimizer.step()
        if not all(
            bool(torch.isfinite(parameter).all())
            for parameter in adapter.bridge.parameters()
        ):
            raise RuntimeError(f"non-finite bridge parameter at step {step}")
        optimizer.zero_grad(set_to_none=True)

        event = {
            "step": step,
            "training_loss": accumulated_loss,
            "gradient_norm": float(gradient_norm.detach().cpu()),
            "elapsed_seconds": time.time() - started,
        }
        if attention:
            event["attention_gradient_norm"] = float(attention_norm)
        if config.paired_text_weight:
            event["paired_text_records"] = paired_records
            event["paired_text_loss"] = accumulated_paired_loss / paired_records if paired_records else None
        if config.floor_teacher_weight:
            event["floor_teacher_records"] = floor_teacher_records
            event["floor_teacher_loss"] = accumulated_floor_teacher_loss / floor_teacher_records if floor_teacher_records else None
        if config.floor_release_weight:
            event["floor_release_records"] = floor_release_records
            event["floor_release_loss"] = accumulated_floor_release_loss / floor_release_records if floor_release_records else None
        check_due = step % config.check_interval == 0 or step == config.max_steps
        if check_due:
            objective_losses: dict[str, float] = {}
            validation = _validation_loss(
                adapter,
                validation_records,
                collator,
                device=config.device,
                batches=config.validation_batches,
                objective_losses=objective_losses,
                group_native_decisions=config.balanced_validation,
                on_batch=validation_progress(step),
            )
            if not math.isfinite(validation):
                raise RuntimeError(f"non-finite validation loss at step {step}")
            event["validation_loss"] = validation
            event["validation_objective_losses"] = objective_losses
            selection = validation
            if config.balanced_validation:
                # Give each registered objective equal relative influence on
                # calibration selection, preserving the actual per-objective losses.
                selection = sum(objective_losses[key] / value for key, value in initial_objectives.items()) / len(initial_objectives)
                event["selection_score"] = selection
            event["sanity_check"] = "pass"
            checkpoint_dir = destination / f"checkpoint-{step:06d}"
            save_candidate(checkpoint_dir, event)
            if selection < best_selection:
                best_selection = selection
                best_validation = validation
                best_step = step
                save_candidate(destination / "best", event)
            _atomic_json(
                destination / "state.json",
                {
                    "schema": TRAINING_SCHEMA,
                    "status": "running",
                    "step": step,
                    "best_step": best_step,
                    "initial_validation_loss": initial_validation,
                    "best_validation_loss": best_validation,
                    "last_sanity_check": event,
                },
            )
        with progress_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")

    report = {
        "schema": TRAINING_SCHEMA,
        "status": "complete",
        "config": asdict(config),
        "encoder": encoder_report,
        "dataset": {
            "manifest_sha256": _sha256(dataset_manifest),
            "total": len(records),
            "train": len(train_records),
            "validation": len(all_validation_records),
            "test": sum(record["split"] == "test" for record in records),
        },
        "dataset_provenance": _dataset_provenance(dataset_manifest),
        "validation_sample": {
            "count": len(validation_records),
            "speech": sum(bool(record.get("transcript")) for record in validation_records),
            "no_speech": sum(
                not bool(record.get("transcript")) for record in validation_records
            ),
            "sources": validation_sources,
            "record_ids": [record["id"] for record in validation_records],
        },
        "initial_validation_loss": initial_validation,
        "best_validation_loss": best_validation,
        "best_step": best_step,
        "training_sampling": {"cycle": list(config.sample_cycle), "observed_counts": dict(sample_counts)},
        "elapsed_seconds": time.time() - started,
        "trainable_parameters": sum(
            parameter.numel() for parameter in adapter.bridge.parameters()
        ),
        "frozen_language_parameters": sum(
            parameter.numel() for parameter in adapter.language_model.parameters() if not parameter.requires_grad
        ),
        "frozen_audio_parameters": sum(
            parameter.numel() for parameter in adapter.omni_audio_encoder.parameters()
        ),
    }
    if cache_verification is not None:
        report["native_prefix_cache_verification"] = cache_verification
    if attention:
        report["attention_parameters"] = sum(p.numel() for p in attention.values())
    if config.balanced_validation:
        report["best_selection_score"] = best_selection
    _atomic_json(destination / "training_report.json", report)
    _atomic_json(destination / "state.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a deployable Qwen3A audio bridge")
    parser.add_argument("--target-source", required=True)
    parser.add_argument("--omni-projector", required=True)
    parser.add_argument("--initial-checkpoint", required=True)
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--omni-source", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--check-interval", type=int, default=25)
    parser.add_argument("--validation-batches", type=int, default=16)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--paired-text-weight", type=float, default=0.0)
    parser.add_argument("--floor-teacher-weight", type=float, default=0.0)
    parser.add_argument("--floor-release-weight", type=float, default=0.0)
    parser.add_argument("--native-prefix-cache", action="store_true")
    parser.add_argument("--native-answer-alignment", action="store_true",
                        help="Supervise the first native answer position separately from its continuation")
    parser.add_argument("--native-attention-rank", type=int, default=0,
                        help="Jointly adapt the last four full attention outputs and the audio projector")
    parser.add_argument("--native-live-prompt", action="store_true",
                        help="Fit the native acoustic turn with the live tool and spoken task instructions")
    parser.add_argument("--train-input-projection", action="store_true")
    parser.add_argument("--input-projection-lr-scale", type=float, default=0.5)
    parser.add_argument("--sample-cycle", help="Comma-separated training target groups in their requested exposure order")
    parser.add_argument("--balanced-validation", action="store_true", help="Select checkpoints by equally weighted relative objective losses")
    parser.add_argument("--cuda-memory-limit-mib", type=int)
    parser.add_argument(
        "--ready-file",
        help="Atomically write a broker readiness record after CUDA models are resident",
    )
    args = parser.parse_args()
    report = train_audio_bridge(
        AudioBridgeTrainingConfig(
            target_source=args.target_source,
            omni_projector=args.omni_projector,
            initial_checkpoint=args.initial_checkpoint,
            dataset_manifest=args.dataset_manifest,
            output_dir=args.out,
            omni_source=args.omni_source,
            device=args.device,
            dtype=args.dtype,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            max_steps=args.max_steps,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            check_interval=args.check_interval,
            validation_batches=args.validation_batches,
            gradient_clip_norm=args.gradient_clip_norm,
            seed=args.seed,
            ready_file=args.ready_file,
            paired_text_weight=args.paired_text_weight,
            floor_teacher_weight=args.floor_teacher_weight,
            floor_release_weight=args.floor_release_weight,
            native_prefix_cache=args.native_prefix_cache,
            native_live_prompt=args.native_live_prompt,
            native_attention_rank=args.native_attention_rank,
            native_answer_alignment=args.native_answer_alignment,
            cuda_memory_limit_mib=args.cuda_memory_limit_mib,
            train_input_projection=args.train_input_projection,
            input_projection_lr_scale=args.input_projection_lr_scale,
            sample_cycle=tuple(args.sample_cycle.split(",")) if args.sample_cycle else (),
            balanced_validation=args.balanced_validation,
        )
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
