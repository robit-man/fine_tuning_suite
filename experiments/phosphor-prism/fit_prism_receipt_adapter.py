"""Fit and evaluate a native Qwen4 attention adapter for tool receipts."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from functools import wraps
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
from threading import Event
import wave

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from prism_argument_fit_data import CYCLE as LITERAL_ARGUMENT_CYCLE, admit_literals
from prism_receipt_tasks import authored_history, make_cases, normalize, same_arguments, tool_receipt
from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.models.qwen4_audio_backplane import Qwen4AudioInput
from training_suite.models.qwen4_tool_adapter import SCHEMA, adapter_parameters, attention_output_targets, install_adapter
from training_suite.sophon_native_server import _load_backplane, _speech_prompt, configure_scoped_cuda, load_acoustic_stack, read_profile
from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime


@dataclass(frozen=True)
class ScheduledTarget:
    target_kind: str
    sample: tuple | Qwen4AudioInput
    contrast: tuple[tuple | Qwen4AudioInput, tuple | Qwen4AudioInput] | None = None
    expression_case: tuple[str, int] | None = None
    expression_recording: str | None = None
    observed_preference: bool = False
    no_tool_target: bool = False
    expression_role_pair: str | None = None
    instruction_contrast: tuple[Qwen4AudioInput, Qwen4AudioInput] | None = None
    role_preference: bool = False


ACOUSTIC_CYCLE = (
    "typed", "venue_first", "weather_first", "continuation", "typed", "conversation_first",
    "clarification_first", "silence", "typed", "nonverbal", "venue_transcript", "weather_transcript",
    "typed", "other_transcript", "continuation", "clean_speech",
)
READ_RECEIPT_CYCLE = (
    "read_select_audio", "read_close_audio", "read_select_text", "read_close_text",
    "read_conversation_audio", "read_conversation_text",
)

EXPRESSION_CUE_EXPOSURE = {
    "expression": (
        "fear_reading", "anger_reading", "controls",
        "fear_dialogue", "anger_dialogue", "fear_reading",
        "anger_reading", "fear_reading", "controls",
        "fear_dialogue", "anger_dialogue", "anger_reading",
        "fear_reading", "anger_reading", "controls",
        "fear_dialogue", "anger_dialogue", "fear_reading",
    ),
    "expression_tools": ("fear", "anger", "controls") * 6,
    "expression_text": ("fear", "anger", "controls") * 4,
}


def balanced_expression_cycle(cycle):
    """Reallocate samples within each expression lane without changing the lane order."""
    buckets = {lane: iter(slots) for lane, slots in EXPRESSION_CUE_EXPOSURE.items()}
    return tuple(f"{kind}/{next(buckets[kind])}" if kind in buckets else kind for kind in cycle * 6)


def mix_read_receipt_cycle(cycle):
    mixed = []
    for block, offset in enumerate(range(0, len(cycle), 4)):
        mixed.extend(cycle[offset:offset + 4])
        start = 2 * block % len(READ_RECEIPT_CYCLE)
        mixed.extend(READ_RECEIPT_CYCLE[start:start + 2])
    return tuple(mixed)


def expression_sampling_kind(lane, sample):
    bucket = sample.style if sample.style in ("fear", "anger") else "controls"
    if lane == "expression" and bucket != "controls":
        bucket += "_dialogue" if sample.task == "conversational_reply" else "_reading"
    return f"{lane}/{bucket}"


def affect_selection_bucket(lane, sample):
    """Keep all supported style/grade targets visible independently of provider frequency."""
    from training_suite.sophon_affect import split_affect

    cue, _ = split_affect(sample.response)
    return f"{lane}/{cue.style}:{cue.grade}" if cue else f"{lane}/neutral"


def balanced_affect_selection_cycle(cycle, examples, seed, *, include_reading_tools=False):
    """Retain the original acoustic/action replay ratio while interleaving learned control grades."""
    counts = Counter(cycle)
    lanes = [lane for lane in ("expression", "expression_tools", "expression_text") if counts[lane]]
    pools = {}
    rng = random.Random(seed)
    for lane in lanes:
        categories = {affect_selection_bucket(lane, sample) for sample in examples
                      if lane != "expression_tools" or include_reading_tools or sample.task == "conversational_reply"}
        if not categories:
            raise ValueError(f"No admitted contextual delivery targets for {lane}")
        pools[lane] = sorted(categories)
        rng.shuffle(pools[lane])
    rounds = max(math.ceil(len(pool) / counts[lane]) for lane, pool in pools.items())
    offsets = Counter()
    result = []
    for lane in cycle * rounds:
        if lane in pools:
            result.append(pools[lane][offsets[lane] % len(pools[lane])])
            offsets[lane] += 1
        else:
            result.append(lane)
    return tuple(result)


def group_first_expression_indices(train, indices, seed, *, role_pairs_first=False):
    """Replace only expression slots, using every recording before revisiting a recording in its bucket."""
    lanes = {}
    for index, item in enumerate(train):
        if item.expression_recording is not None:
            lanes.setdefault(item.target_kind, {}).setdefault(item.expression_recording, []).append(index)

    pair_rank = {}
    if role_pairs_first:
        pairs = sorted({item.expression_role_pair for item in train if item.expression_role_pair})
        random.Random(f"{seed}:expression-role-pairs").shuffle(pairs)
        pair_rank = {pair: rank for rank, pair in enumerate(pairs)}

    def variants(lane, recordings):
        rng = random.Random(f"{seed}:{lane}:expression-recordings")
        levels = {recording: [] for recording in recordings}
        last = None
        while True:
            order = list(recordings)
            rng.shuffle(order)
            if last is None and pair_rank:
                # Use the same first-pass scene order across performance and review buckets.
                order.sort(key=lambda recording: pair_rank.get(
                    train[recordings[recording][0]].expression_role_pair, len(pair_rank)))
            elif len(order) > 1 and order[0] == last:
                order[0], order[1] = order[1], order[0]
            for recording in order:
                available = levels[recording]
                if not available:
                    available.extend(recordings[recording])
                    rng.shuffle(available)
                last = recording
                yield available.pop()

    schedules = {lane: variants(lane, recordings) for lane, recordings in lanes.items()}
    return [next(schedules[train[i].target_kind]) if train[i].expression_recording is not None else i for i in indices]


def pin_non_expression_indices(train, indices, reference):
    """Keep the same replay examples while changing the size of expression buckets."""
    fixed = [step for step, index in enumerate(indices, 1) if train[index].expression_recording is None]
    slots = reference["fixed_non_expression_slots"]
    if reference["updates"] != len(indices) or [step for step, _ in slots] != fixed:
        raise ValueError("reference schedule has different non-expression positions")
    result = list(indices)
    for step, index in slots:
        current = train[indices[step - 1]]
        if (not 0 <= index < len(train) or train[index].expression_recording is not None
                or train[index].target_kind != current.target_kind):
            raise ValueError(f"reference schedule has a different replay lane at update {step}")
        result[step - 1] = index
    return result


def pin_expression_indices(train, indices, overrides):
    """Replace registered training cases while keeping the input modality of every update."""
    candidates = {}
    for index, item in enumerate(train):
        if item.expression_recording is None:
            continue
        lane = item.target_kind.split("/", 1)[0]
        identity = (lane, item.expression_case, item.expression_recording)
        if identity in candidates:
            raise ValueError(f"ambiguous expression training case: {identity}")
        candidates[identity] = index

    result = list(indices)
    seen_steps = set()
    for row in overrides:
        step = row["step"]
        if type(step) is not int or not 1 <= step <= len(indices) or step in seen_steps:
            raise ValueError(f"invalid or repeated expression override step: {step}")
        seen_steps.add(step)
        current = train[indices[step - 1]]
        lane = current.target_kind.split("/", 1)[0]
        identity = (row["lane"], tuple(row["case"]), row["recording_sha256"])
        if current.expression_recording is None or row["lane"] != lane or identity not in candidates:
            raise ValueError(f"expression override at update {step} does not match a training case in {lane}")
        result[step - 1] = candidates[identity]
    return result


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def pack(backplane, case):
    return pack_text_history(backplane, authored_history(case), case["tools"], case["id"])


def pack_text_history(backplane, history, tools, name, *, only_final=False, device="cuda"):
    options = backplane.thinking_controls()
    ids, labels = backplane.encoder.render_tokens_and_labels(history, tools, **options)
    start = len(history) - 1 if only_final else 2
    for i in range(start, len(history)):
        if history[i]["role"] != "assistant":
            continue
        prefix = backplane.encoder.render_tokens(history[:i], tools, add_generation_prompt=True, **options)
        if prefix != ids[:len(prefix)] or labels[len(prefix)] == -100:
            raise ValueError(f"native training and decoding prefixes differ in {name} at assistant turn {i}")
        if only_final:
            labels = [-100] * len(prefix) + labels[len(prefix):]
    if not ids or len(ids) != len(labels) or labels[0] != -100 or len(ids) > backplane.signature.context_limit:
        raise ValueError(f"invalid native supervised sequence in {name}")
    positions, target = zip(*[(i, label) for i, label in enumerate(labels[1:]) if label != -100], strict=True)
    return torch.tensor([ids], device=device), torch.tensor(positions, device=device), torch.tensor(target, device=device)


def pack_expression_transcript(backplane, prompt, sample, tools, *, response=None):
    messages = sample.messages(prompt)
    messages[-1]["content"] = sample.request
    messages.append({"role": "assistant", "content": sample.response if response is None else response})
    return pack_text_history(backplane, messages, tools, sample.name)


def cache_acoustic_target(sample):
    """Keep each frozen packed example in host memory until it is used."""
    tensors = ("input_ids", "inputs_embeds", "labels", "position_ids", "rope_delta")
    return replace(sample, **{name: value.detach().cpu() for name in tensors
                              if (value := getattr(sample, name)) is not None})


def answer_logits(backplane, sample):
    if isinstance(sample, Qwen4AudioInput):
        device = backplane.model.get_input_embeddings().weight.device
        expected = sample.labels[0, 1:].to(device)
        positions = expected.ne(-100).nonzero(as_tuple=True)[0]
        labels = expected[positions]
        inputs = {"inputs_embeds": sample.inputs_embeds.to(device), "ple_input_ids": sample.input_ids.to(device)}
    else:
        ids, positions, labels = sample
        inputs = {"input_ids": ids}
    cache = getattr(backplane, "frozen_prefix_cache", None)
    logits = (cache.forward(sample, inputs, positions) if cache is not None
              else backplane.model(**inputs, use_cache=False, logits_to_keep=positions).logits)
    return logits[0].float(), labels


def loss(backplane, sample):
    return F.cross_entropy(*answer_logits(backplane, sample))


def no_tool_loss(logits, tool_open_id):
    """Penalize the native tool opener on authored conversational answer positions."""
    alternatives = torch.cat((logits[:, :tool_open_id], logits[:, tool_open_id + 1:]), dim=-1)
    return F.softplus(logits[:, tool_open_id] - alternatives.logsumexp(dim=-1)).mean()


def checkpoint_adapted_layers(model, depth):
    """Recompute the edited decoder layers so their frozen expert copies live only as needed."""
    from torch.utils.checkpoint import checkpoint

    def wrap(forward):
        @wraps(forward)
        def run(*args, **kwargs):
            if not torch.is_grad_enabled():
                return forward(*args, **kwargs)
            return checkpoint(forward, *args, use_reentrant=False, **kwargs)

        return run

    for layer in model.model.layers[-depth:]:
        layer.forward = wrap(layer.forward)


def reuse_initial_validation(path, digest, recipe):
    if sha(path) != digest:
        raise ValueError("pinned initial validation receipt changed")
    parent = json.loads(path.with_name("recipe.json").read_text())
    fields = ("profile_sha256", "cases", "acoustic_recipe_sha256", "acoustic_feature_sha256", "expression_render_sha256",
              "expression_screen_sha256", "expression_loader_sha256", "expression_tool_definitions",
              "expression_tool_reading", "expression_text_tool_context")
    if any(json.dumps(parent.get(key), sort_keys=True) != json.dumps(recipe.get(key), sort_keys=True) for key in fields):
        raise ValueError("initial validation did not use the same model, inputs and tool conditions")
    measured = json.loads(path.read_text())
    if not measured.get("validation_groups") or not math.isfinite(measured["validation_loss"]):
        raise ValueError("pinned initial validation is incomplete")
    return measured


def transcript_teacher_target(logits, transcript_labels, acoustic_labels):
    """Keep the frozen transcript distribution only where it predicts the authored token."""
    if not torch.equal(transcript_labels, acoustic_labels):
        raise ValueError("acoustic and transcript answer tokens differ")
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite transcript teacher logits")
    agreed = logits.argmax(-1).eq(transcript_labels).nonzero(as_tuple=True)[0]
    return agreed.cpu(), logits[agreed].log_softmax(-1).cpu()


@torch.no_grad()
def capture_transcript_teachers(backplane, profile, train, indices, samples, tools):
    by_recording = {(sample.name, sample.level, sample.input_sha256): sample for sample in samples}
    targets, evidence = {}, []
    for index in dict.fromkeys(indices):
        item = train[index]
        if item.expression_case is None or not isinstance(item.sample, Qwen4AudioInput):
            continue
        sample = by_recording[(*item.expression_case, item.expression_recording)]
        tool_context = tools if item.no_tool_target else None
        teacher = pack_expression_transcript(backplane, profile["system_prompt"], sample, tool_context)
        logits, transcript_labels = answer_logits(backplane, teacher)
        acoustic_labels = item.sample.labels[0, 1:]
        acoustic_labels = acoustic_labels[acoustic_labels.ne(-100)]
        positions, logp = transcript_teacher_target(logits, transcript_labels, acoustic_labels.to(transcript_labels.device))
        if positions.numel():
            targets[index] = (positions, logp)
        evidence.append({
            "case": sample.name, "level": sample.level, "recording_sha256": sample.input_sha256,
            "tools_visible": tool_context is not None, "answer_tokens": len(acoustic_labels),
            "agreed_positions": positions.tolist(),
            "distribution_sha256": hashlib.sha256(logp.numpy().tobytes()).hexdigest(),
        })
    if not targets:
        raise ValueError("no scheduled transcript teacher agreed with an authored acoustic token")
    return targets, evidence


def reply_contrast_span(direct, echoed, *, tokens):
    direct_ids, direct_targets, direct_labels = direct
    echoed_ids, echoed_targets, echoed_labels = echoed
    divergence = next((i for i, (a, b) in enumerate(zip(direct_labels.tolist(), echoed_labels.tolist())) if a != b), None)
    if divergence is None:
        raise ValueError("the direct reply and echoed request have no contrastive token")
    cutoff = int(direct_targets[divergence])
    if cutoff != int(echoed_targets[divergence]) or not torch.equal(direct_ids[:, :cutoff], echoed_ids[:, :cutoff]):
        raise ValueError("the native contrastive pair has different prefixes")
    return slice(divergence, divergence + tokens)


def reply_contrast(direct, echoed, *, tokens=4):
    """Supervise only the first divergent content tokens of two native assistant turns."""
    packs = []
    for packed in (direct, echoed):
        targets = packed.labels[0].ne(-100).nonzero(as_tuple=True)[0]
        packs.append((packed.input_ids, targets, packed.labels[0, targets]))
    span = reply_contrast_span(*packs, tokens=tokens)

    def retain_span(packed, targets):
        labels = packed.labels
        positions = targets[span]
        masked = labels.new_full(labels.shape, -100)
        masked[:, positions] = labels[:, positions]
        return replace(packed, labels=masked)

    return retain_span(direct, packs[0][1]), retain_span(echoed, packs[1][1])


def expression_transcript_target(backplane, prompt, sample, tools, kind, alternative=None, *, tokens=4):
    """Pack the authored transcript reply with its admitted paired-role contrast."""
    if alternative is not None and sample.split != "train":
        raise ValueError("Quotation reply contrast must use training recordings")
    packed = pack_expression_transcript(backplane, prompt, sample, tools)
    contrast = None
    if alternative is not None:
        direct = pack_expression_transcript(backplane, prompt, sample, tools, response=sample.verbatim)
        rejected = pack_expression_transcript(backplane, prompt, sample, tools, response=alternative)
        span = reply_contrast_span(*((ids, positions + 1, labels) for ids, positions, labels in (direct, rejected)),
                                   tokens=tokens)
        contrast = tuple((ids[:, :int(positions[span][-1]) + 2].clone(),
                          positions[span].clone(), labels[span].clone())
                         for ids, positions, labels in (direct, rejected))
    return ScheduledTarget(kind, packed, contrast=contrast, expression_case=(sample.name, sample.level),
                           expression_recording=sample.input_sha256, expression_role_pair=sample.role_contrast,
                           no_tool_target=tools is not None, role_preference=contrast is not None)


def opposite_role_replies(samples):
    """Use the other authored reply from each admitted training scene."""
    scenes = {}
    for sample in samples:
        if not sample.role_contrast:
            continue
        if sample.split != "train":
            raise ValueError("Quotation reply contrast must use training recordings")
        replies = scenes.setdefault(sample.role_contrast, {})
        previous = replies.setdefault(sample.name, sample.verbatim)
        if previous != sample.verbatim:
            raise ValueError("Delivery variants must preserve the role's response words")
    alternatives = {}
    for scene, replies in scenes.items():
        perform, review = f"{scene}-perform", f"{scene}-review"
        if replies.keys() != {perform, review} or replies[perform] == replies[review]:
            raise ValueError("Quotation reply contrast requires two distinct responses from the same scene")
        alternatives[perform] = replies[review]
        alternatives[review] = replies[perform]
    return alternatives


def trim_answer_tail(sample):
    end = int(sample.labels[0].ne(-100).nonzero(as_tuple=True)[0][-1]) + 1
    return replace(
        sample, input_ids=sample.input_ids[:, :end].clone(), labels=sample.labels[:, :end].clone(),
        inputs_embeds=sample.inputs_embeds[:, :end].clone() if sample.inputs_embeds is not None else None,
        position_ids=sample.position_ids[..., :end].clone() if sample.position_ids is not None else None,
    )


def instruction_echo_contrast(backplane, messages, audio, preferred, tools, *, section=0, tokens=4):
    system = messages[0]
    instructions = system.get("content")
    if system.get("role") != "system" or not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("Instruction echo contrast requires the original nonempty system text")
    blocks = [block.strip() for block in re.split(r"\n\s*\n", instructions) if block.strip()]
    rejected = backplane.pack(messages, audio, tools=tools, response=blocks[section % len(blocks)])
    direct, echo = reply_contrast(preferred, rejected, tokens=tokens)
    return trim_answer_tail(direct), trim_answer_tail(echo)


def acoustic_replay(backplane, profile, recipe_path):
    from fit_qwen4_acoustic_connector import load_examples
    from training_suite.training.acoustic_projection import load_acoustic_connector

    recipe, read_speech, val_speech, teacher, heldout = load_examples(recipe_path)
    if Path(recipe["initial_connector"]).resolve() != profile["connector"] or not recipe.get("sample_cycle"):
        raise ValueError("mixed replay requires the serving connector and a stratified native acoustic recipe")
    connector = load_acoustic_connector(profile["connector"], device="cuda:0", dtype=torch.float32).requires_grad_(False)

    @torch.no_grad()
    def prepare(item, kind):
        frames = item.features.unsqueeze(0).to(device="cuda:0", dtype=torch.float32)
        sample = backplane.pack(item.messages, connector(frames), tools=item.tools,
                                audio_index=item.audio_index, response=item.response)
        return ScheduledTarget(kind, cache_acoustic_target(sample))

    train = [prepare(item, "clean_speech") for item in read_speech]
    train.extend(prepare(item, item.target_kind) for item in teacher)
    validation = {key: [prepare(item, key).sample for item in group] for key, group in heldout.items()}
    validation["clean_speech"] = [prepare(item, "clean_speech").sample for item in val_speech]
    return train, validation


def read_receipt_admission(args, tools):
    from prism_read_receipt_trajectories import REQUESTS, SCHEMA

    manifest = json.loads(args.read_receipt_data.read_text())
    renders = json.loads(args.read_receipt_renders.read_text())
    screen = json.loads(args.read_receipt_screen.read_text())
    if (manifest["schema"] != SCHEMA or renders["source_sha256"] != sha(args.read_receipt_data)
            or screen["source_sha256"] != renders["source_sha256"]
            or screen["renders_sha256"] != sha(args.read_receipt_renders)):
        raise ValueError("read-receipt admission sources do not match")
    archived = {item["function"]["name"]: item for item in manifest["tools"]}
    visible = {item["function"]["name"]: item for item in tools}
    if any(name not in visible or visible[name] != archived[name] for name in REQUESTS):
        raise ValueError("read-receipt targets must use the serving tool schemas")
    recordings = renders["recordings"]
    if (len(manifest["rows"]) != len(recordings) or {row["id"] for row in manifest["rows"]} != recordings.keys()
            or recordings.keys() != screen["outcomes"].keys()):
        raise ValueError("read-receipt recording inventory differs from the authored rows")
    root = args.read_receipt_renders.parent.resolve()
    admitted = {}
    identity = {}
    for row in manifest["rows"]:
        name = row["id"]
        recorded, screened = recordings[name], screen["outcomes"][name]
        path = (root / recorded["waveform"]).resolve(strict=True)
        if (not path.is_relative_to(root) or recorded["waveform_sha256"] != screened["waveform_sha256"]
                or sha(path) != screened["waveform_sha256"]):
            raise ValueError(f"read-receipt recording changed for {name}")
        if screened["number_normalized_word_error_rate"] == 0 and row["split"] != "holdout":
            admitted[name] = path
            identity[name] = screened["waveform_sha256"]
    for split in ("train", "validation"):
        expected = Counter({family: 0 for family in (*REQUESTS, "conversation")})
        for row in manifest["rows"]:
            if row["split"] == split and row["id"] in admitted:
                family = row["first"][-1]["tool_calls"][0]["function"]["name"] if "first" in row else "conversation"
                expected[family] += 1
        if min(expected.values()) < (2 if split == "train" else 1):
            raise ValueError(f"read-receipt acoustic coverage missing in {split}: {dict(expected)}")
    return manifest["rows"], admitted, identity


def read_receipt_serving_prompt(history, catalog):
    from sophon_harness.tools import active_tools
    from training_suite.sophon_harness_session import phosphor_round_prompt

    visible = active_tools(catalog, history, 1)
    return phosphor_round_prompt(history, visible, 1), visible


@torch.no_grad()
def pack_read_receipts(backplane, profile, catalog, embed_pcm, rows, admitted):
    training = []
    validation = {name: [] for name in READ_RECEIPT_CYCLE}
    system = {"role": "system", "content": _speech_prompt(profile["system_prompt"], profile.get("speech_expression"))}
    for row in rows:
        if row["split"] == "holdout":
            continue
        encoded = None
        if path := admitted.get(row["id"]):
            with wave.open(str(path), "rb") as stream:
                if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, 16000):
                    raise ValueError("native read receipt requires mono 16 kHz PCM16")
                encoded = embed_pcm(stream.readframes(stream.getnframes()), Event())
            if encoded is None:
                raise ValueError(f"native Omni encoder returned no rows for {row['id']}")
        for field, lane in (("first", "read_select"), ("close", "read_close"), ("conversation", "read_conversation")):
            if field not in row:
                continue
            target = row[field][-1]
            prompt, tools = read_receipt_serving_prompt([system, *row[field][:-1]], catalog)
            kind = f"{lane}_text"
            text = pack_text_history(backplane, [*prompt, target], tools, row["id"], only_final=True)
            examples = [ScheduledTarget(kind, text)]
            if encoded is not None:
                acoustic = [prompt[0], {**prompt[1], "content": ""}, *prompt[2:]]
                sample = backplane.pack(acoustic, encoded, tools=tools, audio_index=1, response=target)
                examples.append(ScheduledTarget(f"{lane}_audio", cache_acoustic_target(sample)))
            if row["split"] == "train":
                training.extend(examples)
            else:
                for example in examples:
                    validation[example.target_kind].append(example.sample)
    return training, validation


def pack_literal_arguments(backplane, profile, targets, catalog, *, device="cuda"):
    from training_suite.sophon_harness_session import phosphor_live_prompt

    live = phosphor_live_prompt(profile["system_prompt"])
    system = {"role": "system", "content": _speech_prompt(live, profile.get("speech_expression"))}
    training = []
    validation = {kind: [] for kind in LITERAL_ARGUMENT_CYCLE if kind != "typed"}
    for target in targets:
        prompt, tools = read_receipt_serving_prompt([system, *target.history[:-1]], catalog)
        sample = pack_text_history(backplane, [*prompt, target.history[-1]], tools, target.name,
                                   only_final=True, device=device)
        _, positions, labels = sample
        if int(positions[0]) + 1 != target.prefix_tokens or labels.numel() != target.supervised_tokens:
            raise ValueError(f"literal-argument native token span changed for {target.name}/{target.stage}")
        if target.split == "train":
            training.append(ScheduledTarget(target.kind, sample))
        else:
            validation[target.kind].append(sample)
    return training, validation


def independent_eval(backplane, cases, path, token_budget):
    runtime = NativeTurnRuntime(backplane)
    results = []
    with path.open("x") as log:
        for case in cases:
            available = [entry for round_ in case["rounds"] for entry in round_]

            def dispatch(call, _cancelled):
                for name, args, status, value in available:
                    if call.name == name and same_arguments(call.arguments, args):
                        return tool_receipt(call, status, value)
                return tool_receipt(call, "error", {"message": "No record matches those arguments."})

            turns, receipts = [], []
            error = None
            try:
                for event in runtime.run_committed_turn(case["messages"], tools=case["tools"], dispatch=dispatch,
                                                        max_new_tokens=token_budget, speak=False, cancelled=Event()):
                    if isinstance(event, NativeAssistantTurn):
                        turns.append(event)
                    elif isinstance(event, NativeToolResult):
                        receipts.append(event)
            except (RuntimeError, ValueError, TimeoutError) as exc:
                if isinstance(exc, torch.OutOfMemoryError):
                    raise
                error = str(exc)
            calls = [turn.calls for turn in turns if turn.calls]
            expected = case["rounds"]
            rounds_ok = len(calls) == len(expected) and all(
                len(got) == len(wanted) and all(any(call.name == name and same_arguments(call.arguments, args)
                                                  for call in got) for name, args, _, _ in wanted)
                for got, wanted in zip(calls, expected)
            )
            linked = [item.call for item in receipts] == [call for group in calls for call in group]
            answer = turns[-1].text if turns and not turns[-1].calls else ""
            grounded = all(normalize(term) in normalize(answer) for term in case["required"])
            row = {"id": case["id"], "kind": case["kind"], "passed": not error and rounds_ok and linked and grounded,
                   "exact_rounds": rounds_ok, "linked": linked, "grounded": grounded, "error": error,
                   "turns": [turn.as_message() for turn in turns], "receipts": [item.as_message() for item in receipts]}
            results.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
    return {"cases": len(results), "passed": sum(row["passed"] for row in results),
            "by_kind": dict(Counter(row["kind"] for row in results if row["passed"])),
            "exact_rounds": sum(row["exact_rounds"] for row in results), "log": str(path), "log_sha256": sha(path)}


@torch.no_grad()
def validation_loss(backplane, cohort, on_sample):
    def scores():
        for sample in cohort:
            yield float(loss(backplane, sample))
            on_sample()

    return sum(scores()) / len(cohort)


def mixed_validation(backplane, groups, *, update):
    done = 0
    total = sum(map(len, groups.values()))

    def report():
        print(json.dumps({"phase": "validation", "update": update, "done": done, "total": total}), flush=True)

    def on_sample():
        nonlocal done
        done += 1
        if done % 8 == 0 or done == total:
            report()

    report()
    losses = {kind: validation_loss(backplane, samples, on_sample) for kind, samples in groups.items()}
    typed = losses["typed"]
    if len(losses) == 1:
        return typed, losses
    auxiliary = sum(value for kind, value in losses.items() if kind != "typed") / (len(losses) - 1)
    return (typed + auxiliary) / 2, losses


def save_state(path, identity, step, parameters, optimizer, *, best_loss):
    temp = path.with_suffix(".tmp")
    torch.save({"identity": identity, "step": step, "best_loss": best_loss, "optimizer": optimizer.state_dict(),
                "tensors": {name: param.detach().cpu() for name, param in parameters.items()}}, temp)
    temp.replace(path)


def expression_eval(backplane, profile, examples, audio, path, *, transcripts=None, tools=None, on_case=None):
    from training_suite.evals.transcription import word_error_rate
    from training_suite.sophon_speech import MARKUP, validate_speech_text
    from training_suite.sophon_affect import split_affect

    rows = []
    for example in examples:
        error = None
        answer = ""
        valid_cues = False
        calls = []
        try:
            messages = example.messages(profile["system_prompt"])
            if transcripts is not None:
                messages[-1]["content"] = transcripts[example.name]
            reply = backplane.complete_turn(
                messages, media=audio[example.input_sha256] if transcripts is None else None, tools=tools,
                max_new_tokens=profile["max_new_tokens"], cancelled=Event(),
            )
            if reply is not None:
                calls = [call.name for call in reply.calls]
            if reply is not None and not reply.calls and reply.text:
                answer = reply.text
                validate_speech_text(answer)
                valid_cues = True
        except (ValueError, RuntimeError) as exc:
            if isinstance(exc, torch.OutOfMemoryError):
                raise
            error = str(exc)
        expected = [marker.group() for marker in MARKUP.finditer(example.response)]
        observed = [marker.group() for marker in MARKUP.finditer(answer)]
        wer = word_error_rate(example.verbatim, MARKUP.sub("", answer).strip()) if valid_cues else 1.0
        exact_placement = valid_cues and wer == 0 and cue_locations(example.response) == cue_locations(answer)
        rows.append({"id": example.name, "style": example.style, "level": example.level, "task": example.task,
                     "answer": answer,
                     "expected": example.response, "wer": wer, "valid_cues": valid_cues, "error": error,
                     **({"unrequested_tools": calls} if tools is not None or example.role_contrast else {}),
                     **({"role_contrast": example.role_contrast, "role": example.name.rsplit("-", 1)[1]}
                        if example.role_contrast else {}),
                     "cue_sequence_exact": valid_cues and expected == observed,
                     "exact_words_and_cue_positions": exact_placement})
        if example.affect_enabled:
            expected_control, _ = split_affect(example.response)
            selected_control = split_affect(answer)[0] if valid_cues else None
            rows[-1].update(expected_affect=expected_control.as_dict() if expected_control else None,
                            selected_affect=selected_control.as_dict() if selected_control else None,
                            affect_exact=valid_cues and selected_control == expected_control)
        if on_case is not None:
            on_case(rows[-1])
    fixed = [row for row in rows if row["task"] == "fixed_reading"]
    result = {"cases": len(rows), "fixed_word_cases": len(fixed), "conversational_cases": len(rows) - len(fixed),
              "exact_words": sum(row["wer"] == 0 for row in fixed),
              "exact_cue_sequences": sum(row["cue_sequence_exact"] for row in fixed),
              "exact_words_and_cues": sum(row["wer"] == 0 and row["cue_sequence_exact"] for row in fixed),
              "exact_words_and_cue_positions": sum(row["exact_words_and_cue_positions"] for row in fixed), "rows": rows}
    affect_rows = [row for row in rows if "affect_exact" in row]
    if affect_rows:
        expressive = [row for row in affect_rows if row["expected_affect"] is not None]
        neutral = [row for row in affect_rows if row["expected_affect"] is None]
        result["learned_affect"] = {"expressive_cases": len(expressive),
                                    "expressive_exact": sum(row["affect_exact"] for row in expressive),
                                    "neutral_cases": len(neutral),
                                    "neutral_exact": sum(row["affect_exact"] for row in neutral)}
    if tools is not None:
        result["turns_with_unrequested_tools"] = sum(bool(row["unrequested_tools"]) for row in rows)
        result["speakable_replies"] = sum(row["valid_cues"] for row in rows)
    role_rows = [row for row in rows if "role_contrast" in row]
    if role_rows:
        perform = [row for row in role_rows if row["role"] == "perform"]
        reviews = [row for row in role_rows if row["role"] == "review"]
        result["role_contrast"] = {
            "scenes": len({row["role_contrast"] for row in role_rows}),
            "perform_cases": len(perform),
            "verbatim_performances": sum(row["valid_cues"] and row["wer"] == 0 for row in perform),
            "review_cases": len(reviews),
            "speakable_replies_to_review_requests": sum(row["valid_cues"] for row in reviews),
            "turns_with_unrequested_tools": sum(bool(row["unrequested_tools"]) for row in role_rows),
        }
    write_json(path, result)
    return result


def cue_locations(text):
    from training_suite.sophon_speech import MARKUP

    locations = []
    for marker in MARKUP.finditer(text):
        prefix = MARKUP.sub("", text[:marker.start()]).casefold()
        lexical_offset = sum(map(len, re.findall(r"\w+", prefix)))
        locations.append((marker.group(), lexical_offset))
    return locations


def fit(args, backplane, profile, receipt, expression=None, embed_pcm=None, expression_tools=None, literal_arguments=None):
    from training_suite.training.acoustic_projection import scheduled_examples

    cases = {split: list(make_cases(split)) for split in ("train", "validation", "holdout")}
    recipe = {"schema": SCHEMA, "cases": cases, "seed": args.seed, "depth": args.depth, "rank": args.rank,
              "alpha": args.rank, "profile_sha256": sha(args.profile), "updates": args.updates, "lr": args.learning_rate,
              "routine_sha256": sha(Path(__file__)), "torch": str(torch.__version__),
              "packed_acoustic_storage": "host"}
    if args.defer_generation_eval or literal_arguments:
        recipe["generation_evaluation"] = receipt["generation_evaluation"] = "pending_deployed_harness"
    if args.checkpoint_adapted_layers:
        recipe["activation_checkpointing"] = "non_reentrant_adapted_layers"
    if args.frozen_prefix_cache_mib:
        recipe["frozen_prefix_cache"] = {"max_mib": args.frozen_prefix_cache_mib, "verification": "exact_original_native_validation_logits",
                                           "implementation_sha256": sha(Path(__file__).with_name("prism_frozen_prefix_cache.py"))}
    if args.no_tool_loss_weight:
        recipe["no_tool_loss_weight"] = args.no_tool_loss_weight
    if args.pinned_tool_context:
        recipe["pinned_tool_context_sha256"] = sha(args.pinned_tool_context)
    if args.initial_validation:
        recipe["initial_validation_sha256"] = args.initial_validation_sha256
    cycle = ACOUSTIC_CYCLE
    reviewed_preferences = {}
    transcript_tools = expression_tools if args.expression_text_tool_context else None
    echo_tasks = ("conversational_reply",)
    if args.expression_reading_echo_contrast:
        echo_tasks += ("fixed_reading",)
        recipe["expression_echo_tasks"] = echo_tasks
    if expression:
        from prism_expression_fit_data import media_for

        if expression_tools is None:
            cycle += ("expression",) * 6
        else:
            cycle += ("expression", "expression_tools") * 3
            recipe["expression_tool_definitions"] = expression_tools
            if args.expression_tool_reading:
                recipe["expression_tool_reading"] = True
        if args.expression_text_replay:
            cycle += ("expression_text",) * 2
            if args.expression_text_tool_context:
                recipe["expression_text_tool_context"] = True
        if args.affect_selection_receipt:
            cycle = balanced_affect_selection_cycle(cycle, expression["train"], args.seed,
                                                      include_reading_tools=args.expression_tool_reading)
            recipe["affect_selection_sampling"] = "balanced_style_grade_with_original_rehearsal_ratio"
            if expression_tools is not None and args.expression_tool_reading:
                recipe["affect_selection_audio_contexts"] = "all_tasks_with_and_without_initial_tools"
        elif args.expression_balance_cues:
            cycle = balanced_expression_cycle(cycle)
        if args.expression_group_first:
            recipe["expression_recording_schedule"] = (
                "role_pairs_first_v1" if args.expression_role_pairs_first else "group_first_v1"
            )
        if args.expression_replay_schedule:
            recipe["expression_replay_schedule_sha256"] = sha(args.expression_replay_schedule)
        if args.expression_case_schedule:
            recipe["expression_case_schedule_sha256"] = sha(args.expression_case_schedule)
        if args.affect_selection_receipt:
            recipe.update(affect_selection_evidence_sha256=args.affect_selection_evidence_sha256,
                          affect_selection_registration_sha256=sha(args.affect_selection_receipt / "registration.json"))
        else:
            recipe.update(expression_render_sha256=sha(args.expression_renders),
                          expression_screen_sha256=sha(args.expression_screen))
        recipe.update(expression_loader_sha256=sha(Path(__file__).with_name("prism_expression_fit_data.py")),
                      expression_counts={split: len(items) for split, items in expression.items()})
        if args.expression_echo_contrast or args.expression_instruction_echo_contrast:
            recipe.update(expression_echo_tokens=4, expression_echo_margin=0.5)
        if args.expression_echo_contrast:
            recipe["expression_echo_contrast"] = args.expression_echo_contrast
        if args.expression_role_reply_contrast:
            recipe["expression_role_reply_contrast"] = "same_scene_opposite_role_verbatim"
            recipe["expression_role_reply_contrast_lanes"] = (
                ["audio", "transcript"] if args.expression_text_replay else ["audio"])
        if args.expression_instruction_echo_contrast:
            recipe["expression_instruction_echo_contrast"] = args.expression_instruction_echo_contrast
            recipe["expression_instruction_echo_source"] = "system_paragraph_by_recording_and_tool_context"
        if args.expression_transcript_distill_weight:
            recipe.update(expression_transcript_distill_weight=args.expression_transcript_distill_weight,
                          expression_transcript_teacher="initial_adapter_authored_argmax_agreement")
        if args.expression_review:
            from capture_prism_expression_preferences import load_reviewed_preferences

            reviewed_preferences, observations_sha256 = load_reviewed_preferences(
                args.expression_review, args.expression_review_sha256, expression["train"], recipe,
            )
            recipe.update(expression_review_sha256=args.expression_review_sha256,
                          expression_observations_sha256=observations_sha256,
                          expression_reviewed_targets=len(reviewed_preferences),
                          expression_review_loader_sha256=sha(Path(__file__).with_name(
                              "capture_prism_expression_preferences.py")),
                          )
    read_admission = None
    read_catalog = None
    if args.read_receipt_data:
        read_admission = read_receipt_admission(args, expression_tools)
        context = json.loads(args.read_receipt_context.read_text())
        if (context["schema"] != "robit.prism-read-receipt-native-context.v1"
                or context["profile_sha256"] != sha(args.profile)
                or context["fixture_sha256"] != sha(args.read_receipt_data)
                or context["initial_tools"] != expression_tools):
            raise ValueError("read-receipt fit differs from the verified serving context")
        read_catalog = context["serving_catalog"]
        cycle = mix_read_receipt_cycle(cycle)
        recipe["read_receipts"] = {
            "dataset_sha256": sha(args.read_receipt_data), "render_sha256": sha(args.read_receipt_renders),
            "screen_sha256": sha(args.read_receipt_screen), "admitted_waveforms": read_admission[2],
            "serving_context_sha256": sha(args.read_receipt_context),
        }
    if args.acoustic_recipe:
        acoustic_source = json.loads(args.acoustic_recipe.read_text())
        cache = Path(acoustic_source["feature_cache"]) / acoustic_source["feature_extractor_sha256"]
        features = {item.name: sha(item) for item in sorted(cache.glob("*.safetensors"))}
        if not features:
            raise ValueError("mixed receipt fit needs a complete donor feature cache")
        recipe["acoustic_recipe_sha256"] = sha(args.acoustic_recipe)
        recipe["acoustic_feature_sha256"] = features
        recipe["acoustic_cycle"] = cycle
    if literal_arguments:
        recipe["literal_arguments"] = literal_arguments[2]
    recipe_bytes = json.dumps(recipe, sort_keys=True).encode()
    identity = hashlib.sha256(recipe_bytes).hexdigest()
    if args.resume and sha(args.out / "recipe.json") != identity:
        raise ValueError("resume recipe differs from the pinned input and hyperparameters")
    if not args.resume:
        (args.out / "recipe.json").write_bytes(recipe_bytes)
    train = [ScheduledTarget("typed", pack(backplane, case)) for case in cases["train"]]
    validation = {"typed": [pack(backplane, case) for case in cases["validation"]]}
    if args.acoustic_recipe:
        acoustic_train, acoustic_validation = acoustic_replay(backplane, profile, args.acoustic_recipe)
        train.extend(acoustic_train)
        validation.update(acoustic_validation)
    if read_admission is not None:
        read_train, read_validation = pack_read_receipts(
            backplane, profile, read_catalog, embed_pcm, *read_admission[:2],
        )
        train.extend(read_train)
        validation.update(read_validation)
    if literal_arguments:
        literal_train, literal_validation = pack_literal_arguments(backplane, profile, *literal_arguments[:2])
        train.extend(literal_train)
        validation.update(literal_validation)
    if expression:
        audio = media_for((sample for items in expression.values() for sample in items), embed_pcm, device="cpu")
        role_alternatives = opposite_role_replies(expression["train"]) if args.expression_role_reply_contrast else {}

        @torch.no_grad()
        def pack_expression(sample, tools=None, kind="expression"):
            messages = sample.messages(profile["system_prompt"])
            encoded = audio[sample.input_sha256]
            packed = backplane.pack(messages, encoded, tools=tools, response=sample.response)
            contrast = None
            instruction_contrast = None
            alternative = reviewed_preferences.get((sample.name, sample.level, sample.input_sha256, tools is not None))
            role_alternative = role_alternatives.get(sample.name) if alternative is None else None
            request_echo = alternative is None and role_alternative is None and args.expression_echo_contrast and sample.task in echo_tasks
            instruction_echo = args.expression_instruction_echo_contrast and sample.task == "conversational_reply"
            if request_echo or instruction_echo or role_alternative is not None:
                # Keep expression tags in the main target and compare lexical reply starts separately.
                preferred = backplane.pack(messages, encoded, tools=tools, response=sample.verbatim)
            if alternative is not None:
                rejected = backplane.pack(messages, encoded, tools=tools, response=alternative)
                contrast = reply_contrast(packed, rejected, tokens=recipe["expression_echo_tokens"])
            elif role_alternative is not None:
                rejected = backplane.pack(messages, encoded, tools=tools, response=role_alternative)
                direct, opposite = reply_contrast(preferred, rejected, tokens=recipe["expression_echo_tokens"])
                contrast = trim_answer_tail(direct), trim_answer_tail(opposite)
            elif request_echo:
                echoed = backplane.pack(messages, encoded, tools=tools, response=sample.request)
                contrast = reply_contrast(preferred, echoed, tokens=recipe["expression_echo_tokens"])
            if instruction_echo:
                instruction_contrast = instruction_echo_contrast(
                    backplane, messages, encoded, preferred, tools,
                    section=int(sample.input_sha256[:8], 16) + int(tools is not None),
                    tokens=recipe["expression_echo_tokens"],
                )
            if args.affect_selection_receipt:
                kind = affect_selection_bucket(kind, sample)
            elif args.expression_balance_cues:
                kind = expression_sampling_kind(kind, sample)
            if contrast is not None:
                contrast = tuple(cache_acoustic_target(value) for value in contrast)
            if instruction_contrast is not None:
                instruction_contrast = tuple(cache_acoustic_target(value) for value in instruction_contrast)
            return ScheduledTarget(kind, cache_acoustic_target(packed), contrast, (sample.name, sample.level), sample.input_sha256,
                                   observed_preference=alternative is not None, no_tool_target=tools is not None,
                                   expression_role_pair=sample.role_contrast, instruction_contrast=instruction_contrast,
                                   role_preference=role_alternative is not None)

        @torch.no_grad()
        def pack_expression_validation(sample, tools=None):
            return cache_acoustic_target(backplane.pack(sample.messages(profile["system_prompt"]), audio[sample.input_sha256],
                                                        tools=tools, response=sample.response))

        all_affect_contexts = bool(args.affect_selection_receipt and args.expression_tool_reading)

        def reading_tools(sample):
            if not all_affect_contexts and args.expression_tool_reading and sample.task == "fixed_reading":
                return expression_tools
            return None

        def tool_samples(samples):
            return [sample for sample in samples if all_affect_contexts or sample.task == "conversational_reply"]

        train.extend(pack_expression(sample, reading_tools(sample)) for sample in expression["train"])
        validation["expression"] = [pack_expression_validation(sample, reading_tools(sample))
                                    for sample in expression["validation"]]
        if expression_tools is not None:
            train.extend(pack_expression(sample, expression_tools, "expression_tools")
                         for sample in tool_samples(expression["train"]))
            tool_validation = tool_samples(expression["validation"])
            if tool_validation:
                validation["expression_tools"] = [pack_expression_validation(sample, expression_tools)
                                                   for sample in tool_validation]
            tool_holdout = tool_samples(expression["holdout"])
            frozen_expression_tools = args.out / "expression-reference-tools-present.json"
        if args.expression_text_replay:
            @torch.no_grad()
            def pack_expression_text(sample):
                return pack_expression_transcript(backplane, profile["system_prompt"], sample, transcript_tools)

            for sample in expression["train"]:
                kind = "expression_text"
                if args.affect_selection_receipt:
                    kind = affect_selection_bucket(kind, sample)
                elif args.expression_balance_cues:
                    kind = expression_sampling_kind(kind, sample)
                train.append(expression_transcript_target(
                    backplane, profile["system_prompt"], sample, transcript_tools, kind,
                    role_alternatives.get(sample.name), tokens=recipe.get("expression_echo_tokens", 4),
                ))
            validation["expression_text"] = [pack_expression_text(sample) for sample in expression["validation"]]
        initial_expression = args.out / "expression-reference.json"
        if not args.resume and not args.defer_generation_eval:
            if expression_tools is not None:
                expression_eval(backplane, profile, tool_holdout, audio, frozen_expression_tools, tools=expression_tools)
            expression_eval(backplane, profile, expression["holdout"], audio, initial_expression)
        if args.expression_text_replay:
            holdout_transcripts = {sample.name: sample.request for sample in expression["holdout"]}
            frozen_text = args.out / "expression-reference-transcript.json"
            frozen_tools = args.out / "expression-reference-tools.jsonl"
            if not args.resume and not args.defer_generation_eval:
                expression_eval(backplane, profile, expression["holdout"], None, frozen_text,
                                transcripts=holdout_transcripts, tools=transcript_tools)
                independent_eval(backplane, cases["holdout"], frozen_tools, profile["max_new_tokens"])
    torch.manual_seed(args.seed)
    if "adapter" in profile["qwen4"]:
        targets = attention_output_targets(backplane.model, args.depth)
        if targets != receipt["runtime"]["native_attention_adapter_targets"]:
            raise ValueError("loaded receipt adapter depth differs from the training recipe")
        adapters = {name: backplane.model.get_submodule(name) for name in targets}
        if any(adapter.down.shape[0] != args.rank or adapter.gain != 1 for adapter in adapters.values()):
            raise ValueError("loaded receipt adapter scale differs from the training recipe")
    else:
        adapters = install_adapter(backplane.model, args.depth, args.rank, args.rank)
    parameters = adapter_parameters(adapters)
    for parameter in parameters.values():
        parameter.requires_grad_(True)
    if args.checkpoint_adapted_layers:
        checkpoint_adapted_layers(backplane.model, args.depth)
    if args.frozen_prefix_cache_mib:
        from prism_frozen_prefix_cache import FrozenPrefixCache
        backplane.frozen_prefix_cache = FrozenPrefixCache(backplane.model, args.depth, args.frozen_prefix_cache_mib)
    if args.no_tool_loss_weight:
        tool_open_id, = backplane.tokenizer.tokenize_segment("<tool_call>", allow_special=True)
    optimizer = torch.optim.AdamW(parameters.values(), lr=args.learning_rate)
    checkpoint = args.out / "state.pt"
    if args.acoustic_recipe:
        indices = scheduled_examples(train, cycle, args.updates, args.seed)
        if args.expression_replay_schedule:
            reference = json.loads(args.expression_replay_schedule.read_text())
            indices = pin_non_expression_indices(train, indices, reference)
        if args.expression_group_first:
            reference_indices = indices
            indices = group_first_expression_indices(
                train, reference_indices, args.seed, role_pairs_first=args.expression_role_pairs_first,
            )
            if args.expression_case_schedule:
                overrides = json.loads(args.expression_case_schedule.read_text())
                indices = pin_expression_indices(train, indices, overrides["overrides"])
            write_json(args.out / "recording-schedule.json", {
                "recipe_sha256": identity, "updates": len(indices),
                "fixed_non_expression_slots": [
                    [step, index] for step, index in enumerate(indices, 1) if train[index].expression_recording is None
                ],
                "expression_slots": [
                    {"step": step, "bucket": train[index].target_kind, "case": train[index].expression_case,
                     "recording_sha256": train[index].expression_recording, "reference_case": train[prior].expression_case,
                     "reference_recording_sha256": train[prior].expression_recording}
                    for step, (index, prior) in enumerate(zip(indices, reference_indices, strict=True), 1)
                    if train[index].expression_recording is not None
                ],
            })
    elif literal_arguments:
        indices = scheduled_examples(train, LITERAL_ARGUMENT_CYCLE, args.updates, args.seed)
        names = [case["id"] for case in cases["train"]] + [
            target.name for target in literal_arguments[0] if target.split == "train"
        ]
        schedule = [{"step": step, "lane": train[index].target_kind, "case": names[index]}
                    for step, index in enumerate(indices, 1)]
        path = args.out / "literal-argument-schedule.json"
        if args.resume:
            if json.loads(path.read_text()) != schedule:
                raise ValueError("literal-argument exposure changed on resume")
        else:
            write_json(path, schedule)
        receipt["literal_argument_exposure"] = {"schedule_sha256": sha(path),
                                                "updates_by_lane": dict(Counter(row["lane"] for row in schedule))}
    else:
        rng = random.Random(args.seed)
        indices = []
        while len(indices) < args.updates:
            indices.extend(rng.sample(range(len(train)), len(train)))
    if reviewed_preferences:
        reviewed_indices = [index for index in indices[:args.updates] if train[index].observed_preference]
        if len(set(reviewed_indices)) != len(reviewed_preferences):
            raise ValueError("the optimizer schedule does not visit every reviewed expression preference")
        receipt["reviewed_preference_updates"] = len(reviewed_indices)
    transcript_teachers = {}
    if args.expression_transcript_distill_weight:
        transcript_teachers, evidence = capture_transcript_teachers(
            backplane, profile, train, indices[:args.updates], expression["train"], expression_tools,
        )
        teacher_path = args.out / "transcript-teachers.json"
        if args.resume:
            if json.loads(teacher_path.read_text()) != evidence:
                raise ValueError("transcript teacher distributions changed on resume")
        else:
            write_json(teacher_path, evidence)
        receipt["expression_transcript_teachers"] = {
            "sha256": sha(teacher_path), "targets": len(transcript_teachers),
            "agreed_tokens": sum(len(row["agreed_positions"]) for row in evidence),
            "updates": sum(index in transcript_teachers for index in indices[:args.updates]),
        }
        print(json.dumps({"status": "expression_transcript_teachers_ready",
                          **receipt["expression_transcript_teachers"]}), flush=True)
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"] != identity or state["tensors"].keys() != parameters.keys():
            raise ValueError("resume state does not belong to this adapter and data")
        with torch.no_grad():
            for name, param in parameters.items():
                param.copy_(state["tensors"][name])
        optimizer.load_state_dict(state["optimizer"])
        start, best = state["step"], state["best_loss"]
    else:
        start = 0
        if args.initial_validation:
            initial = reuse_initial_validation(args.initial_validation, args.initial_validation_sha256, recipe)
            best = initial["validation_loss"]
        else:
            best, initial_groups = mixed_validation(backplane, validation, update=0)
            initial = {"validation_loss": best, "validation_groups": initial_groups}
        write_json(args.out / "initial.json", initial)
    metadata = {"schema": SCHEMA, "base_index_sha256": sha(profile["model"] / "model.safetensors.index.json"),
                "base_config_sha256": sha(profile["model"] / "config.json"), "depth": str(args.depth),
                "rank": str(args.rank), "alpha": str(args.rank), "recipe_sha256": identity}
    artifact = args.out / "attention.safetensors"
    validation_log = []
    for step in range(start, args.updates):
        optimizer.zero_grad(set_to_none=True)
        index = indices[step]
        item = train[index]
        logits, labels = answer_logits(backplane, item.sample)
        value = F.cross_entropy(logits, labels)
        unwanted_tool = None
        if args.no_tool_loss_weight and item.no_tool_target:
            unwanted_tool = no_tool_loss(logits, tool_open_id)
            value = value + args.no_tool_loss_weight * unwanted_tool
        transcript_kl = None
        if index in transcript_teachers:
            positions, teacher_logp = (tensor.to(logits.device) for tensor in transcript_teachers[index])
            transcript_kl = F.kl_div(logits[positions].log_softmax(-1), teacher_logp,
                                     log_target=True, reduction="batchmean")
            value = value + args.expression_transcript_distill_weight * transcript_kl
            del positions, teacher_logp
        del logits, labels
        contrast_loss = None
        if item.contrast is not None:
            direct, rejected = item.contrast
            contrast_loss = F.softplus(loss(backplane, direct) - loss(backplane, rejected)
                                       + recipe["expression_echo_margin"])
            value = value + args.expression_echo_contrast * contrast_loss
        value.backward()
        reported_loss = float(value.detach())
        instruction_loss = None
        if item.instruction_contrast is not None:
            direct, rejected = item.instruction_contrast
            instruction_loss = F.softplus(loss(backplane, direct) - loss(backplane, rejected)
                                          + recipe["expression_echo_margin"])
            # Release the main objective's saved activations before the extra pair.
            weighted_instruction = args.expression_instruction_echo_contrast * instruction_loss
            weighted_instruction.backward()
            reported_loss += float(weighted_instruction.detach())
        gradient = float(torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0, error_if_nonfinite=True))
        optimizer.step()
        row = {"step": step + 1, "target_kind": item.target_kind, "training_loss": reported_loss, "grad_norm": gradient}
        if item.expression_case is not None:
            row["expression_case"], row["expression_level"] = item.expression_case
        if contrast_loss is not None:
            key = "echo_contrast_loss"
            if item.observed_preference:
                key = "observed_preference_loss"
            elif item.role_preference:
                key = "role_reply_contrast_loss"
            row[key] = float(contrast_loss.detach())
        if instruction_loss is not None:
            row["instruction_echo_loss"] = float(instruction_loss.detach())
        if transcript_kl is not None:
            row["expression_transcript_kl"] = float(transcript_kl.detach())
        if unwanted_tool is not None:
            row["no_tool_loss"] = float(unwanted_tool.detach())
        if (step + 1) % args.save_every == 0 or step + 1 == args.updates:
            heldout_loss, group_losses = mixed_validation(backplane, validation, update=step + 1)
            row["validation_loss"] = heldout_loss
            row["validation_groups"] = group_losses
            if math.isfinite(heldout_loss) and (heldout_loss < best or not artifact.exists()):
                best = heldout_loss
                temporary = artifact.with_suffix(".tmp")
                save_file({name: p.detach().cpu() for name, p in parameters.items()}, temporary,
                          {**metadata, "checkpoint_update": str(step + 1)})
                temporary.replace(artifact)
            validation_log.append(row)
        if (step + 1) % (args.state_every or args.save_every) == 0 or step + 1 == args.updates:
            save_state(checkpoint, identity, step + 1, parameters, optimizer, best_loss=best)
        with (args.out / "steps.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        if args.frozen_prefix_cache_mib:
            row["frozen_prefix_cache"] = backplane.frozen_prefix_cache.stats()
        print(json.dumps(row), flush=True)
    if expression and not args.defer_generation_eval:
        with torch.no_grad():
            best_weights = load_file(str(artifact), device="cuda:0")
            for name, parameter in parameters.items():
                parameter.copy_(best_weights[name])
        candidate = expression_eval(backplane, profile, expression["holdout"], audio, args.out / "expression-candidate.json")
        receipt["expression_holdout"] = {
            "reference_sha256": sha(initial_expression), "candidate_sha256": sha(args.out / "expression-candidate.json"),
            "candidate_strict_passed": candidate["exact_words_and_cues"], "cases": candidate["fixed_word_cases"],
            "conversational_cases": candidate["conversational_cases"],
            "candidate_placement_passed": candidate["exact_words_and_cue_positions"],
        }
        if expression_tools is not None:
            destination = args.out / "expression-candidate-tools-present.json"
            tool_candidate = expression_eval(backplane, profile, tool_holdout, audio, destination, tools=expression_tools)
            receipt["expression_tools_present"] = {
                "reference_sha256": sha(frozen_expression_tools), "candidate_sha256": sha(destination),
                "cases": tool_candidate["cases"], "unrequested_tool_turns": tool_candidate["turns_with_unrequested_tools"],
                "speakable_replies": tool_candidate["speakable_replies"],
            }
        if args.expression_text_replay:
            candidate_text = args.out / "expression-candidate-transcript.json"
            expression_eval(backplane, profile, expression["holdout"], None, candidate_text,
                            transcripts=holdout_transcripts, tools=transcript_tools)
            receipt["exact_transcript_control"] = {"reference_sha256": sha(frozen_text),
                                                   "candidate_sha256": sha(candidate_text)}
            receipt["typed_reference_sha256"] = sha(frozen_tools)
        destination = args.out / "expression-typed-holdout.jsonl"
        with TemporaryDirectory(dir=args.out, prefix="typed-holdout-") as scratch:
            source = Path(scratch) / "holdout.jsonl"
            typed = independent_eval(backplane, cases["holdout"], source, profile["max_new_tokens"])
            source.replace(destination)
        receipt["typed_holdout"] = {**typed, "log": str(destination)}
    write_json(args.out / "summary.json", {**receipt, "completed_updates": args.updates, "recipe_sha256": identity,
                                           "parameters": sum(p.numel() for p in parameters.values()),
                                           "best_validation_loss": best, "adapter_sha256": sha(artifact),
                                           "checkpoints": validation_log, "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "holdout"))
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--updates", type=int, default=72)
    parser.add_argument("--save-every", type=int, default=12)
    parser.add_argument("--state-every", type=int, help="Write resumable optimizer state without repeating validation")
    parser.add_argument("--learning-rate", type=float, default=0.0007)
    parser.add_argument("--seed", type=int, default=4721)
    parser.add_argument("--acoustic-recipe", type=Path)
    parser.add_argument("--read-receipt-data", type=Path)
    parser.add_argument("--read-receipt-renders", type=Path)
    parser.add_argument("--read-receipt-screen", type=Path)
    parser.add_argument("--read-receipt-context", type=Path)
    parser.add_argument("--literal-arguments", type=Path, nargs=3, metavar=("DATA", "CONTEXT", "SERVING_PROFILE"),
                        help="Fit typed native literal arguments with pinned serving schemas and typed rehearsal")
    parser.add_argument("--affect-selection-receipt", type=Path)
    parser.add_argument("--affect-selection-evidence-sha256")
    parser.add_argument("--expression-renders", type=Path)
    parser.add_argument("--expression-screen", type=Path)
    parser.add_argument("--expression-text-replay", action="store_true",
                        help="Mix in exact-transcript versions of the screened acoustic expression prompts")
    parser.add_argument("--expression-text-tool-context", action="store_true",
                        help="Keep the same live tool schemas visible on transcript replay")
    parser.add_argument("--expression-transcript-distill-weight", type=float, default=0.0,
                        help="Distill from the initial adapter on exact transcripts of scheduled training audio")
    parser.add_argument("--expression-tool-context", action="store_true",
                        help="Include the profile's initially visible tool schemas on ordinary replay turns")
    parser.add_argument("--expression-tool-reading", action="store_true",
                        help="Rehearse fixed reading as well as dialogue with tools visible")
    parser.add_argument("--pinned-tool-context", type=Path,
                        help="Reuse the initially visible Phosphor schemas from a pinned fit recipe")
    parser.add_argument("--expression-balance-cues", action="store_true",
                        help="Allocate explicit fear and anger exposure within the three expression replay lanes")
    parser.add_argument("--expression-group-first", action="store_true",
                        help="Visit each recording before revisiting any delivery level in an expression bucket")
    parser.add_argument("--expression-role-pairs-first", action="store_true",
                        help="Order supervised quotation role pairs first in each expression bucket's initial pass")
    parser.add_argument("--expression-replay-schedule", type=Path,
                        help="Pin non-expression replay indices to a previous recording-schedule.json")
    parser.add_argument("--expression-case-schedule", type=Path,
                        help="Pin selected expression training cases by update, lane and recording digest")
    parser.add_argument("--expression-echo-contrast", type=float, default=0.0,
                        help="Weight a paired native preference for a conversational reply over echoing its request")
    parser.add_argument("--expression-role-reply-contrast", action="store_true",
                        help="Use the opposite role's authored reply for the existing preference loss on matched scenes")
    parser.add_argument("--expression-instruction-echo-contrast", type=float, default=0.0,
                        help="Weight a paired native preference for a conversational reply over reciting the active system instructions")
    parser.add_argument("--expression-reading-echo-contrast", action="store_true",
                        help="Also contrast the requested line with echoes of its delivery instruction during fitting")
    parser.add_argument("--expression-review", type=Path,
                        help="Replace echo controls on selected training turns with reviewed native observations")
    parser.add_argument("--expression-review-sha256",
                        help="SHA-256 of the reviewed observation selection")
    parser.add_argument("--defer-generation-eval", action="store_true",
                        help="Keep all validation losses and defer behavior qualification to the deployed voice harness")
    parser.add_argument("--frozen-prefix-cache-mib", type=int, default=0,
                        help="Reuse verified exact frozen decoder-prefix states in bounded host memory for repeated supervised examples")
    parser.add_argument("--checkpoint-adapted-layers", action="store_true",
                        help="Recompute the trainable decoder tail during backward to reduce GPU memory")
    parser.add_argument("--no-tool-loss-weight", type=float, default=0.0,
                        help="Penalize native tool starts on labeled conversational examples with live schemas visible")
    parser.add_argument("--initial-validation", type=Path)
    parser.add_argument("--initial-validation-sha256")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not (args.updates > 0 and args.save_every > 0 and math.isfinite(args.learning_rate) and args.learning_rate > 0):
        raise ValueError("fit schedule requires positive updates, interval and learning rate")
    if args.frozen_prefix_cache_mib < 0 or (args.frozen_prefix_cache_mib and (args.mode != "fit" or not args.defer_generation_eval)):
        parser.error("Frozen-prefix reuse requires positive bounded host memory and deferred native generation evaluation during fitting")
    if args.state_every is not None and args.state_every < 1:
        parser.error("the optimizer state interval must be positive")
    if not math.isfinite(args.expression_echo_contrast) or args.expression_echo_contrast < 0:
        parser.error("expression echo contrast requires a finite nonnegative weight")
    if not math.isfinite(args.expression_instruction_echo_contrast) or args.expression_instruction_echo_contrast < 0:
        parser.error("instruction echo contrast requires a finite nonnegative weight")
    if not 0 <= args.expression_transcript_distill_weight <= 1:
        parser.error("expression transcript distillation weight must be between zero and one")
    if args.expression_transcript_distill_weight and not args.expression_text_replay:
        parser.error("expression transcript distillation requires transcript replay")
    if args.expression_reading_echo_contrast and not args.expression_echo_contrast:
        parser.error("reading echo contrast requires a positive expression echo contrast weight")
    if args.expression_role_reply_contrast and not args.expression_echo_contrast:
        parser.error("role reply contrast uses the expression echo contrast weight")
    if args.expression_text_tool_context and not (args.expression_text_replay and args.expression_tool_context):
        parser.error("text tool context requires transcript replay and the live tool-context rehearsal")
    if bool(args.expression_review) != bool(args.expression_review_sha256):
        parser.error("observed expression preferences require a review and its SHA-256")
    if args.expression_review and not (args.expression_echo_contrast and args.expression_replay_schedule):
        parser.error("reviewed expression preferences require a positive contrast weight and fixed replay schedule")
    if args.defer_generation_eval and not (args.mode == "fit" and (args.expression_renders or args.affect_selection_receipt)):
        parser.error("generation deferral applies only to an expression fit")
    if not math.isfinite(args.no_tool_loss_weight) or args.no_tool_loss_weight < 0:
        parser.error("no-tool loss weight must be finite and nonnegative")
    if args.no_tool_loss_weight and not args.expression_tool_context:
        parser.error("no-tool loss requires the live tool-context rehearsal")
    if bool(args.initial_validation) != bool(args.initial_validation_sha256):
        parser.error("reused initial validation requires its exact digest")
    if args.expression_balance_cues and not (args.expression_tool_context and args.expression_text_replay):
        parser.error("balanced cue sampling requires tool-context and transcript replay")
    if args.expression_group_first and not args.expression_balance_cues:
        parser.error("recording-first selection requires balanced cue sampling")
    if args.expression_role_pairs_first and not args.expression_group_first:
        parser.error("role-pair priority requires recording-first selection")
    if args.pinned_tool_context and not args.expression_tool_context:
        parser.error("pinned tool schemas require expression tool context")
    if args.expression_tool_reading and not args.expression_tool_context:
        parser.error("schema-visible reading rehearsal requires expression tool context")
    if args.expression_replay_schedule and not (args.expression_group_first and args.expression_renders):
        parser.error("fixed expression replay requires a screened recording-first run")
    if args.expression_replay_schedule:
        reference = json.loads(args.expression_replay_schedule.read_text())
        if reference.get("updates") != args.updates:
            parser.error("the pinned replay schedule must cover the requested number of updates")
    if args.expression_case_schedule:
        if not (args.expression_replay_schedule and args.acoustic_recipe):
            parser.error("expression case scheduling requires fixed non-expression replay")
        overrides = json.loads(args.expression_case_schedule.read_text())
        if (overrides.get("updates") != args.updates or not overrides.get("overrides")
                or overrides.get("replay_schedule_sha256") != sha(args.expression_replay_schedule)
                or overrides.get("render_sha256") != sha(args.expression_renders)
                or overrides.get("screen_sha256") != sha(args.expression_screen)):
            parser.error("expression case schedule does not match the pinned replay and screened corpus")
    receipt_inputs = (args.read_receipt_data, args.read_receipt_renders, args.read_receipt_screen,
                      args.read_receipt_context)
    if any(receipt_inputs) and not (all(receipt_inputs) and args.mode == "fit" and args.expression_tool_context
                                    and args.acoustic_recipe and not args.expression_replay_schedule):
        parser.error("read-receipt training requires verified serving context, recordings, and acoustic replay")
    profile = read_profile(args.profile)
    literal_arguments = None
    if args.literal_arguments:
        if (args.mode != "fit" or args.acoustic_recipe or any(receipt_inputs) or args.initial_validation
                or args.expression_renders or args.affect_selection_receipt or args.expression_tool_context or "phosphor_harness" not in profile
                or args.updates < len(LITERAL_ARGUMENT_CYCLE)):
            parser.error("literal-argument training requires a standalone Phosphor profile and a full sampling cycle")
        literal_arguments = admit_literals(*args.literal_arguments, profile)
    if args.expression_transcript_distill_weight and "adapter" not in profile.get("qwen4", {}):
        parser.error("expression transcript distillation requires a pinned initial adapter")
    expression = None
    expression_tools = None
    if bool(args.affect_selection_receipt) != bool(args.affect_selection_evidence_sha256):
        parser.error("Contextual affect selection fitting requires the lexical evidence receipt and its digest")
    if args.affect_selection_receipt and (args.expression_renders or args.expression_screen or args.expression_balance_cues):
        parser.error("Use the contextual affect receipt's own style/grade labels and grouping")
    if (args.expression_renders or args.expression_screen or args.affect_selection_receipt or args.expression_text_replay
            or args.expression_echo_contrast or args.expression_instruction_echo_contrast or args.expression_tool_context):
        if not (args.mode == "fit" and args.acoustic_recipe and (args.affect_selection_receipt or
                                                               (args.expression_renders and args.expression_screen))):
            raise ValueError("expression fitting requires screened receipts and acoustic retention replay")
        from prism_expression_fit_data import load_affect_selection_examples, load_examples

        if args.affect_selection_receipt:
            expression = load_affect_selection_examples(args.affect_selection_receipt, args.affect_selection_evidence_sha256)
        else:
            expression = load_examples(args.expression_renders, args.expression_screen)
        if (args.expression_role_pairs_first or args.expression_role_reply_contrast) and not any(
                sample.role_contrast for sample in expression["train"]):
            parser.error("quotation role training requires screened paired roles in the training split")
        if args.expression_balance_cues:
            for lane, slots in EXPRESSION_CUE_EXPOSURE.items():
                available = {expression_sampling_kind(lane, sample) for sample in expression["train"]
                             if lane != "expression_tools" or sample.task == "conversational_reply"}
                if missing := {f"{lane}/{slot}" for slot in slots} - available:
                    parser.error(f"balanced cue sampling lacks valid training samples for {', '.join(sorted(missing))}")
        if (args.expression_echo_contrast or args.expression_instruction_echo_contrast) and not any(
                sample.task == "conversational_reply" for sample in expression["train"]):
            parser.error("expression echo contrast requires conversational training pairs")
        if args.expression_reading_echo_contrast and not any(sample.task == "fixed_reading" for sample in expression["train"]):
            parser.error("reading echo contrast requires fixed-reading training pairs")
        if args.expression_tool_context:
            conversation_splits = ("train", "holdout") if args.affect_selection_receipt and args.expression_tool_reading else tuple(expression)
            if not all(any(s.task == "conversational_reply" for s in expression[split]) for split in conversation_splits):
                parser.error("expression tool context requires conversational pairs in the relevant splits")
            if "phosphor_harness" in profile:
                from sophon_harness.tools import PortalTools, active_tools
                from training_suite.sophon_harness_session import phosphor_live_prompt

                portal = profile["phosphor_harness"]
                profile["system_prompt"] = phosphor_live_prompt(profile["system_prompt"])
                if args.pinned_tool_context:
                    from training_suite.sophon_runtime import _tool_validators

                    expression_tools = json.loads(args.pinned_tool_context.read_text())["expression_tool_definitions"]
                    _tool_validators(expression_tools)
                else:
                    with PortalTools(portal["url"], portal["token_file"]) as discovery:
                        expression_tools = active_tools(discovery.definitions, [{"role": "user", "content": ""}], 0)
            elif "mcp" in profile:
                if args.pinned_tool_context:
                    parser.error("this pinned tool context requires a Phosphor Harness profile")
                from mcp import StdioServerParameters
                from training_suite.sophon_mcp import open_local_mcp_tools

                mcp = profile["mcp"]
                with open_local_mcp_tools(StdioServerParameters(command=mcp["command"], args=mcp["args"]),
                                          allowlist=mcp["allowlist"]) as discovery:
                    expression_tools = discovery.definitions
            else:
                parser.error("expression tool context requires a Phosphor Harness or MCP profile")
    if "qwen4" not in profile:
        raise ValueError("the receipt experiment needs an explicit native Qwen4 profile")
    if args.acoustic_recipe and (args.mode != "fit" or "donor_safetensors" not in profile
                                 or not (expression or "adapter" in profile["qwen4"])):
        raise ValueError("mixed acoustic fit requires an initialized receipt adapter and the native donor")
    if not (args.acoustic_recipe or literal_arguments) and args.mode == "fit" and "adapter" in profile["qwen4"]:
        raise ValueError("the typed control fit starts from the frozen base model")
    if "prism_video" in profile:
        raise ValueError("this diagnostic isolates typed native tools")
    if not args.resume:
        args.out.mkdir(mode=0o700)
    embed_pcm = None
    if expression:
        backplane, embed_pcm, runtime = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    else:
        configure_scoped_cuda(args.cuda_memory_limit_mib)
        backplane, runtime = _load_backplane(profile, None)
    receipt = {"mode": args.mode, "profile_sha256": sha(args.profile), "runtime": runtime, "gpu": os.environ["CUDA_VISIBLE_DEVICES"]}
    write_json(args.out / "ready.json", receipt)
    if args.mode == "fit":
        fit(args, backplane, profile, receipt, expression, embed_pcm, expression_tools, literal_arguments)
    else:
        cases = list(make_cases("holdout"))
        result = independent_eval(backplane, cases, args.out / "holdout.jsonl", profile["max_new_tokens"])
        write_json(args.out / "summary.json", {**receipt, **result})


if __name__ == "__main__":
    main()
