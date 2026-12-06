"""Fit the Qwen4 acoustic projection from auditable cached donor features."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from prepare_qwen4_native_acoustic_probe import AUDIO_PROMPT, sha256
from training_suite.training.acoustic_feature_cache import AcousticFeatureCache
from training_suite.training.acoustic_projection import AcousticEntityFocus, AcousticExample, fit_connector, load_acoustic_connector
from training_suite.training.omni_encoder_bridge import save_bridge_checkpoint
from training_suite.training.qwen4_acoustic_entity_loss import entity_weighted_loss
from training_suite.training.tool_acoustic_supervision import acoustic_tool_examples


def _paired_targets(record, features, *, partition, stratified=False, focus_entity=False):
    source_id = record["id"]
    transcript = record["supervision"]["transcript"]
    native = acoustic_tool_examples(record, features, partition=partition)
    behavior = record["provenance"]["behavior"]
    if not transcript:
        if len(native) != 1 or not isinstance(native[0].response, str):
            raise ValueError("matched no-speech supervision requires one clarification response")
        abstain = replace(native[0], target_kind=behavior if stratified else "abstention", source_id=source_id)
        return [abstain], None
    targets = [replace(item, target_kind="tool_response", source_id=source_id) for item in native]
    lexical_kind = "transcript"
    if stratified:
        topic = {"weather": "weather", "site": "venue", "dependent_tools": "venue",
                 "clarification": "clarification", "no_tool": "conversation"}[behavior]
        lexical_kind = f"{topic}_transcript" if topic in {"weather", "venue"} else "other_transcript"
        targets = [replace(item, target_kind=f"{topic}_first" if i == 0 else "continuation")
                   for i, item in enumerate(targets)]
    lexical = AcousticExample([{"role": "user", "content": AUDIO_PROMPT}], transcript, features,
                              target_kind=lexical_kind, source_id=source_id)
    if focus_entity and behavior in {"weather", "site", "dependent_tools"}:
        first_message = record["supervision"]["assistant_message_indices"][0]
        call, = record["messages"][first_message]["tool_calls"]
        (argument, value), = call["arguments"].items()
        folded = transcript.casefold()
        wanted = value.casefold()
        start = folded.find(wanted)
        if (len(folded) != len(transcript) or len(wanted) != len(value) or start < 0
                or folded.find(wanted, start + 1) >= 0):
            raise ValueError(f"no unique reviewed audible name in the authored request: {source_id}")
        targets[0] = replace(targets[0], entity_focus=AcousticEntityFocus(value, argument))
        lexical = replace(lexical, entity_focus=AcousticEntityFocus(transcript[start:start + len(value)]))
    return targets, lexical


def _balanced_validation(by_behavior, limit):
    selected = []
    groups = list(by_behavior.values())
    for offset in range(max(map(len, groups), default=0)):
        for group in groups:
            if offset < len(group):
                selected.append(group[offset])
                if len(selected) == limit:
                    return selected
    return selected


def load_examples(recipe_path: Path):
    recipe = json.loads(recipe_path.read_text())
    if recipe["schema"] != "robit.qwen4-native-connector-fit.v1":
        raise ValueError("invalid native Qwen4 acoustic training recipe")
    if any(type(recipe[name]) is not int or recipe[name] < 1 for name in (
        "train_clips", "validation_clips", "updates", "save_every", "teacher_repeat", "train_evaluation_examples",
    )) or not math.isfinite(recipe["learning_rate"]) or recipe["learning_rate"] <= 0:
        raise ValueError("invalid positive Qwen4 connector training budget")
    for path, expected in recipe["sha256"].items():
        if sha256(Path(path)) != expected:
            raise ValueError(f"changed Qwen4 fit input {path}")
    cache = AcousticFeatureCache(
        Path(recipe["feature_cache"]), extractor_sha256=recipe["feature_extractor_sha256"], output_width=1_280,
    )

    def no_network_or_regeneration(path):
        raise FileNotFoundError(f"the frozen donor feature for {path.name} must be prepared before training")

    def features(path, digest):
        return cache.get(path, audio_sha256=digest, encode=no_network_or_regeneration)

    records = [json.loads(line) for line in Path(recipe["speech_manifest"]).read_text().splitlines()]
    training, validation = ([row for row in records if row["split"] == split]
                            for split in ("train", "validation"))
    training = training[:recipe["train_clips"]]
    validation = validation[:recipe["validation_clips"]]
    training_groups = {row["group_id"] for row in training}
    validation_groups = {row["group_id"] for row in validation}
    if not training or not validation or training_groups & validation_groups:
        raise ValueError("Qwen4 connector needs disjoint speech training and validation groups")
    training_hashes = {row["sha256"] for row in training}
    validation_hashes = {row["sha256"] for row in validation}
    if training_hashes & validation_hashes:
        raise ValueError("Qwen4 speech training overlaps the validation audio")
    messages = [{"role": "user", "content": AUDIO_PROMPT}]

    def speech_example(row):
        return AcousticExample(messages, row["transcript"], features(Path(row["audio"]), row["sha256"]))

    training_examples = [speech_example(row) for row in training]
    validation_examples = [speech_example(row) for row in validation]
    def trajectories(path, root):
        media_root = Path(root).resolve(strict=True)
        for line in Path(path).read_text().splitlines():
            trajectory = json.loads(line)
            audio = trajectory["media"][0]
            path = (media_root / audio["path"]).resolve(strict=True)
            if not path.is_relative_to(media_root) or audio["sha256"] in training_hashes | validation_hashes:
                raise ValueError("teacher audio escaped its source or overlaps the speech split")
            yield trajectory, features(path, audio["sha256"])

    teacher_examples = []
    objective = recipe.get("teacher_objective", "tools")
    if objective not in {"tools", "joint", "transcript"}:
        raise ValueError("unknown Qwen4 acoustic teacher objective")
    sampling = recipe.get("sample_cycle")
    if sampling is not None and (objective != "joint" or not isinstance(sampling, list) or not sampling
                                 or not all(isinstance(kind, str) and kind for kind in sampling)):
        raise ValueError("entity stratification requires a joint teacher and an explicit target cycle")
    weight = recipe.get("entity_loss_weight", 1.)
    if type(weight) not in {int, float} or not math.isfinite(weight) or weight < 1 or (weight > 1 and sampling is None):
        raise ValueError("a weighted entity fit requires a finite weight and a joint target cycle")
    if recipe.get("teacher_trajectories"):
        for record, feature in trajectories(recipe["teacher_trajectories"], recipe["teacher_media_root"]):
            if objective == "tools":
                teacher_examples.extend(acoustic_tool_examples(record, feature))
                continue
            targets, lexical = _paired_targets(record, feature, partition="train", stratified=sampling is not None,
                                               focus_entity=weight > 1)
            if lexical is None:
                teacher_examples.extend(targets)
            elif objective == "joint":
                teacher_examples.extend([lexical, *targets])
            else:
                teacher_examples.extend([lexical] * (1 + len(targets)))

    evaluation_groups = {}
    if recipe.get("validation_trajectories"):
        limit = recipe["validation_examples_per_group"]
        if type(limit) is not int or limit < 1:
            raise ValueError("validation group size must be positive")
        first_responses, transcripts, continuations, abstentions = (defaultdict(list) for _ in range(4))
        for record, feature in trajectories(recipe["validation_trajectories"], recipe["validation_media_root"]):
            targets, lexical = _paired_targets(record, feature, partition="validation")
            behavior = record["provenance"]["behavior"]
            if lexical is None:
                abstentions[behavior].extend(targets)
            else:
                first_responses[behavior].append(targets[0])
                transcripts[behavior].append(lexical)
                continuations[behavior].extend(targets[1:])
        for name, group in (("entity_first_response", first_responses), ("entity_transcript", transcripts),
                            ("entity_tool_continuation", continuations), ("acoustic_abstention", abstentions)):
            selected = _balanced_validation(group, limit)
            if selected:
                evaluation_groups[name] = selected
    return recipe, training_examples, validation_examples, teacher_examples, evaluation_groups


def fit_cached_examples(backplane, recipe_path: Path, *, state: Path, checkpoint: Path, resume: bool, examples):
    import torch

    recipe, train, validation, teacher, evaluation_groups = examples
    connector = load_acoustic_connector(Path(recipe["initial_connector"]), device="cuda:0", dtype=torch.float32)
    if connector.config.target_width != backplane.signature.hidden_width or checkpoint.exists():
        raise ValueError("need a compatible frozen initializer and a fresh connector output")
    checkpoint_activations = recipe.get("activation_checkpointing") == "non_reentrant"
    if checkpoint_activations:
        backplane.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def supervised_loss(packed):
        if checkpoint_activations:
            backplane.model.train(torch.is_grad_enabled())
        return backplane.supervised_loss(packed)

    def supervised_example_loss(packed, example):
        if example.entity_focus is None or not torch.is_grad_enabled():
            return supervised_loss(packed)
        if checkpoint_activations:
            backplane.model.train()
        return entity_weighted_loss(backplane, packed, example.entity_focus, recipe["entity_loss_weight"])

    try:
        report = fit_connector(
            backplane, connector, train + teacher * recipe["teacher_repeat"], validation,
            steps=recipe["updates"], seed=recipe["seed"], rate=recipe["learning_rate"],
            state_path=state, resume=resume, input_sha256=sha256(recipe_path), save_every=recipe["save_every"],
            train_evaluation_examples=recipe["train_evaluation_examples"], loss_for_packed=supervised_loss,
            evaluation_groups=evaluation_groups, sample_cycle=recipe.get("sample_cycle"),
            loss_for_example=supervised_example_loss if recipe.get("entity_loss_weight", 1.) > 1 else None,
        )
    finally:
        if checkpoint_activations:
            backplane.model.gradient_checkpointing_disable()
            backplane.model.eval()
    report["speech_clips"] = len(train)
    report["unique_teacher_targets"] = len(teacher)
    report["scheduled_teacher_targets"] = len(teacher) * recipe["teacher_repeat"]
    if evaluation_groups:
        report["evaluation_sources"] = {name: [example.source_id for example in items]
                                        for name, items in evaluation_groups.items()}
        report["observed_target_kinds"] = dict(Counter(step.get("target_kind", "clean_speech") for step in report["steps"]))
    if recipe.get("entity_loss_weight", 1.) > 1:
        report["entity_loss_weight"] = recipe["entity_loss_weight"]
        report["focused_updates"] = dict(Counter(step["entity_focus"] for step in report["steps"] if "entity_focus" in step))
    save_bridge_checkpoint(checkpoint, connector, manifest={
        "schema": "robit.qwen4-native-acoustic-connector-checkpoint.v1",
        "recipe_sha256": sha256(recipe_path), "training": report,
    })
    return connector.eval(), report
