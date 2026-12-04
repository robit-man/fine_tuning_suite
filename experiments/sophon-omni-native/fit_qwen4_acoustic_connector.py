"""Fit the Qwen4 acoustic projection from auditable cached donor features."""

from __future__ import annotations

import json
import math
from pathlib import Path

from prepare_qwen4_native_acoustic_probe import AUDIO_PROMPT, sha256
from training_suite.training.acoustic_feature_cache import AcousticFeatureCache
from training_suite.training.acoustic_projection import AcousticExample, fit_connector, load_acoustic_connector
from training_suite.training.omni_encoder_bridge import save_bridge_checkpoint
from training_suite.training.tool_acoustic_supervision import acoustic_tool_examples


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
    teacher_examples = []
    if recipe.get("teacher_trajectories"):
        media_root = Path(recipe["teacher_media_root"]).resolve(strict=True)
        for line in Path(recipe["teacher_trajectories"]).read_text().splitlines():
            trajectory = json.loads(line)
            audio = trajectory["media"][0]
            path = (media_root / audio["path"]).resolve(strict=True)
            if not path.is_relative_to(media_root) or audio["sha256"] in training_hashes | validation_hashes:
                raise ValueError("teacher audio escaped its source or overlaps the speech split")
            teacher_examples.extend(acoustic_tool_examples(trajectory, features(path, audio["sha256"])))
    return recipe, training_examples, validation_examples, teacher_examples


def fit_cached_examples(backplane, recipe_path: Path, *, state: Path, checkpoint: Path, resume: bool, examples):
    import torch

    recipe, train, validation, teacher = examples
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

    try:
        report = fit_connector(
            backplane, connector, train + teacher * recipe["teacher_repeat"], validation,
            steps=recipe["updates"], seed=recipe["seed"], rate=recipe["learning_rate"],
            state_path=state, resume=resume, input_sha256=sha256(recipe_path), save_every=recipe["save_every"],
            train_evaluation_examples=recipe["train_evaluation_examples"], loss_for_packed=supervised_loss,
        )
    finally:
        if checkpoint_activations:
            backplane.model.gradient_checkpointing_disable()
            backplane.model.eval()
    report["speech_clips"] = len(train)
    report["unique_teacher_targets"] = len(teacher)
    report["scheduled_teacher_targets"] = len(teacher) * recipe["teacher_repeat"]
    save_bridge_checkpoint(checkpoint, connector, manifest={
        "schema": "robit.qwen4-native-acoustic-connector-checkpoint.v1",
        "recipe_sha256": sha256(recipe_path), "training": report,
    })
    return connector.eval(), report
