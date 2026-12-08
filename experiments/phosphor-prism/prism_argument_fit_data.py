"""Admit literal-argument supervision against the verified Prism serving context."""

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

from tool_horizon_recording import file_sha


STAGES = ("first", "action", "close", "conversation")
CYCLE = ("typed", "literal_first", "literal_action", "typed", "literal_close", "literal_conversation")


@dataclass(frozen=True)
class LiteralTarget:
    name: str
    split: str
    stage: str
    history: list[dict]
    prefix_tokens: int
    supervised_tokens: int

    @property
    def kind(self):
        return f"literal_{self.stage}"


def admit_literals(data_path, context_path, serving_path, profile):
    data = json.loads(data_path.read_text())
    context = json.loads(context_path.read_text())
    serving = json.loads(serving_path.read_text())
    settings = profile["qwen4"]
    pins = {key: settings[key] for key in ("tokenizer_sha256", "encoder_sha256")}
    if (data["schema"] != "robit.phosphor-argument-development.v1"
            or context["schema"] != "robit.prism-read-receipt-native-context.v1"
            or context["fixture_sha256"] != file_sha(data_path)
            or context["raw_catalog_sha256"] != data["catalog_sha256"]
            or context["profile_sha256"] != file_sha(serving_path)
            or context["native_codec_pins"] != pins or context["reasoning_effort"] != settings["reasoning_effort"]
            or settings["reasoning_effort"] == "off"):
        raise ValueError("literal-argument sources differ from the verified native context")
    for key in ("model", "system_prompt", "speech_expression"):
        if str(profile.get(key)) != str(serving.get(key)):
            raise ValueError(f"literal-argument training changed the serving {key}")
    if settings.get("adapter", {}).get("sha256") != serving["qwen4"].get("adapter", {}).get("sha256"):
        raise ValueError("literal-argument training requires the exact serving parent adapter")

    seen = {}
    groups = {}
    rows = data["rows"]
    for row in rows:
        name, group, split = (row[field] for field in ("id", "group_id", "split"))
        variant = name.removeprefix(group + "-")
        stages = {stage for stage in STAGES if stage in row}
        group_split, variants = groups.setdefault(group, (split, {}))
        if (split not in {"train", "validation", "development"} or split != group_split
                or variant not in {"direct", "corrected", "quoted"} or variant in variants):
            raise ValueError(f"invalid or overlapping literal-argument group {group}")
        variants[variant] = stages
        for stage in stages:
            seen[(name, stage)] = row
    for group, (_, variants) in groups.items():
        direct = variants.get("direct")
        if (direct not in ({"first", "close"}, {"first", "action", "close"})
                or variants.get("corrected") != direct or variants.get("quoted") != {"conversation"}):
            raise ValueError(f"incomplete literal-argument group {group}")
    verified = {(entry["id"], entry["target"]): entry for entry in context["targets"]}
    if len(verified) != len(context["targets"]) or verified.keys() != seen.keys():
        raise ValueError("literal-argument target inventory differs from the native context")
    admitted = []
    counts = Counter()
    for (name, stage), target in sorted(verified.items()):
        row = seen[(name, stage)]
        split, history = row["split"], row[stage]
        prefix, supervised = target["typed_prefix_tokens"], target["supervised_tokens"]
        if (target["split"] != split or history[0] != {"role": "user", "content": row["request"]}
                or history[-1]["role"] != "assistant" or min(prefix, supervised) <= 0):
            raise ValueError(f"invalid literal-argument target {name}/{stage}")
        counts[f"{split}.{stage}"] += 1
        if split != "development":
            admitted.append(LiteralTarget(name, split, stage, history, prefix, supervised))
    if {target.split for target in admitted} != {"train", "validation"} or not all(
        counts[f"{split}.{stage}"] for split in ("train", "validation", "development") for stage in STAGES
    ):
        raise ValueError("literal-argument stages need completely disjoint training, validation and development cohorts")
    receipt = {"dataset_sha256": file_sha(data_path), "context_sha256": file_sha(context_path),
               "serving_profile_sha256": file_sha(serving_path), "loader_sha256": file_sha(Path(__file__)),
               "target_counts": dict(counts), "scheduled_cycle": CYCLE}
    return admitted, context["serving_catalog"], receipt
