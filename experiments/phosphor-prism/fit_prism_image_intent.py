"""Fit an audio connector with paired native Qwen4 image and tool supervision."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from fit_qwen4_acoustic_connector import load_examples
from probe_native_acoustic_websocket import read_pcm_fixture
from probe_prism_original_image import cases, pinned_file, sha, write_json
from training_suite.models.acoustic_input import encode_qwen_waveform
from training_suite.models.native_omni_towers import load_pinned_omni_audio_tower
from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
from training_suite.sophon_mcp import open_local_mcp_tools
from training_suite.sophon_native_server import _load_backplane, configure_scoped_cuda, read_profile
from training_suite.sophon_runtime import NativeToolResult
from training_suite.training.acoustic_projection import AcousticExample, fit_connector, load_acoustic_connector
from training_suite.training.omni_encoder_bridge import save_bridge_checkpoint


class LowRankUpdate(nn.Module):
    def __init__(self, weight, rank):
        super().__init__()
        outputs, inputs = weight.shape
        self.down = nn.Parameter(weight.new_empty((rank, inputs)))
        self.up = nn.Parameter(weight.new_zeros((outputs, rank)))
        nn.init.kaiming_uniform_(self.down, a=5**0.5)

    def forward(self, weight):
        return weight + self.up @ self.down


def history_steps(row, prompt, content):
    history = [{"role": "system", "content": prompt}, {"role": "user", "content": content}]
    for i, tool in enumerate(row["calls"]):
        call = NativeToolCall(f"call_fixture_{i}", tool["name"], tool["arguments"])
        target = NativeAssistantTurn("", (call,)).as_message()
        yield list(history), target
        history.append(target)
        history.append(NativeToolResult(call, "ok", {"structuredContent": tool["structured"]}).as_message())
    yield history, row["response"]


def answer_logits(backplane, packed):
    labels = packed.labels[0, 1:]
    positions = labels.ne(-100).nonzero(as_tuple=True)[0]
    options = {"position_ids": packed.position_ids} if packed.position_ids is not None else {}
    result = backplane.model(inputs_embeds=packed.inputs_embeds, ple_input_ids=packed.input_ids,
                             logits_to_keep=positions, use_cache=False, **options)
    return result.logits[0].float(), labels[positions]


def compact_teacher(logits, labels):
    # Distill the first decision tokens when the frozen typed lane supports the authored label.
    useful = (logits.argmax(-1) == labels).nonzero(as_tuple=True)[0]
    useful = useful[useful < 4]
    if not useful.numel():
        return None
    values, ids = logits[useful].log_softmax(-1).topk(32, dim=-1)
    return useful.detach().cpu(), ids.detach().cpu(), values.exp().detach().cpu(), labels.detach().cpu()


def decision_loss(logits, labels, teacher):
    selected, ids, probabilities, teacher_labels = (tensor.to(logits.device) for tensor in teacher)
    if not torch.equal(labels, teacher_labels):
        raise ValueError("typed and acoustic targets disagree at native decision positions")
    log_probabilities = logits[selected].log_softmax(-1).gather(1, ids)
    typed_tail = (1 - probabilities.sum(-1)).clamp_min(1e-7)
    audio_tail = (1 - log_probabilities.exp().sum(-1)).clamp_min(1e-7)
    top = (probabilities * (probabilities.clamp_min(1e-38).log() - log_probabilities)).sum(-1)
    return (top + typed_tail * (typed_tail.log() - audio_tail.log())).mean()


def check_splits(rows):
    owners, groups = {}, {}
    for row in rows:
        for key in ("audio_sha256", "image_sha256"):
            asset = row[key]
            if owners.setdefault(asset, row["split"]) != row["split"]:
                raise ValueError(f"fixture crosses training partitions: {row['id']}")
        identity = row["split"], row["image_sha256"]
        if groups.setdefault(row["pair"], identity) != identity:
            raise ValueError("an intent pair needs one image and one partition")


def build_cohort(args, backplane, profile, definitions, rows):
    from transformers import AutoFeatureExtractor

    folder = args.manifest.parent
    screen = json.loads(args.screen.read_text())["queries"]
    tower, _ = load_pinned_omni_audio_tower(profile["donor_config"], profile["donor_safetensors"], device="cuda:0")
    extractor = AutoFeatureExtractor.from_pretrained(profile["donor_config"], local_files_only=True)
    features = {}
    train, validation, teacher = [], [], {}
    dropped = []
    with torch.no_grad():
        for row in rows:
            if row["split"] == "holdout":
                continue
            record = screen[row["audio"]]
            if record["waveform_sha256"] != row["audio_sha256"] or record["expected"] != row["question"]:
                raise ValueError("word fidelity receipt does not cover the exact source utterance")
            if row["question"] and record["word_error_rate"] != 0:
                dropped.append(row["id"])
                continue
            audio = row["audio_sha256"]
            if audio not in features:
                pcm = read_pcm_fixture(pinned_file(folder, row, "audio")).pcm
                waveform = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32_768
                features[audio] = encode_qwen_waveform(waveform, extractor, tower).cpu().float().clone()
            with Image.open(pinned_file(folder, row, "image")) as still:
                image = {"type": "image", "image": still.convert("RGB")}
            steps = history_steps(row, profile["system_prompt"], [image])
            for index, (messages, response) in enumerate(steps):
                kind = f"image_{row['kind']}" if index == 0 else "image_receipt"
                key = f"{row['id']}-{index}"
                item = AcousticExample(messages, response, features[audio], tools=definitions, audio_index=1,
                                       target_kind=kind, source_id=key)
                (train if row["split"] == "train" else validation).append(item)
                if index == 0 and row["question"]:
                    typed = [{"type": "text", "text": row["question"]}, image]
                    exact, answer = next(history_steps(row, profile["system_prompt"], typed))
                    packed = backplane.pack(exact, tools=definitions, response=answer)
                    values = compact_teacher(*answer_logits(backplane, packed))
                    if values is not None:
                        teacher[key] = values
    return train, validation, teacher, dropped


def main():
    from mcp import StdioServerParameters

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "manifest", "screen", "retention-recipe", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    parser.add_argument("--updates", type=int, default=64)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 0 < args.rank <= 256:
        parser.error("choose a positive residual rank no greater than 256")
    profile = read_profile(args.profile)
    rows = cases(args)
    check_splits(rows)
    profile_json = json.loads(args.profile.read_text())
    mcp = profile["mcp"]
    catalog = args.manifest.parent / "catalog.json"
    if (str(catalog.resolve()) not in mcp["args"] or sha(catalog) != json.loads(args.manifest.read_text())["catalog_sha256"]
            or "image_preprocessor_sha256" not in profile["prism_video"] or "adapter" in profile["qwen4"]):
        raise ValueError("fit needs the pinned image path, frozen backplane and matching local venue fixtures")
    if not args.resume:
        args.out.mkdir(mode=0o700)
    configure_scoped_cuda(args.cuda_memory_limit_mib)
    backplane, runtime = _load_backplane(profile, None)
    connector = load_acoustic_connector(profile["connector"], device="cuda:0", dtype=torch.float32).requires_grad_(False)
    if connector.config.to_dict()["architecture"] != "qwen3a-final-projector":
        raise ValueError("the image-intent residual expects the serving affine connector")
    seed = 5731
    torch.manual_seed(seed)
    update = LowRankUpdate(connector.projection.weight, args.rank)
    parametrize.register_parametrization(connector.projection, "weight", update)
    server = StdioServerParameters(command=mcp["command"], args=mcp["args"])
    with open_local_mcp_tools(server, allowlist=mcp["allowlist"]) as tools:
        definitions = tools.definitions
    write_json(args.out / "ready.json", {"gpu": os.environ["CUDA_VISIBLE_DEVICES"], "runtime": runtime})
    train, validation, teachers, dropped = build_cohort(args, backplane, profile, definitions, rows)
    acoustic_recipe, speech, speech_val, retention, retention_val = load_examples(args.retention_recipe)
    if Path(acoustic_recipe["initial_connector"]).resolve() != profile["connector"]:
        raise ValueError("retention features must use the serving audio connector")
    keep = [replace(item, target_kind="retain") for item in speech[:8]]
    keep.extend(replace(item, target_kind="retain") for kind in sorted({item.target_kind for item in retention})
                for item in [row for row in retention if row.target_kind == kind][:3])
    retain_val = speech_val[:3] + [items[0] for items in retention_val.values()]
    by_kind = {kind: [item for item in validation if item.target_kind == kind] for kind in sorted({x.target_kind for x in validation})}
    by_kind["retain"] = retain_val
    cycle = ["image_read", "retain", "image_hours", "image_receipt", "image_color", "retain", "image_silence", "image_read",
             "image_receipt", "retain", "image_color", "image_hours"]
    mcp_source = Path(__file__).resolve().parents[1] / "sophon-omni-native/native_tool_holdout_mcp.py"
    cache = Path(acoustic_recipe["feature_cache"]) / acoustic_recipe["feature_extractor_sha256"]
    recipe = {"profile_sha256": sha(args.profile), "manifest_sha256": args.manifest_sha256, "screen_sha256": sha(args.screen),
              "catalog_sha256": sha(catalog), "mcp_source_sha256": sha(mcp_source), "tool_definitions": definitions,
              "retention_sha256": sha(args.retention_recipe), "training_code_sha256": sha(Path(__file__)),
              "retention_features": {path.name: sha(path) for path in sorted(cache.glob("*.safetensors"))},
              "initial_connector_sha256": sha(profile["connector"] / "bridge.safetensors"),
              "rank": args.rank, "teacher_weight": 0.4, "seed": seed, "lr": 2e-4, "updates": args.updates,
              "typed_teacher_decisions": len(teachers), "dropped_unverified_words": dropped, "cycle": cycle,
              "training_items": dict(Counter(item.target_kind for item in [*train, *keep])),
              "validation_items": {name: len(items) for name, items in by_kind.items()}}
    identity = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    write_json(args.out / "recipe.json", recipe)
    print(json.dumps({k: v for k, v in recipe.items() if k != "retention_features"}), flush=True)
    backplane.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def objective(packed, item):
        backplane.model.train(torch.is_grad_enabled())
        logits, labels = answer_logits(backplane, packed)
        loss = F.cross_entropy(logits, labels)
        if (teacher := teachers.get(item.source_id)) is not None:
            loss = loss + recipe["teacher_weight"] * decision_loss(logits, labels, teacher)
        return loss

    report = fit_connector(backplane, connector, [*train, *keep], [*validation, *retain_val], steps=args.updates, seed=seed,
                           rate=recipe["lr"], state_path=args.out / "state.pt", input_sha256=identity, save_every=8,
                           resume=args.resume, train_evaluation_examples=6, evaluation_groups=by_kind,
                           sample_cycle=cycle, loss_for_example=objective)
    parametrize.remove_parametrizations(connector.projection, "weight", leave_parametrized=True)
    output = args.out / "connector"
    save_bridge_checkpoint(output, connector, manifest={"recipe_sha256": identity, "recipe": recipe})
    profile_json["connector"] = str(output.resolve())
    write_json(args.out / "candidate-profile.json", profile_json)
    write_json(args.out / "summary.json", {"recipe_sha256": identity, "connector_sha256": sha(output / "bridge.safetensors"),
                                           "runtime": runtime, "report": report,
                                           "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()})


if __name__ == "__main__":
    main()
