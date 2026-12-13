"""Compare Qwen4 native attention updates on matched authored intent targets."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median

from fit_ornith_intent_preferences import ARMS, OUTPUTS, count_tokens, preference_backward, read_reference, summarize, write_json
from fit_ornith_speech_acts import assistant_target_loss, read_rows, schedule
from fit_prism_receipt_adapter import checkpoint_adapted_layers
from prism_receipt_tasks import authored_history, make_cases
from tool_horizon_recording import file_sha, recording_directory
from training_suite.models.qwen4_audio_backplane import verified_qwen4_codec
from training_suite.models.qwen4_tool_adapter import SCHEMA, adapter_parameters


def combine_target(prefix, ids, labels, identity):
    """Keep prompt IDs and extract exactly the contiguous public loss region."""
    supervised = [i for i, value in enumerate(labels) if value != -100]
    if (len(ids) != len(labels) or not supervised or not prefix
            or supervised != list(range(supervised[0], supervised[-1] + 1))
            or any(ids[i] != labels[i] for i in supervised)):
        raise ValueError(f"invalid contiguous native supervision: {identity}")
    first, last = supervised[0], supervised[-1]
    return {"id": identity, "input_ids": [*prefix, *ids[:last + 1]], "assistant_target_start": len(prefix) + first}


def expand_preference(pair, side, *, acoustic=False):
    answer = pair[side]
    identity = pair["id"] + ("/rejected" if side == "rejected" else "")
    if not answer["public_labels"] or answer["public_labels"][0] != -100:
        raise ValueError(f"unmasked native thinking boundary: {identity}")
    prefix = pair["acoustic_prefix_ids"] if acoustic else pair["typed_prefix_ids"]
    return {**combine_target(prefix, answer["suffix_ids"], answer["public_labels"], identity),
            "group": pair["group"], "split": pair["split"], "kind": pair["preferred_intent"]}


def rehearsal_rows(profile, options):
    settings = profile["qwen4"]
    tokenizer, codec = verified_qwen4_codec(Path(profile["model"]), tokenizer_sha256=settings["tokenizer_sha256"],
                                           encoder_sha256=settings["encoder_sha256"])
    encoder = codec.Qwen4ChatEncoder(tokenizer)
    close, = tokenizer.tokenize_segment("</think>", allow_special=True)
    rows = []
    for case in make_cases("train"):
        messages = authored_history(case)
        prefix = encoder.render_tokens(messages[:-1], case["tools"], add_generation_prompt=True, **options)
        ids, labels = encoder.render_tokens_and_labels(messages, case["tools"], **options)
        boundary = len(prefix)
        if ids[:boundary] != prefix or ids[boundary] != close:
            raise ValueError(f"rehearsal changed its native prompt: {case['id']}")
        suffix = ids[boundary:]
        rows.append({**combine_target(prefix, suffix, [-100, *labels[boundary + 1:]], "rehearsal/" + case["id"]),
                     "split": "train", "kind": "typed_tool_rehearsal"})
    return rows


def tool_header_width(tokenizer, row, message):
    """Find the end of the authored tool header in the exact native token sequence."""
    call, = message["tool_calls"]
    header = f'<tool_call>\n<function={call["function"]["name"]}>\n'
    labels = row["input_ids"][row["assistant_target_start"]:]
    for stop in range(2, len(labels)):
        if tokenizer.decode(labels[:stop]).startswith(header):
            return stop
    raise ValueError(f"could not verify the original codec's function header for {row['id']}")


def plan(args):
    manifest_path = args.packed / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    profile = json.loads(args.profile.read_text())
    qwen = profile["qwen4"]
    options = {"enable_thinking": True, "reasoning_effort": "low"}
    if (manifest["sources_sha256"].get(str(args.profile.resolve())) != file_sha(args.profile)
            or manifest["codec_sha256"] != {key: qwen[key] for key in ("encoder_sha256", "tokenizer_sha256")}
            or qwen["reasoning_effort"] != "low" or manifest["native_thinking"] != options):
        raise ValueError("the fit profile differs from the frozen native preference context")
    pairs = read_rows(args.packed / "preference-targets.jsonl", manifest["packed_sha256"])
    if Counter(row["split"] for row in pairs) != manifest["pairs_by_split"]:
        raise ValueError("preference targets differ from the registered split")
    acoustic = args.audio is not None
    if acoustic:
        from prism_spoken_intent_fit_data import admit_callers

        pairs, audio_receipt = admit_callers(pairs, manifest, args.audio, args.caller_screen)
    targets = {row["id"]: tuple(expand_preference(row, side, acoustic=acoustic) for side in OUTPUTS) for row in pairs}
    for chosen, rejected in targets.values():
        start = chosen["assistant_target_start"]
        if (start != rejected["assistant_target_start"] or chosen["input_ids"][:start] != rejected["input_ids"][:start]
                or chosen["input_ids"] == rejected["input_ids"]):
            raise ValueError(f"preference targets differ before the public boundary: {chosen['id']}")
    rehearsal = rehearsal_rows(profile, options)
    updates, validation = schedule([pair[0] for pair in targets.values()], rehearsal, args.epochs, args.seed)
    ids = [row["id"] for pair in targets.values() for row in pair] + [row["id"] for row in rehearsal]
    if len(ids) != len(set(ids)):
        raise ValueError("preference and rehearsal targets share an identity")
    train_lengths = [count_tokens(row) for pair in targets.values() for row in pair if row["split"] == "train"]
    root = Path(__file__).resolve().parent
    recipe = {
        "profile_sha256": file_sha(args.profile), "manifest_sha256": file_sha(manifest_path),
        "targets_sha256": manifest["packed_sha256"],
        "rehearsal_sha256": sha256(json.dumps(rehearsal, sort_keys=True).encode()).hexdigest(),
        "source_sha256": {name: file_sha(root / name) for name in
                          (Path(__file__).name, "fit_ornith_intent_preferences.py", "fit_ornith_speech_acts.py",
                           "fit_prism_receipt_adapter.py", "prism_receipt_tasks.py")},
        "typed_rehearsal_items": len(rehearsal), "learning_rate": args.learning_rate, "epochs": args.epochs,
        "seed": args.seed, "allocator_mib": args.allocator_mib, "preference_weight": args.preference_weight,
        "beta": {"dpo": args.beta / median(train_lengths), "dpo-ln": args.beta},
        "completion_tokens_per_arm": sum(count_tokens(row) for batch in updates for row in batch),
        "rejected_tokens_per_preference_arm": sum(count_tokens(targets[row["id"]][1])
                                                  for batch in updates for row in batch if row["id"] in targets),
        "updates": [[row["id"] for row in batch] for batch in updates],
        "validation": [item["id"] for row in validation for item in targets[row["id"]]],
    }
    if acoustic:
        recipe["acoustic_preferences"] = audio_receipt
        recipe["source_sha256"]["prism_spoken_intent_fit_data.py"] = file_sha(root / "prism_spoken_intent_fit_data.py")
    if getattr(args, "branch_weight", None) is not None:
        recipe["branch_weight"] = args.branch_weight
    if getattr(args, "public_sequence_weight", None) is not None:
        tokenizer, _ = verified_qwen4_codec(Path(profile["model"]), tokenizer_sha256=qwen["tokenizer_sha256"],
                                            encoder_sha256=qwen["encoder_sha256"])
        recipe["public_sequence_weight"] = args.public_sequence_weight
        recipe["tool_header_widths"] = {row["id"]: tool_header_width(tokenizer, targets[row["id"]][0], row["chosen"]["message"])
                                        for row in pairs if row["preferred_intent"] == "action"}
    return recipe, targets, updates, pairs


def public_tool_log_odds(logits, tool_token):
    """Compare the tool opener with the other vocabulary tokens."""
    import torch

    other = torch.cat((logits[:tool_token], logits[tool_token + 1:]))
    return logits[tool_token] - other.logsumexp(dim=0)


def score_training(args, recipe, targets, updates, pairs):
    import torch
    from safetensors.torch import save_file
    from torch.nn import functional as F
    from training_suite.sophon_native_server import _load_backplane, configure_scoped_cuda, read_profile

    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if gpu != args.gpu or not gpu.startswith("GPU-"):
        raise ValueError("the trainer must receive exactly its broker GPU UUID")
    configure_scoped_cuda(args.allocator_mib)
    profile = read_profile(args.profile)
    backplane, runtime = _load_backplane(profile, None)
    acoustic = {}
    if args.audio is not None:
        from fit_prism_receipt_adapter import answer_logits, loss as acoustic_loss, no_tool_loss
        from prism_spoken_intent_fit_data import acoustic_targets
        from training_suite.sophon_acoustic_session import INPUT_FRAME_BYTES
        from training_suite.sophon_native_server import _DEFAULT_INPUT_FRAMES, load_native_acoustic_embedder

        embed, donor = load_native_acoustic_embedder(profile, backplane.signature.hidden_width)
        max_samples = profile.get("max_input_frames", _DEFAULT_INPUT_FRAMES) * INPUT_FRAME_BYTES // 2
        acoustic = acoustic_targets(backplane, embed, args.audio, pairs, targets, max_samples)
        runtime.update(donor)
        runtime["acoustic_preference_targets"] = len(acoustic)
        del embed
    names = runtime["native_attention_adapter_targets"]
    adapters = {name: backplane.model.get_submodule(name) for name in names}
    checkpoint_adapted_layers(backplane.model, len(adapters))
    parameters = adapter_parameters(adapters)
    parent = {name: value.detach().cpu().clone() for name, value in parameters.items()}

    def restore(tensors):
        if tensors.keys() != parameters.keys():
            raise ValueError("checkpoint adapter targets differ from Prism")
        with torch.no_grad():
            for name, value in parameters.items():
                value.copy_(tensors[name])

    def loss(row):
        if row["id"] in acoustic:
            return acoustic_loss(backplane, acoustic[row["id"]])
        ids = torch.tensor([row["input_ids"]], dtype=torch.long, device="cuda:0")
        if ids.shape[1] > backplane.signature.context_limit:
            raise ValueError(f"intent target exceeds the native context: {row['id']}")
        return assistant_target_loss(backplane.model, ids, row["assistant_target_start"], target_logits_only=True)

    branch_fit = "branch_weight" in recipe
    if branch_fit:
        tool_token, = backplane.tokenizer.tokenize_segment("<tool_call>", allow_special=True)
        for pair in targets.values():
            chosen, rejected = pair
            opening = tuple(row["input_ids"][row["assistant_target_start"]] == tool_token for row in pair)
            if opening != (chosen["kind"] == "action", rejected["kind"] == "non_action"):
                raise ValueError(f"the public action labels differ from the original tool codec: {chosen['id']}")

    def branch_logits(row):
        logits, labels = answer_logits(backplane, acoustic[row["id"]])
        action = row["kind"] == "action"
        if (labels[0].item() == tool_token) != action:
            raise ValueError(f"acoustic packing changed the public intent label: {row['id']}")
        return logits, labels, action

    def public_sequence_loss(row, logits, labels, action):
        if action:
            stop = recipe["tool_header_widths"][row["id"]]
            return F.cross_entropy(logits[1:stop], labels[1:stop])
        return no_tool_loss(logits[1:], tool_token)

    def branch_loss(row):
        logits, labels, action = branch_logits(row)
        odds = public_tool_log_odds(logits[0], tool_token)
        decision = F.softplus(-odds if action else odds)
        auxiliary = public_sequence_loss(row, logits, labels, action) if "public_sequence_weight" in recipe else None
        return F.cross_entropy(logits, labels), decision, auxiliary

    def readout():
        result = {}
        for name in reference_targets:
            logits, labels, action = branch_logits(row_map[name])
            first = logits[0]
            preferred = labels[0].item()
            alternate = reference_targets[name][1]
            alternate_id = alternate["input_ids"][alternate["assistant_target_start"]]
            result[name] = {"intent": row_map[name]["kind"], "tool_log_odds": public_tool_log_odds(first, tool_token).item(),
                            "tool_rank": 1 + (first > first[tool_token]).sum().item(),
                            "preferred_minus_alternate_logit": (first[preferred] - first[alternate_id]).item()}
            if "public_sequence_weight" in recipe:
                result[name]["public_sequence_loss"] = public_sequence_loss(row_map[name], logits, labels, action).item()
        return result

    recipe_sha = file_sha(args.out / "recipe.json")
    reference_path = args.out / "reference.json"
    row_map = {row["id"]: row for pair in targets.values() for row in pair}
    reference_targets = ({name: pair for name, pair in targets.items() if name in recipe["validation"]}
                         if branch_fit else targets)
    _, candidate = next(iter(reference_targets.values()))
    with torch.inference_mode():
        control = loss(candidate).item()
        if not isfinite(control):
            raise ValueError("initial native reference score is nonfinite")
        write_json(args.ready_file, {"gpu_uuid": gpu, "recipe_sha256": recipe_sha, "runtime": runtime})
        if reference_path.is_file():
            reference = read_reference(reference_path, recipe_sha, reference_targets)
            saved_gpu = json.loads(reference_path.read_text())["gpu_uuid"]
            if saved_gpu != gpu or abs(reference[candidate["id"]] - control) > 1e-5:
                raise ValueError("reference scores changed on the reserved decoder")
        else:
            reference = {}
            reference_rows = {name: row_map[name] for name in recipe["validation"]} if branch_fit else row_map
            for done, (name, row) in enumerate(reference_rows.items(), 1):
                reference[name] = loss(row).item()
                print(json.dumps({"phase": "reference", "done": done, "total": len(reference_rows)}), flush=True)
            if not all(isfinite(value) for value in reference.values()):
                raise ValueError("native reference scores must be finite")
            write_json(reference_path, {"recipe_sha256": recipe_sha, "gpu_uuid": gpu, "nll": reference})

    parent_metadata = {"schema": SCHEMA, "base_index_sha256": file_sha(profile["model"] / "model.safetensors.index.json"),
                       "base_config_sha256": file_sha(profile["model"] / "config.json"), "depth": str(len(adapters)),
                       "rank": str(next(iter(adapters.values())).down.shape[0]), "recipe_sha256": recipe_sha}
    parent_metadata["alpha"] = str(next(iter(adapters.values())).gain * int(parent_metadata["rank"]))
    for value in parameters.values():
        value.requires_grad_(True)
    branch_before = {}
    if branch_fit:
        with torch.inference_mode():
            branch_before = readout()
    for arm in (("public-branch",) if branch_fit else ARMS):
        directory = args.out / arm
        directory.mkdir(mode=0o700, exist_ok=True)
        state_path = directory / "optimizer.pt"
        summary = directory / "summary.json"
        artifact = directory / "attention.safetensors"
        if summary.exists():
            past = json.loads(summary.read_text())
            if past["recipe_sha256"] != recipe_sha or past["adapter_sha256"] != file_sha(artifact):
                raise ValueError(f"completed Prism arm changed: {arm}")
            continue
        restore(parent)
        torch.manual_seed(args.seed)
        optimizer = torch.optim.AdamW(parameters.values(), lr=args.learning_rate)
        records = []
        if state_path.exists():
            saved = torch.load(state_path, map_location="cpu", weights_only=True)
            if (saved["recipe_sha256"], saved["gpu"], saved["arm"]) != (recipe_sha, gpu, arm):
                raise ValueError("cannot resume a different Prism training recipe or device")
            restore(saved["tensors"])
            optimizer.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["rng_cpu"])
            torch.cuda.set_rng_state(saved["rng_cuda"])
            records = saved["records"]
        backward = (None if arm in ("sft", "public-branch") else
                    preference_backward(targets, reference, recipe["beta"][arm], args.preference_weight,
                                        normalize=arm == "dpo-ln"))
        for number, batch in enumerate(updates[len(records):], start=len(records) + 1):
            optimizer.zero_grad(set_to_none=True)
            losses, preferences, public_sequences = {}, {}, {}
            for row in batch:
                if branch_fit and row["id"] in acoustic:
                    value, decision, auxiliary = branch_loss(row)
                    objective = value + args.branch_weight * decision
                    if auxiliary is not None:
                        objective = objective + args.public_sequence_weight * auxiliary
                        public_sequences[row["id"]] = auxiliary.item()
                    (objective / len(batch)).backward()
                    losses[row["id"]] = value.item()
                    preferences[row["id"]] = decision.item()
                elif backward is None:
                    value = loss(row)
                    (value / len(batch)).backward()
                    losses[row["id"]] = value.item()
                else:
                    losses[row["id"]], preferences[row["id"]] = backward(row, loss, 1 / len(batch))
            norm = torch.nn.utils.clip_grad_norm_(list(parameters.values()), 1.0, error_if_nonfinite=True).item()
            optimizer.step()
            record = {"step": number, "nll": losses, "preference_loss": preferences, "gradient_norm": norm}
            if public_sequences:
                record["public_sequence_loss"] = public_sequences
            records.append(record)
            temporary = state_path.with_suffix(".tmp")
            torch.save({"recipe_sha256": recipe_sha, "gpu": gpu, "arm": arm, "records": records,
                        "tensors": {name: value.detach().cpu() for name, value in parameters.items()},
                        "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(),
                        "optimizer": optimizer.state_dict()}, temporary)
            temporary.replace(state_path)
            print(json.dumps({"arm": arm, **record}), flush=True)
        validation_ids = recipe["validation"]
        with torch.inference_mode():
            final = {}
            for done, name in enumerate(validation_ids, 1):
                final[name] = loss(row_map[name]).item()
                print(json.dumps({"phase": "validation", "arm": arm, "done": done,
                                  "total": len(validation_ids)}), flush=True)
            branch_after = readout() if branch_fit else None
        temp_adapter = artifact.with_suffix(".tmp")
        save_file({name: value.detach().cpu() for name, value in parameters.items()}, temp_adapter,
                  metadata={**parent_metadata, "preference_arm": arm})
        temp_adapter.replace(artifact)
        result = {"recipe_sha256": recipe_sha, "arm": arm, "gpu": gpu, "updates": len(records),
                  "adapter_sha256": file_sha(artifact), "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                  "validation_loss_before": {name: reference[name] for name in validation_ids},
                  "validation_loss_after": final}
        if branch_fit:
            result["validation_public_branch_before"] = branch_before
            result["validation_public_branch_after"] = branch_after
        write_json(summary, result)
    if not branch_fit:
        summarize(args, targets, recipe_sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "fit"))
    for name in ("profile", "packed", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu")
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--audio", type=Path, help="Original Talker caller render directory")
    parser.add_argument("--caller-screen", type=Path, help="Sealed lexical caller audio screen directory")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=505)
    parser.add_argument("--learning-rate", type=float, default=0.00012)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--preference-weight", type=float, default=0.5)
    parser.add_argument("--allocator-mib", type=int, default=53250)
    parser.add_argument("--branch-weight", type=float, help="Fit one acoustic public-action branch arm at this weight")
    parser.add_argument("--public-sequence-weight", type=float,
                        help="Also supervise exact tool headers and discourage late calls during spoken replies")
    args = parser.parse_args()
    if args.epochs < 1 or any(not isfinite(value) or value <= 0
                             for value in (args.learning_rate, args.beta, args.preference_weight, args.allocator_mib)):
        parser.error("training hyperparameters must be positive and finite")
    if args.mode == "fit" and (not args.gpu or not args.ready_file):
        parser.error("fit requires a fixed broker GPU and an attempt-specific readiness record")
    if (args.audio is None) != (args.caller_screen is None):
        parser.error("native acoustic training requires both --audio and --caller-screen")
    if args.branch_weight is not None and (args.audio is None or not isfinite(args.branch_weight) or args.branch_weight <= 0):
        parser.error("public branch training requires native acoustic targets and a finite positive weight")
    if args.public_sequence_weight is not None and (args.branch_weight is None or not isfinite(args.public_sequence_weight)
                                                    or args.public_sequence_weight <= 0):
        parser.error("public sequence training requires native branch training and a finite positive weight")
    recipe, targets, updates, pairs = plan(args)
    with recording_directory(args.out, {"recipe_sha256": sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()}, resume=True):
        path = args.out / "recipe.json"
        if path.is_file() and json.loads(path.read_text()) != recipe:
            raise ValueError("existing recipe differs from the planned Prism comparison")
        if not path.is_file():
            write_json(path, recipe)
        if args.mode == "fit":
            score_training(args, recipe, targets, updates, pairs)


if __name__ == "__main__":
    main()
