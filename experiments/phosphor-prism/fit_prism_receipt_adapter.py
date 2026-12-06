"""Fit and mechanically evaluate a typed Qwen4 attention adapter for tool receipts."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
from threading import Event

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from prism_receipt_tasks import authored_history, make_cases, normalize, same_arguments, tool_receipt
from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.models.qwen4_tool_adapter import SCHEMA, adapter_parameters, install_adapter
from training_suite.sophon_native_server import _load_backplane, configure_scoped_cuda, read_profile
from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def pack(backplane, case):
    history = authored_history(case)
    options = {"enable_thinking": backplane.think}
    ids, labels = backplane.encoder.render_tokens_and_labels(history, case["tools"], **options)
    for i in range(2, len(history)):
        if history[i]["role"] != "assistant":
            continue
        prefix = backplane.encoder.render_tokens(history[:i], case["tools"], add_generation_prompt=True, **options)
        if prefix != ids[:len(prefix)] or labels[len(prefix)] == -100:
            raise ValueError(f"native training and decoding prefixes differ in {case['id']} at assistant turn {i}")
    if len(ids) != len(labels) or labels[0] != -100 or len(ids) > 700:
        raise ValueError(f"invalid native supervised sequence in {case['id']}")
    positions, target = zip(*[(i, label) for i, label in enumerate(labels[1:]) if label != -100], strict=True)
    return torch.tensor([ids], device="cuda"), torch.tensor(positions, device="cuda"), torch.tensor(target, device="cuda")


def loss(backplane, sample):
    ids, positions, labels = sample
    logits = backplane.model(input_ids=ids, use_cache=False, logits_to_keep=positions).logits
    return F.cross_entropy(logits[0].float(), labels)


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
def validation_loss(backplane, cohort):
    return sum(float(loss(backplane, sample)) for sample in cohort) / len(cohort)


def save_state(path, identity, step, parameters, optimizer, *, best_loss):
    temp = path.with_suffix(".tmp")
    torch.save({"identity": identity, "step": step, "best_loss": best_loss, "optimizer": optimizer.state_dict(),
                "tensors": {name: param.detach().cpu() for name, param in parameters.items()}}, temp)
    temp.replace(path)


def fit(args, backplane, profile, receipt):
    cases = {split: list(make_cases(split)) for split in ("train", "validation", "holdout")}
    recipe = {"schema": SCHEMA, "cases": cases, "seed": args.seed, "depth": args.depth, "rank": args.rank,
              "alpha": args.rank, "profile_sha256": sha(args.profile), "updates": args.updates, "lr": args.learning_rate,
              "routine_sha256": sha(Path(__file__)), "torch": str(torch.__version__)}
    recipe_bytes = json.dumps(recipe, sort_keys=True).encode()
    identity = hashlib.sha256(recipe_bytes).hexdigest()
    if args.resume and sha(args.out / "recipe.json") != identity:
        raise ValueError("resume recipe differs from the pinned input and hyperparameters")
    if not args.resume:
        (args.out / "recipe.json").write_bytes(recipe_bytes)
    train = [pack(backplane, case) for case in cases["train"]]
    validation = [pack(backplane, case) for case in cases["validation"]]
    torch.manual_seed(args.seed)
    adapters = install_adapter(backplane.model, args.depth, args.rank, args.rank)
    parameters = adapter_parameters(adapters)
    optimizer = torch.optim.AdamW(parameters.values(), lr=args.learning_rate)
    checkpoint = args.out / "state.pt"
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
        best = initial = validation_loss(backplane, validation)
        write_json(args.out / "initial.json", {"validation_loss": initial})
    rng = random.Random(args.seed)
    indices = []
    while len(indices) < args.updates:
        indices.extend(rng.sample(range(len(train)), len(train)))
    metadata = {"schema": SCHEMA, "base_index_sha256": sha(profile["model"] / "model.safetensors.index.json"),
                "base_config_sha256": sha(profile["model"] / "config.json"), "depth": str(args.depth),
                "rank": str(args.rank), "alpha": str(args.rank), "recipe_sha256": identity}
    artifact = args.out / "attention.safetensors"
    validation_log = []
    for step in range(start, args.updates):
        optimizer.zero_grad(set_to_none=True)
        value = loss(backplane, train[indices[step]])
        value.backward()
        gradient = float(torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0, error_if_nonfinite=True))
        optimizer.step()
        row = {"step": step + 1, "training_loss": float(value.detach()), "grad_norm": gradient}
        if (step + 1) % args.save_every == 0 or step + 1 == args.updates:
            heldout_loss = validation_loss(backplane, validation)
            row["validation_loss"] = heldout_loss
            if math.isfinite(heldout_loss) and (heldout_loss < best or not artifact.exists()):
                best = heldout_loss
                temporary = artifact.with_suffix(".tmp")
                save_file({name: p.detach().cpu() for name, p in parameters.items()}, temporary, metadata)
                temporary.replace(artifact)
            save_state(checkpoint, identity, step + 1, parameters, optimizer, best_loss=best)
            validation_log.append(row)
        with (args.out / "steps.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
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
    parser.add_argument("--learning-rate", type=float, default=0.0007)
    parser.add_argument("--seed", type=int, default=4721)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not (args.updates > 0 and args.save_every > 0 and math.isfinite(args.learning_rate) and args.learning_rate > 0):
        raise ValueError("fit schedule requires positive updates, interval and learning rate")
    profile = read_profile(args.profile)
    if "qwen4" not in profile or (args.mode == "fit" and "adapter" in profile["qwen4"]):
        raise ValueError("this procedure requires an explicit native Qwen4 profile; fit starts from the frozen base")
    if "prism_video" in profile:
        raise ValueError("this diagnostic isolates typed native tools")
    if not args.resume:
        args.out.mkdir(mode=0o700)
    configure_scoped_cuda(args.cuda_memory_limit_mib)
    backplane, runtime = _load_backplane(profile, None)
    receipt = {"mode": args.mode, "profile_sha256": sha(args.profile), "runtime": runtime, "gpu": os.environ["CUDA_VISIBLE_DEVICES"]}
    write_json(args.out / "ready.json", receipt)
    if args.mode == "fit":
        fit(args, backplane, profile, receipt)
    else:
        cases = list(make_cases("holdout"))
        result = independent_eval(backplane, cases, args.out / "holdout.jsonl", profile["max_new_tokens"])
        write_json(args.out / "summary.json", {**receipt, **result})


if __name__ == "__main__":
    main()
