"""Train native-exportable Inkling coda LoRA on verified completions and actions."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import time

from safetensors.torch import save_file
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

BENCH = Path(__file__).resolve().parents[1] / "inkling-relation-memory" / "benchmarks"
sys.path[:0] = [str(BENCH / "relations"), str(BENCH)]
from backbone import Inkling, coda_lora  # noqa: E402


def verified_trajectories(path):
    import pyarrow.parquet as pq

    records = pq.read_table(path, columns=["traj_id", "resolved", "patch"]).to_pylist()
    forbidden = re.compile(r"^\+(?!\+\+).*?(?:reward\.json|/logs/verifier|pytest\.skip|"
                           r"unittest\.skip|assert\s+True\b|skipif\()",
                           re.MULTILINE | re.IGNORECASE)
    return {row["traj_id"] for row in records
            if row["resolved"] and row["patch"] and not forbidden.search(row["patch"])}


def shell_projection(row):
    """Render recorded bash steps in the terminal harness's public protocol."""
    history = []
    for message in row["messages"]:
        role = message["role"]
        if role == "system":
            history.append({"role": "system", "content": "Solve the local work request using the terminal. "
                            "Return one JSON object with analysis, plan, commands, and task_complete. "
                            "Each command has keystrokes ending in a newline and a duration in seconds. "
                            "Inspect the latest output and confirm the requested behavior before finishing."})
        elif role == "tool":
            history.append({"role": "user", "content": "Terminal output:\n" + message["content"]})
        elif role == "assistant":
            function = message["tool_calls"][0]["function"]
            name = function["name"]
            command = function["arguments"].get("command")
            if name not in {"bash", "submit"} or (name == "bash" and not isinstance(command, str)):
                return row
            commands = [] if name == "submit" else [{"keystrokes": command.rstrip() + "\n", "duration": 1.0}]
            answer = {"analysis": message.get("content", ""), "plan": "Work from the current evidence.",
                      "commands": commands, "task_complete": name == "submit"}
            history.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)})
        else:
            history.append(message)
    base = {key: value for key, value in row.items() if key != "tools"}
    return {**base, "messages": history, "terminal_protocol": True}


def read_rows(source, verified):
    rows = list(map(json.loads, source.read_text().splitlines()))
    accepted = []
    for row in rows:
        if row["kind"] == "agent":
            lineage = row["id"].removeprefix("smith-").rsplit("-", 1)[0]
            if verified is not None and lineage not in verified:
                continue
            selection = int(hashlib.sha256(row["id"].encode()).hexdigest()[:8], 16)
            if selection % 2 == 0:
                row = shell_projection(row)
        accepted.append(row)
    return accepted


def load_replay(path, training_source):
    if path is None:
        return {}
    with path.open() as stream:
        manifest = json.loads(stream.readline())["manifest"]
        if manifest["train_sha256"] != hashlib.sha256(training_source.read_bytes()).hexdigest():
            raise ValueError("reasoning replay belongs to a different training split")
        requested = set(manifest["sample"])
        replay = {}
        for raw in map(json.loads, stream):
            if raw["id"] not in requested:
                raise ValueError("replay outside the predeclared training sample")
            completion = raw.get("completion") or {}
            safe_text = all("<|" not in completion.get(key, "")
                            for key in ("content", "reasoning_content"))
            if raw["verified"] and raw["accepted"] and completion.get("role") == "assistant" and safe_text:
                replay[raw["id"]] = completion
    return replay


def load_repairs(path, receipt, corpus):
    data = path.read_bytes()
    manifest = json.loads(receipt.read_text())
    expected = {"output_sha256": hashlib.sha256(data).hexdigest(),
                "training_sha256": hashlib.sha256((corpus / "train.jsonl").read_bytes()).hexdigest(),
                "development_sha256": hashlib.sha256((corpus / "development.jsonl").read_bytes()).hexdigest()}
    if any(manifest[key] != value for key, value in expected.items()):
        raise ValueError("repair dataset or corpus does not match the execution receipt")
    rows = list(map(json.loads, data.splitlines()))
    if len(rows) != manifest["examples"] or len(rows) < 80 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("repair dataset is incomplete or contains duplicate examples")
    development_families = {row["family"] for row in map(json.loads, (corpus / "development.jsonl").read_bytes().splitlines())
                            if row["kind"] == "code"}
    for row in rows:
        if (row["kind"] != "code" or row["family"] in development_families
                or row["verified_cases"] < 3 or row["independent_failing_inputs"] < 1
                or not row["messages"][-1].get("reasoning_content")):
            raise ValueError(f"invalid or overlapping repair example: {row['id']}")
    return rows


def token_positions(total, prefix, tokenizer, preserve_reasoning):
    positions = list(range(prefix, len(total)))
    if not preserve_reasoning:
        return positions, []
    role = tokenizer.convert_tokens_to_ids("<|message_model|>")
    thoughts = tokenizer.convert_tokens_to_ids("<|content_thinking|>")
    output = tokenizer.convert_tokens_to_ids("<|content_text|>")
    end = tokenizer.convert_tokens_to_ids("<|end_message|>")
    filtered = [pos for pos in positions if total[pos] not in {role, thoughts, output}]
    # Keep the base distribution at the entry and routing decisions. For
    # verified replay also retain the policy inside the actual thought.
    anchor = set(positions[:3])
    if thoughts in total[prefix:]:
        start = total.index(thoughts, prefix)
        stop = next((i for i in positions if i > start and total[i] == end), len(total))
        step = max(1, (stop - start) // 8)
        anchor.update(range(start + 1, stop, step))
    return filtered, sorted(anchor)


def tokenize(rows, tokenizer, context, device, preserve_reasoning=False):
    encoded = []
    rejected = Counter()
    for row in rows:
        history, end = row["messages"][:-1], row["messages"][-1]
        kwargs = {"tools": row.get("tools"), "reasoning_effort": "low", "tokenize": False}
        prefix = tokenizer.apply_chat_template(history, add_generation_prompt=True, **kwargs)
        full = tokenizer.apply_chat_template([*history, end], add_generation_prompt=False, **kwargs)
        left = tokenizer(prefix, add_special_tokens=False)["input_ids"]
        total = tokenizer(full, add_special_tokens=False)["input_ids"]
        if len(total) > context and end.get("reasoning_content"):
            answer = {key: value for key, value in end.items() if key != "reasoning_content"}
            plain = tokenizer.apply_chat_template([*history, answer], add_generation_prompt=False, **kwargs)
            budget = context - len(tokenizer(plain, add_special_tokens=False)["input_ids"]) - 16
            if budget >= 32:
                original = tokenizer(end["reasoning_content"], add_special_tokens=False)["input_ids"]
                short = tokenizer.decode(original[-min(budget, 448):], skip_special_tokens=True)
                revised = {**end, "reasoning_content": short}
                compact = tokenizer.apply_chat_template([*history, revised], add_generation_prompt=False, **kwargs)
                total = tokenizer(compact, add_special_tokens=False)["input_ids"]
        if len(total) > context or len(total) - len(left) < 3:
            rejected[row["kind"]] += 1
            continue
        if total[:len(left)] != left:
            raise ValueError(f"native assistant prefix is not a token prefix on {row['id']}")
        positions, reference = token_positions(total, len(left), tokenizer, preserve_reasoning)
        if not positions:
            continue
        tokens = torch.tensor([total], dtype=torch.long, device=device)
        encoded.append({"id": row["id"], "kind": row["kind"], "ids": tokens,
                        "mask": torch.ones_like(tokens),
                        "target_positions": torch.tensor(positions, dtype=torch.long, device=device),
                        "reference_positions": torch.tensor(reference, dtype=torch.long, device=device)})
    return encoded, dict(rejected)


def coda_hidden(model, boundary, recompute):
    hidden, blocks = boundary.hidden, boundary.blocks
    for layer in model.text.layers[model.core_end:]:
        def forward(x, bank, active=layer):
            return active(x, bank,
                          attention_mask=boundary.masks[active.attention_type],
                          relative_distance=boundary.distances[active.attention_type],
                          conv_mask=boundary.masks["linear_attention"], position_ids=boundary.positions)

        out = checkpoint(forward, hidden, blocks, use_reentrant=False) if recompute else forward(hidden, blocks)
        if layer.is_block_boundary:
            blocks = torch.cat((blocks, hidden.unsqueeze(-2)), dim=-2)
        hidden = out
    mixed = model.text.final_input(blocks, hidden)[0]
    return model.text.norm(mixed).to(boundary.hidden.dtype)


@contextmanager
def stock_coda(model, adapters):
    swaps = []
    for name, adapter in adapters.items():
        relative, projection = name.split("_", 1)
        index = model.core_end + int(relative.removeprefix("coda"))
        block = model.text.layers[index]
        wrapped = getattr(block.self_attn, projection)
        swaps.append((wrapped, adapter))
        wrapped.linear = adapter.base
    try:
        yield
    finally:
        for wrapped, adapter in swaps:
            wrapped.linear = adapter


def compute_loss(model, row, training, adapters=None, retention_weight=0.0):
    boundary = model.capture(row)
    features = coda_hidden(model, boundary, training)
    positions = row["target_positions"]
    state = features[0, positions - 1]
    targets = row["ids"][0, positions]

    def project(selected, expected):
        raw = model.model.lm_head(selected).float()
        return F.cross_entropy(model.model.logit_softcap(raw), expected, reduction="sum")

    total = state.new_zeros((), dtype=torch.float32)
    for selected, expected in zip(state.split(48), targets.split(48), strict=True):
        if training:
            total = total + checkpoint(project, selected, expected, use_reentrant=False)
        else:
            total = total + project(selected, expected)
    loss = total / len(targets)
    if training and retention_weight:
        anchors = row["reference_positions"]
        with torch.no_grad(), stock_coda(model, adapters):
            stock = coda_hidden(model, boundary, recompute=False)[0, anchors - 1]
            teacher = F.log_softmax(model.model.logit_softcap(model.model.lm_head(stock).float()), dim=-1)
        current = features[0, anchors - 1]
        student = F.log_softmax(model.model.logit_softcap(model.model.lm_head(current).float()), dim=-1)
        loss = loss + retention_weight * F.kl_div(student, teacher, reduction="batchmean", log_target=True)
    return loss


def evaluate(model, rows):
    per_kind = defaultdict(list)
    with torch.no_grad():
        for row in rows:
            per_kind[row["kind"]].append(float(compute_loss(model, row, training=False)))
    scores = {kind: sum(values) / len(values) for kind, values in per_kind.items()}
    return sum(scores.values()) / len(scores), scores


def export(directory, adapters, rank, receipt):
    directory.mkdir()
    state = {}
    for name, layer in adapters.items():
        relative, projection = name.split("_", 1)
        index = 18 + int(relative.removeprefix("coda"))
        root = f"base_model.model.model.language_model.layers.{index}.self_attn.{projection}.linear"
        state[f"{root}.lora_A.weight"] = layer.down.weight.detach().float().cpu().contiguous()
        state[f"{root}.lora_B.weight"] = layer.up.weight.detach().float().cpu().contiguous()
    save_file(state, directory / "adapter_model.safetensors")
    metadata = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": rank, "lora_alpha": rank,
                "target_modules": ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"],
                "rank_pattern": {}, "alpha_pattern": {},
                "base_model_name_or_path": "thinkingmachines/Inkling-2-Mini", "bias": "none"}
    (directory / "adapter_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (directory / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def fit(model, adapters, train, dev, args):
    parameters = [tensor for tensor in adapters.parameters() if tensor.requires_grad]
    baseline, base_groups = evaluate(model, dev)
    print(json.dumps({"event": "dev-baseline", "loss": baseline, "groups": base_groups}), flush=True)
    best = baseline
    opt = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.035)
    order = list(range(len(train)))
    rng = random.Random(args.seed)
    stats = Counter()
    prefix = 0
    next_epoch = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        for name, tensor in adapters.named_parameters():
            if tensor.requires_grad:
                tensor.data.copy_(saved["weights"][name])
        opt.load_state_dict(saved["optim"])
        next_epoch = saved["next_epoch"]
        best = saved["best"]
        rng.setstate(saved["rng"])
        prefix = saved["updates"]
    for epoch in range(next_epoch, args.epochs):
        started = time.monotonic()
        rng.shuffle(order)
        opt.zero_grad(set_to_none=True)
        epoch_losses = defaultdict(list)
        for start in range(0, len(order), args.accumulate):
            indices = order[start:start + args.accumulate]
            assert indices
            for i in indices:
                row = train[i]
                loss = compute_loss(model, row, training=True, adapters=adapters, retention_weight=args.retention_weight)
                if not torch.isfinite(loss):
                    raise ValueError(f"non-finite training loss for {row['id']}")
                (loss / len(indices)).backward()
                epoch_losses[row["kind"]].append(float(loss.detach()))
                stats[row["kind"]] += 1
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            steps = (len(order) + args.accumulate - 1) // args.accumulate
            step = (epoch * steps + start // args.accumulate)
            fraction = max(0.1, min(1.0, (step+1)/20,
                                   0.5 + 0.5 * math.cos(math.pi * step / max(1,args.epochs * steps))))
            for group in opt.param_groups:
                group["lr"] = args.lr * fraction
            opt.step()
            opt.zero_grad(set_to_none=True)
            prefix += 1
            if prefix % 12 == 0 or prefix == 1:
                print(json.dumps({"event": "train", "epoch": epoch+1, "updates": prefix, "examples": stats,
                                  "grad_norm": float(norm), "loss": float(loss.detach()),
                                  "reserved_mib": torch.cuda.max_memory_reserved() >> 20,
                                  "elapsed_s": round(time.monotonic() - started, 1)}), flush=True)
        loss, groups = evaluate(model, dev)
        receipt = {"event": "epoch", "epoch": epoch+1, "dev_loss": loss,
                   "baseline_dev_loss": baseline, "dev_by_kind": groups, "updates": prefix,
                   "train_loss": {key: sum(values)/len(values) for key, values in epoch_losses.items()},
                   "peak_allocated_mib": torch.cuda.max_memory_allocated() >> 20,
                   "peak_reserved_mib": torch.cuda.max_memory_reserved() >> 20,
                   "selected_by_dev_loss": loss < best}
        if loss < best:
            best = loss
        export(args.output / f"epoch-{epoch+1:02d}", adapters, args.rank, receipt)
        payload = {"next_epoch": epoch+1, "updates": prefix, "best": best, "rng": rng.getstate(),
                   "optim": opt.state_dict(), "weights": {name: tensor.detach().cpu()
                   for name, tensor in adapters.named_parameters() if tensor.requires_grad}}
        temp = args.output / "trainer-state.tmp"
        torch.save(payload, temp)
        temp.replace(args.output / "trainer-state.pt")
        print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("checkpoint", "corpus", "output", "ready"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.00022)
    parser.add_argument("--seed", type=int, default=4252)
    parser.add_argument("--context", type=int, default=1120)
    parser.add_argument("--accumulate", type=int, default=6)
    parser.add_argument("--allocator-mib", type=int, default=53300)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--agent-receipts", type=Path)
    parser.add_argument("--reasoning-replay", type=Path)
    parser.add_argument("--additional-replay", type=Path)
    parser.add_argument("--repair-examples", type=Path)
    parser.add_argument("--repair-receipt", type=Path)
    parser.add_argument("--retention-weight", type=float, default=0.0)
    args = parser.parse_args()
    if bool(args.repair_examples) != bool(args.repair_receipt):
        parser.error("--repair-examples and --repair-receipt must be supplied together")
    if args.repair_examples and not args.reasoning_replay:
        parser.error("repair training requires verified one-shot reasoning replay")
    torch.set_num_threads(10)
    torch.manual_seed(args.seed)
    devices = torch.cuda.device_count()
    if devices != 1:
        raise RuntimeError(f"require the one GPU assigned by the broker, got {devices}")
    device = torch.device("cuda:0")
    capacity_mib = torch.cuda.get_device_properties(device).total_memory >> 20
    torch.cuda.set_per_process_memory_fraction(args.allocator_mib / capacity_mib, device)
    verified = verified_trajectories(args.agent_receipts) if args.agent_receipts else None
    replay = load_replay(args.reasoning_replay, args.corpus / "train.jsonl")
    extra = load_replay(args.additional_replay, args.corpus / "train.jsonl")
    replay = {**extra, **replay}
    repairs = load_repairs(args.repair_examples, args.repair_receipt, args.corpus) if args.repair_examples else []
    if args.reasoning_replay and len(replay) < 12:
        raise ValueError(f"insufficient verified reasoning replay: {len(replay)}")
    if args.retention_weight < 0 or (replay and not args.retention_weight):
        raise ValueError("reasoning replay must use a positive retention weight")
    print(json.dumps({"event": "objective", "retention_weight": args.retention_weight,
                      "verified_reasoning_replay": len(replay), "additional_teacher_replay": len(extra),
                      "verified_repairs": len(repairs)}), flush=True)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    splits = {}
    for split in ("train", "development"):
        source = args.corpus / f"{split}.jsonl"
        rows = read_rows(source, verified)
        if split == "train" and replay:
            rows = [{**row, "messages": [*row["messages"][:-1], replay[row["id"]]]}
                    if row["kind"] == "code" and row["id"] in replay else row for row in rows]
        if split == "train" and repairs:
            rows = [row for row in rows if row["kind"] != "code" or row["id"] in replay] + repairs
        counts = Counter(row["kind"] for row in rows)
        if any(counts[kind] < (100 if split == "train" else 3) for kind in ("code", "agent", "grid")):
            raise ValueError(f"incomplete training mixture in {split}: {counts}")
        values, rejected = tokenize(rows, tokenizer, args.context, "cpu", bool(args.retention_weight))
        accepted = Counter(row["kind"] for row in values)
        if any(accepted[kind] < (80 if split == "train" else 2) for kind in ("code", "agent", "grid")):
            raise ValueError(f"tokenization left an incomplete {split} mixture: {accepted}")
        splits[split] = values
        print(json.dumps({"event": "prepared", "split": split, "accepted": accepted,
                          "terminal_protocol_rows": sum(bool(row.get("terminal_protocol")) for row in rows),
                          "out_of_context": rejected, "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}),
              flush=True)
    old = time.monotonic()
    model = Inkling(args.checkpoint, device="cpu")
    model.text.to(device)
    model.model.lm_head.to(device)
    model.device = device
    for rows in splits.values():
        for row in rows:
            for key in ("ids", "mask", "target_positions", "reference_positions"):
                row[key] = row[key].to(device)
    with coda_lora(model, args.rank) as adapters:
        probe = compute_loss(model, splits["train"][0], training=True, adapters=adapters,
                             retention_weight=args.retention_weight)
        probe.backward()
        grads = [p.grad.float().square().sum() for p in adapters.parameters() if p.requires_grad and p.grad is not None]
        norm = float(torch.stack(grads).sum().sqrt())
        if not norm > 0:
            raise RuntimeError("coda adapter did not receive a nonzero gradient")
        for tensor in adapters.parameters():
            tensor.grad = None
        torch.cuda.synchronize()
        print(json.dumps({"event": "ready", "cuda": torch.cuda.get_device_name(),
                          "seconds": round(time.monotonic() - old, 1), "nonzero_gradient_norm": norm,
                          "allocated_mib": torch.cuda.memory_allocated() >> 20,
                          "peak_reserved_mib": torch.cuda.max_memory_reserved() >> 20}), flush=True)
        args.ready.touch(exist_ok=False)
        fit(model, adapters, splits["train"], splits["development"], args)


if __name__ == "__main__":
    main()
