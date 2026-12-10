"""Continue the live Qwen4 attention adapter on computer-use rounds: supervised loss plus length-normalized DPO.

  fit_adapter.py --profile P --dataset D --shots DIR --out DIR [--updates N] [--rate R] [--beta B]

The profile is the serving profile with host-resident BF16 experts (trainable path); its adapter is the start
point and the DPO reference. Each row is packed by the serving backplane itself (same screenshots, same audio
connector, same tool catalog), so training sees exactly what serving sees. Writes attention.safetensors in the
serving schema and a report with losses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
import wave
from pathlib import Path
from threading import Event


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_pcm(path: str) -> bytes:
    with wave.open(path, "rb") as handle:
        return handle.readframes(handle.getnframes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--shots", type=Path, required=True, help="archived screenshots, remapped by file name")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--rate", type=float, default=2e-5)
    parser.add_argument("--beta", type=float, default=5.0, help="scale on the per-token log-ratio margin")
    parser.add_argument("--sft-weight", type=float, default=1.0)
    parser.add_argument("--no-action-share", type=float, default=None,
                        help="sample rows from no-action tasks at this share of updates (default: their share of rows)")
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    args = parser.parse_args()
    if args.no_action_share is not None and not 0 <= args.no_action_share <= 1:
        parser.error("--no-action-share must be between 0 and 1")
    if args.updates < 1:
        parser.error("--updates must be positive")

    import torch
    from safetensors.torch import save_file

    os.environ["PHOSPHOR_SCREENSHOT_DIR"] = str(args.shots.resolve())
    from training_suite.models.qwen4_tool_adapter import SCHEMA, Qwen4LowRankLinear
    from training_suite.sophon_native_server import load_acoustic_stack, read_profile
    from training_suite.tool_screenshots import screenshot_path

    profile = read_profile(args.profile)
    adapter_pin = profile["qwen4"]["adapter"]
    backplane, embed_pcm, _ = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    print(json.dumps({"phase": "resident"}), flush=True)
    model = backplane.model
    adapters = {name: module for name, module in model.named_modules() if isinstance(module, Qwen4LowRankLinear)}
    params = [p for module in adapters.values() for p in (module.down, module.up)]
    for p in params:
        p.requires_grad_(True)
    from safetensors import safe_open

    with safe_open(str(adapter_pin["path"]), framework="pt") as start:
        metadata = dict(start.metadata())

    rows = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    shot_root = args.shots.resolve()
    total = len(rows) + args.updates

    def remap(messages):
        """Point tool screenshot results at their archived copies."""
        remapped = list(messages)
        for index, message in enumerate(messages):
            original = screenshot_path(message)
            if original is None:
                continue
            archived = shot_root / Path(original).name
            if not archived.is_file():
                raise ValueError(f"missing archived screenshot: {archived}")
            envelope = json.loads(message["content"])
            envelope["data"]["screenshot"]["path"] = str(archived)
            remapped[index] = {**message, "content": json.dumps(envelope)}
        return remapped

    media_cache = {}

    def media(wav):
        if wav not in media_cache:
            media_cache[wav] = embed_pcm(read_pcm(wav), Event())
        return media_cache[wav]

    def target_message(raw):
        tokens = backplane.tokenizer.encode(raw, add_special_tokens=False)
        decoded = backplane.parse_assistant_ids(tokens, backplane.tokenizer)
        calls = [{"id": f"call_{i}", "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                 for i, c in enumerate(decoded["tool_calls"])]
        return {"role": "assistant", "content": (decoded["content"] or "").strip(), "tool_calls": calls}

    def pack(row, raw):
        return backplane.pack(remap(row["messages"]), media(row["wav"]), tools=row["tools"],
                              audio_index=row["audio_index"], response=target_message(raw))

    def logprob(packed):
        options = {"inputs_embeds": packed.inputs_embeds, "ple_input_ids": packed.input_ids} \
            if packed.inputs_embeds is not None else {"input_ids": packed.input_ids}
        labels = packed.labels[0, 1:]
        positions = (labels != -100).nonzero(as_tuple=True)[0]
        logits = model(**options, use_cache=False, position_ids=packed.position_ids,
                       logits_to_keep=positions).logits[0].float()
        score = -torch.nn.functional.cross_entropy(logits, labels[positions], reduction="sum")
        return score, positions.numel()

    usable, skipped = [], 0
    with torch.no_grad():
        for index, row in enumerate(rows, 1):  # reference log-probabilities and a packing check
            try:
                if row["kind"] == "pair":
                    chosen, n_chosen = logprob(pack(row, row["chosen"]))
                    rejected, n_rejected = logprob(pack(row, row["rejected"]))
                    row["reference"] = (chosen / n_chosen - rejected / n_rejected).item()
                else:
                    pack(row, row["target"])
                usable.append(row)
            except (ValueError, KeyError, RuntimeError) as error:
                skipped += 1
                print(json.dumps({"skipped": row["episode"], "error": str(error)[:200]}), flush=True)
            if index % 10 == 0 or index == len(rows):
                print(json.dumps({"done": index, "total": total, "checked": index, "rows": len(rows), "usable": len(usable),
                                  "skipped_rows": skipped}), flush=True)

    if not usable:
        raise ValueError("no dataset rows could be packed")

    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(params, lr=args.rate, weight_decay=0.0)
    rng = random.Random(42)
    history = []
    started = time.monotonic()
    quiet = [row for row in usable if row.get("task_kind") == "no_action"]
    busy = [row for row in usable if row.get("task_kind") != "no_action"]

    share = args.no_action_share
    if share is not None and ((share > 0 and not quiet) or (share < 1 and not busy)):
        raise ValueError("the requested no-action share needs usable rows from each sampled task group")

    def draw():
        if share is None:
            return rng.choice(usable)
        return rng.choice(quiet if rng.random() < share else busy)

    for step in range(1, args.updates + 1):
        row = draw()
        optimizer.zero_grad(set_to_none=True)
        if row["kind"] == "pair":
            chosen, n_chosen = logprob(pack(row, row["chosen"]))
            rejected, n_rejected = logprob(pack(row, row["rejected"]))
            margin = chosen / n_chosen - rejected / n_rejected - row["reference"]
            loss = -torch.nn.functional.logsigmoid(args.beta * margin) + args.sft_weight * -(chosen / n_chosen)
        else:
            value, count = logprob(pack(row, row["target"]))
            loss = args.sft_weight * -(value / count)
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise RuntimeError(f"non-finite loss at update {step} on {row['episode']}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append({"step": step, "kind": row["kind"], "task_kind": row.get("task_kind"),
                        "loss": round(loss_value, 4)})
        if step % 10 == 0 or step == args.updates:
            recent = history[-10:]
            print(json.dumps({"done": len(rows) + step, "total": total, "step": step,
                              "mean_loss": round(sum(h["loss"] for h in recent) / len(recent), 4),
                              "elapsed_s": round(time.monotonic() - started)}), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    tensors = {f"{name}.{part}": getattr(module, part).detach().float().cpu().contiguous()
               for name, module in adapters.items() for part in ("down", "up")}
    path = args.out / "attention.safetensors"
    save_file(tensors, str(path), metadata={**metadata, "schema": SCHEMA,
                                            "parent_sha256": adapter_pin["sha256"],
                                            "objective": "computer-use sft + length-normalized dpo"})
    (args.out / "report.json").write_text(json.dumps({
        "adapter_sha256": sha(path), "parent_sha256": adapter_pin["sha256"], "rows": len(rows), "usable": len(usable),
        "skipped": skipped, "updates": args.updates, "rate": args.rate, "beta": args.beta,
        "no_action_share": args.no_action_share, "no_action_rows": len(quiet),
        "dataset_sha256": sha(args.dataset), "history": history}, indent=1))
    print(json.dumps({"adapter_sha256": sha(path), "usable": len(usable), "skipped": skipped}), flush=True)


if __name__ == "__main__":
    main()
