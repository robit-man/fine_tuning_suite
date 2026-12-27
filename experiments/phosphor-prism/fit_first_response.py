"""Fit only the response path of the pinned 4B acoustic model and compare paired validation turns."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
from threading import Event
from time import monotonic
import wave

import torch
from safetensors.torch import save_file

from training_suite.sophon_first_response import FirstResponder, _RESPONSE, attach_adapter
from training_suite.sophon_native_server import configure_scoped_cuda
from training_suite.sophon_original_turn import NativeTeacherPolicy


def records(manifest):
    data = manifest.read_bytes()
    if sha256(data).hexdigest() != "f48832c2d1d319325bf33b8e685cd6335a72c6ff490a19c1416883c08491d6b3":
        raise ValueError("screened native manifest changed")
    rows = [row for line in data.splitlines() if (row := json.loads(line))["objective"] == "native_acoustic_turn"]
    groups = [{row[key] for row in rows if row["split"] == split} for key in ("group", "audio_sha256")
              for split in ("train", "validation", "test")]
    if any(groups[start + i] & groups[start + j] for start in (0, 3) for i in range(3) for j in range(i)):
        raise ValueError("overlapping native training and evaluation partitions")
    return [[row for row in rows if row["split"] == split] for split in ("train", "validation")]


def audio(row):
    path = Path(row["audio"])
    if sha256(path.read_bytes()).hexdigest() != row["audio_sha256"]:
        raise ValueError(f"changed source audio: {row['id']}")
    with wave.open(str(path), "rb") as stream:
        if stream.getparams()[:3] != (1, 2, 16000):
            raise ValueError(f"unsupported source audio: {row['id']}")
        return stream.readframes(stream.getnframes())


def target(row):
    text = row["assistant_target"]
    if row["decision"] == "reply":
        return text
    if row["decision"] == "task":
        if not row["native_tool_calls"] or not row["transcript"].strip():
            raise ValueError("task needs an admitted request and a verified action")
        call = {"name": "delegate", "arguments": {}}
    elif row["decision"] == "elsewhere":
        call = {"name": "conversation_disposition", "arguments": {"action": "ignore"}}
    else:
        raise ValueError("unexpected decision")
    return (text + "\n" if text else "") + "<tool_call>\n" + json.dumps(call, ensure_ascii=False) + "\n</tool_call>"


def evaluate(responder, rows, out, stage):
    counts, elapsed, first = Counter(), [], []
    with (out / f"{stage}.jsonl").open("x") as log:
        for index, row in enumerate(rows, 1):
            started = monotonic()
            prefix = []
            try:
                reply = responder.generate(audio(row), Event(), on_prefix=lambda _: prefix.append(monotonic() - started))
                decision, speech = reply.decision, reply.speech
            except ValueError as error:
                decision, speech = "invalid", ""
                counts[str(error)] += 1
            elapsed.append(monotonic() - started)
            if prefix:
                first.extend(prefix)
            expected = row["decision"]
            counts[f"{expected}/{decision}"] += 1
            if expected == decision and decision == "task":
                counts["spoken_tasks"] += bool(speech)
            if expected == "reply" and row.get("evaluation_kind") == "reading":
                counts["reading_exact"] += speech == row["assistant_target"]
            log.write(json.dumps(dict(id=row["id"], expected=expected, decision=decision, speech=speech,
                                      elapsed_s=elapsed[-1], prefix_s=prefix[0] if prefix else None)) + "\n")
            print(json.dumps(dict(case=row["id"], stage=stage, progress=index, expected=expected, decision=decision)))
    return dict(counts=counts, total=len(rows), median_decode_s=median(elapsed),
                median_prefix_s=median(first) if first else None, prefixes=len(first))


def fit(responder, rows, weights):
    optimizer = torch.optim.AdamW(list(weights.values()), lr=0.0001)
    # The set contains 48 independently screened acknowledgments. Rehearse
    # those examples alongside every other training turn, including silence.
    screened = [row for row in rows if row["decision"] == "task" and row["assistant_target"]]
    examples = (rows + screened * 2) * 2
    random.Random(4921).shuffle(examples)
    tokenizer = responder.tokenizer
    losses = []
    state = _RESPONSE.set(True)
    try:
        for index, row in enumerate(examples, 1):
            ids, features = responder.encode(audio(row))
            answer = tokenizer.encode(target(row), add_special_tokens=False) + [tokenizer.eos_token_id]
            inputs = torch.cat((ids, ids.new_tensor([answer])), dim=1)
            labels = inputs.clone()
            labels[:, :ids.shape[1]] = -100
            result = responder.model(input_ids=inputs, labels=labels, use_cache=False, **features)
            if not result.loss.isfinite():
                raise ValueError("nonfinite response loss")
            (result.loss / 4).backward()
            losses.append(result.loss.item())
            if index % 4 == 0 or index == len(examples):
                torch.nn.utils.clip_grad_norm_(list(weights.values()), 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            print(json.dumps(dict(case=row["id"], stage="fit", progress=index, loss=losses[-1])))
    finally:
        _RESPONSE.reset(state)
    return dict(rows=len(rows), presentations=len(examples), mean_loss=sum(losses) / len(losses), parameters=sum(w.numel() for w in weights.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "source", "manifest", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    train, validation = records(args.manifest)
    configure_scoped_cuda(20500)
    torch.manual_seed(4921)
    policy = NativeTeacherPolicy(args.model, args.source, threads=4, device="cuda:0")
    policy.warmup(lambda **fields: print(json.dumps(fields)))
    responder = FirstResponder(policy)
    probes = [audio(row) for row in validation[:4]]
    original = [policy(pcm) for pcm in probes]
    (args.out / "ready").touch()
    summary = {"stock": evaluate(responder, validation, args.out, "stock")}
    weights = attach_adapter(policy.model)
    summary["fit"] = fit(responder, train, weights)
    if original != [policy(pcm) for pcm in probes]:
        raise RuntimeError("the original turn probabilities changed")
    summary["unchanged_floor_probes"] = len(probes)
    adapter = args.out / "response.safetensors"
    save_file({name: value.detach().cpu() for name, value in weights.items()}, str(adapter))
    summary["adapter_sha256"] = sha256(adapter.read_bytes()).hexdigest()
    responder.adapted = True
    summary["adapted"] = evaluate(responder, validation, args.out, "adapted")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
