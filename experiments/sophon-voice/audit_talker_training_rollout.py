"""Compare teacher-forced Talker frames with their native streaming captures."""

import argparse
import importlib
import os
from pathlib import Path
from statistics import median
import sys

import torch
from safetensors.torch import load_file, save_file

from audit_opening_breath import digest, write_json
from fit_shared_talker import (
    encode_rehearsal, encode_utterance, load_manifest, read_rehearsal, split_rows, verify_assets,
)
from fit_talker_code_targets import emit
from native_phone_loss import emission_slots, load_phone_readout
from prepare_talker_codec_alignment import emitted_codes
from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.decoder_alignment import _load_adapter


def measure(example, replay, count, adapter, scale, readout):
    native = example.fitted
    error = replay - native
    native_logits, native_mel, _ = emit(adapter, native, count)
    replay_logits, replay_mel, _ = emit(adapter, replay, count)
    if (native_logits.shape[0] != count or replay_logits.shape != native_logits.shape
            or not all(tensor.isfinite().all() for tensor in (error, native_logits, replay_logits, native_mel, replay_mel))):
        raise ValueError("The paired frame replay has invalid codec coverage or values")
    code_agrees = native_logits.argmax(-1) == replay_logits.argmax(-1)
    result = {
        "frames": len(native), "exact_frames": int((replay == native).all(1).sum()),
        "max_frame_delta": float(error.abs().max()), "scaled_frame_rms": float((error / scale).square().mean().sqrt()),
        "codes": count, "same_codes": int(code_agrees.sum()),
        "mel_rms": float((replay_mel - native_mel).float().square().mean().sqrt()),
    }
    if getattr(example, "phones", None) is not None:
        targets = example.phones
        slots = emission_slots(len(native), count, native.device)
        result.update(focus_codes=len(targets.positions), same_focus_codes=int(code_agrees[targets.positions].sum()),
                      native_phone_loss=float(readout(native, targets, slots)),
                      replay_phone_loss=float(readout(replay, targets, slots)))
    return result


def native_graph_replay(engine, compiler, tokenizer, path, clock, frames):
    captured = load_file(path, device="cuda")
    memory, condition = captured.get("text_memory"), captured.get("text_condition")
    cursor = clock["pre_step_cursors"]
    count, offset = len(clock["token_ids"]), clock["text_context_length"]
    if memory is None:
        memory, compiled, context, condition = compiler.prep(
            engine.m, tokenizer, [""], ["en"], [{"ids": clock["token_ids"]}],
        )[0]
        if (compiled, context) != (count, offset):
            raise ValueError("Recomputed text memory changes the native cursor geometry")
    if len(cursor) != len(frames) or len(frames) > engine.Tmax or len(memory) != count + offset:
        raise ValueError("Captured histories exceed native graph geometry")
    engine.load(0, memory, count, offset, condition)
    engine.reset_slot(0)
    engine.reg.fill_(clock["register"])
    replay = torch.empty_like(frames)
    for index, position in enumerate(cursor):
        engine.pos.fill_(index)
        engine.cur.fill_(position)
        engine.first.fill_(index == 0)
        engine.done.zero_()
        if index:
            engine.fprev[0].copy_(frames[index - 1])
        engine.step()
        replay[index].copy_(engine.fout[0])
    return replay


@torch.no_grad()
def run(args):
    contract = load_manifest(args.contract, args.contract_sha256)
    audit = load_manifest(args.audit, contract["audit_sha256"])
    targets = load_manifest(args.targets, contract["targets_sha256"])
    split = load_manifest(args.split, contract["split_sha256"])
    if (targets["audit_sha256"] != contract["audit_sha256"]
            or targets["phone_supervision"]["weights"]["sha256"] != contract["phone_readout_sha256"]):
        raise ValueError("The replay requires the original fit and phone supervision inputs")
    training = [row for row in split_rows(targets, split)["train"] if row["pair"].get("phone_targets")]
    pools = read_rehearsal(args.rehearsal, contract["rehearsal_sha256"], audit, split)
    if (len(training) != contract["phone_training_targets"] or
            {name: {part: len(rows) for part, rows in pool["groups"].items()}
             for name, pool in pools.items()} != contract["rehearsal_pools"]):
        raise ValueError("The probe must cover the registered pronunciation and retention cohorts")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("The probe needs its exact broker-scoped GPU")
    capacity = torch.cuda.get_device_properties(0).total_memory
    if not 0 < args.memory_mib * 1024**2 <= capacity:
        raise ValueError("Invalid CUDA budget for the rollout probe")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / capacity)
    torch.manual_seed(contract["seed"])
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("Native source differs from the original Talker audit")
    verify_assets(args.model, audit)
    sources = args.upstream.resolve() / "sophon_expressive"
    sys.path.insert(0, str(sources))
    spec = importlib.import_module("talker220_model")
    compiler = importlib.import_module("talker220_engine")
    if any(Path(module.__file__).resolve().parent != sources for module in (spec, compiler)):
        raise ValueError("Talker module imported outside of its pinned checkout")
    model, tokenizer = spec.load(str(args.model), "cuda")
    model.eval().requires_grad_(False)
    scale = model.sd.detach().float()
    adapter = _load_adapter(args.upstream, args.model / "e2/config.json", args.model / "e2/model.safetensors",
                            audit, torch.device("cuda"))
    readout = load_phone_readout(targets["phone_supervision"], scale.numel(), torch.device("cuda"))
    engine = compiler.Engine(model, 1) if args.replay_native_graph else None
    if engine is not None:
        engine.capture()
    total = len(training) + sum(len(pool["groups"]["validation"]) for pool in pools.values())
    write_json(args.out / "ready.json", {"gpu": args.gpu, "recordings": total})
    measurements = {}

    def record(cohort, key, example, count, path, clock):
        replay = (native_graph_replay(engine, compiler, tokenizer, path, clock, example.fitted)
                  if engine is not None else example.stock)
        rows = measurements.setdefault(cohort, [])
        rows.append({"id": key, **measure(example, replay, count, adapter, scale, readout)})
        print(f"{sum(map(len, measurements.values()))}/{total} {key}", flush=True)

    for row in training:
        pair = row["pair"]
        if row["fitted_sha256"] != pair["compiled_text_sha256"]:
            raise ValueError(f"Pronunciation sample is not an original streaming capture: {pair['id']}")
        example = encode_utterance(row, args.targets.parent, spec, compiler, model, tokenizer)
        record("pronunciation_train", pair["id"], example, pair["target_codes"], Path(pair["compiled_text_file"]),
               pair["text_alignment"])
    for name, pool in pools.items():
        for row in pool["groups"]["validation"]:
            example, = encode_rehearsal([row], pool["capture"], pool["neutral"], spec, compiler, model, tokenizer)
            record(name + "_validation", row["id"], example, emitted_codes(len(example.fitted)),
                   pool["capture"] / f"{row['id']}.safetensors", row["text_alignment"])
    summary = {}
    for cohort, rows in measurements.items():
        summary[cohort] = {"recordings": len(rows), "median_scaled_frame_rms": median(row["scaled_frame_rms"] for row in rows),
                           **{key: sum(row.get(key, 0) for row in rows)
                              for key in ("frames", "exact_frames", "codes", "same_codes", "focus_codes", "same_focus_codes")}}
    write_json(args.out / "result.json", {"scope": "Original Talker decoder replay on archived streaming histories",
              "replay_mode": "native_graph" if engine is not None else "teacher_forced",
              "contract_sha256": args.contract_sha256, "script_sha256": digest(Path(__file__)),
              "summary": summary, "recordings": measurements, "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("contract", "audit", "targets", "split", "rehearsal", "upstream", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--replay-native-graph", action="store_true")
    run(parser.parse_args())
