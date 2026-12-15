"""Measure duration drift and recover exact fitting mels on the original fixed frame sequence."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
from statistics import median
import sys

from audit_opening_breath import read_pinned, write_json


def load_fit(parent, evidence, pin):
    paths = ("plan/search.json", "plan/render/summary.json", "plan/render/source.json", "plan/acoustic.json")
    pins = read_pinned(evidence, pin)
    plan, summary, source, score = (read_pinned(parent / path, pins[path]) for path in paths)
    if (plan.get("fitting_duration_guard") is not True or plan.get("optimizer_validation_audio_opened") is not False
            or score["search_sha256"] != pins[paths[0]] or score["render_sha256"] != pins[paths[1]]
            or source["search_sha256"] != pins[paths[0]] or source["waveform_seed"] != "pinned_per_utterance"
            or summary["completed"] != summary["planned"] or summary["replay_exact"] != summary["planned"]):
        raise ValueError("Use the complete original fitting-only replay and duration score")
    takes = {row["id"]: row for row in summary["rows"]}
    if len(takes) != summary["planned"] or takes.keys() != plan["trials"].keys():
        raise ValueError("The exact replay does not cover the frozen fitting trials")
    return plan, source, takes, score


def attribute(plan, takes, score):
    cases = {row["id"]: row for row in plan["cases"]}
    samples_by_frame_count = defaultdict(set)
    for take in takes.values():
        samples_by_frame_count[take["latent_shape"][0]].add(take["replay_samples"])
    rows = []
    for style, arms in score["duration_misses"].items():
        for arm, misses in arms.items():
            for miss in misses:
                case = cases[miss["id"]]
                stock = takes[case["stock"]]
                candidate = takes[case["arms"][arm][str(miss["grade"])]]
                frames = candidate["latent_shape"][0] - stock["latent_shape"][0]
                samples = candidate["replay_samples"] - stock["replay_samples"]
                if case["style"] != style or candidate["replay_samples"] != miss["samples"] or abs(samples) <= miss["limit_samples"]:
                    raise ValueError("A duration miss differs from its registered waveform measurement")
                rows.append({**miss, "style": style, "arm": arm, "delta_frames": frames, "delta_samples": samples})
    return {"recordings": len(takes), "duration_misses": len(rows),
            "misses_aligned_with_frame_count": sum(row["delta_samples"] * row["delta_frames"] > 0 for row in rows),
            "distinct_frame_counts": len(samples_by_frame_count),
            "frame_counts_with_unique_duration": sum(len(values) == 1 for values in samples_by_frame_count.values()),
            "median_abs_delta_seconds": median(abs(row["delta_samples"]) / 24000 for row in rows) if rows else None,
            "rows": rows}


def capture(args, plan, source, takes):
    import numpy as np
    import torch

    from audit_opening_breath import digest
    from capture_strength_mels import replay_observed_mel
    from native_delivery_pitch import load_engine
    from search_native_effort import read_asset
    from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets

    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or not args.gpu.startswith("GPU-") or torch.cuda.device_count() != 1:
        raise ValueError("Original mel replay requires exactly its brokered GPU")
    memory_fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < memory_fraction <= 1:
        raise ValueError("Original mel replay requires a memory cap within the reserved GPU scope")
    audit = read_asset(plan["inputs"]["audit"])
    if (source["audit_sha256"] != plan["inputs"]["audit"]["sha256"] or source["voice_sha256"] != audit["conditioning"]["sha256"]
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("The original renderer and conditioning voice must match the fitting receipt")
    verify_speech_assets(args.model, audit)
    torch.cuda.set_per_process_memory_fraction(memory_fraction)
    torch.set_num_threads(2)
    torch.manual_seed(source["seed"])
    os.environ.update(S220_EVTOK="1", S220_EVCAP_AT="20", S220_EVCAP_NEXT="20", S220_EVCAP_END="10",
                      S_SPGAIN="3", E2V2_OUT_GAIN="0.5")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    assignments = defaultdict(list)
    for case in plan["cases"]:
        key = case["stock"]
        if plan["trials"][key]["condition_sha256"] is not None or not takes[key]["native_replay_exact"]:
            raise ValueError("Fixed-frame capture requires the original exact neutral take")
        assignments[key].append(case["id"])
    rows = []
    for number, (key, paired) in enumerate(sorted(assignments.items()), 1):
        take = takes[key]
        torch.manual_seed(plan["seeds"][key])
        mel = replay_observed_mel(engine, core, take, args.parent / "plan/render" / f"{key}.wav")
        if mel.shape != (80, take["replay_samples"] // 480):
            raise ValueError(f"Original decoder mel frame count changed for {key}")
        output = args.out / f"{key}.npy"
        np.save(output, mel, allow_pickle=False)
        rows.append({"id": key, "paired_targets": paired, "waveform_sha256": take["waveform_sha256"],
                     "latent_sha256": take["latent_sha256"], "samples": take["replay_samples"],
                     "mel": output.name, "mel_sha256": digest(output), "mel_shape": list(mel.shape)})
        print(f"Exact neutral decoder mels {number}/{len(assignments)} {key}", flush=True)
    write_json(args.out / "summary.json", {"fit_evidence_sha256": args.evidence_sha256, "voice_sha256": source["voice_sha256"],
                                           "anchors": len(rows), "fitting_pairs": len(plan["cases"]), "rows": rows})


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("parent", "evidence", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--evidence-sha256", required=True)
    parser.add_argument("--attribute-only", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--gpu")
    parser.add_argument("--memory-mib", type=int)
    args = parser.parse_args()
    plan, source, takes, score = load_fit(args.parent, args.evidence, args.evidence_sha256)
    if args.attribute_only:
        write_json(args.out, {"fit_evidence_sha256": args.evidence_sha256, **attribute(plan, takes, score)})
    else:
        if not all((args.model, args.upstream, args.gpu, args.memory_mib)):
            parser.error("mel capture requires --model, --upstream, --gpu and --memory-mib")
        capture(args, plan, source, takes)


if __name__ == "__main__":
    main()
