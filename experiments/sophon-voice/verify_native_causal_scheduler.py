"""Verify the deployed terminal-drain fence through the actual native scheduler."""

from argparse import ArgumentParser
import importlib
import os
from pathlib import Path
import sys
from time import monotonic

import torch
from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json
from fit_opening_codes import reserve_device
from probe_native_causal_decoder_batches import read_pcm
from replay_saved_talker_frames import prime_renderer, render
from training_suite.sophon_causal_drain import fence_terminal_drains
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav


def load(path):
    return read_pinned(path, digest(path))


def run(args):
    reference = load(args.factorial / "capture/summary.json")
    repeat = load(args.repeat / "registration.json")
    identity = load(Path(repeat["archives"]["0"]["root"]) / "capture/source.json")
    audit = read_pinned(args.audit, identity["audit_sha256"])
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("The actual native scheduler must use the pinned original source")
    verify_speech_assets(args.model, audit)
    reserve_device(args.gpu, args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model), S220_SLOTS="1", S220_NT="2", S220_AHEAD="0",
                      S220_KVC_WARM="0", S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0",
                      S220_HIFT_FOLD="1", S220_E2B_ALL="1", S220_RENDER_EVERY="2", E2V2_CFG="0", E2V2_KVC="1",
                      E2V2_OUT_GAIN="0.5", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    torch.manual_seed(identity["seed"])
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    core = prime_renderer(engine)
    native_take = fence_terminal_drains(engine)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"pid": os.getpid(), "gpu": args.gpu, "memory_mib": args.memory_mib})
    result = []
    try:
        for index, case in enumerate(row for row in reference["rows"] if row["variant"] == "original"):
            source = Path(case["source_path"]).parent
            name = case["source_id"]
            row = load(source / f"{name}.json")
            tensor = source / f"{name}.safetensors"
            if digest(tensor) != row["latent_sha256"]:
                raise ValueError("Changed original native frames")
            frames = load_file(tensor, device="cuda")["frames"]
            correct = args.factorial / "capture" / case["takes"]["causal-both"]["file"]
            if digest(correct) != case["takes"]["causal-both"]["sha256"]:
                raise ValueError("Changed causal fixed-frame reference")
            expected = read_pcm(correct)
            takes = []
            for phase in (0, 1):
                started = monotonic()
                pcm, plans, batches = render(engine, core, row, frames, phase, identity["seed"] + index)
                elapsed = monotonic() - started
                filename = f'{case["id"]}-phase-{phase}.wav'
                _wav(args.out / filename, pcm)
                takes.append({"phase": phase, "file": filename, "sha256": digest(args.out / filename),
                              "samples": len(pcm) // 2, "same_reference": pcm == expected,
                              "adapter_exact": plans == row["native_adapter_plans"], "decoder_batches": batches,
                              "all_batches_causal": all(batch == 1 for batch in batches), "elapsed_s": elapsed})
                print(f'scheduler {case["id"]} {phase} exact={pcm == expected}', flush=True)
            result.append({"id": case["id"], "partition": case["partition"], "takes": takes,
                           "phase_identity": takes[0]["sha256"] == takes[1]["sha256"]})
    finally:
        with core.cv:
            core.stop = True
            core.cv.notify_all()
        core.th.join(timeout=5)
        engine.Render.take = native_take
    takes = [take for row in result for take in row["takes"]]
    write_json(args.out / "summary.json", {"scope": "Actual native Core._loop with original saved Talker frames, real E2 and HiFT, production terminal-drain fence, and both initial scheduler phases. Digital PCM only.",
               "factorial_sha256": digest(args.factorial / "capture/summary.json"), "rows": result,
               "summary": {"scripts": len(result), "captures": len(takes),
                           "phase_identical": sum(row["phase_identity"] for row in result),
                           "exact_causal_reference": sum(take["same_reference"] for take in takes),
                           "all_batches_causal": sum(take["all_batches_causal"] for take in takes),
                           "same_adapter_schedule": sum(take["adapter_exact"] for take in takes)}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("repeat", "factorial", "audit", "model", "upstream", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
