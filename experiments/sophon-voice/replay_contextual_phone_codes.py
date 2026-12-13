"""Replay paired training vowel codes through the original native decoder."""

import importlib
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import torch
from audit_opening_breath import digest, read_pinned, write_json
from fit_shared_talker import verify_capture_model
from replay_contextual_word_conditioning import WordConditioningReplay
from safetensors.torch import load_file, save_file
from score_contextual_shared_eval import pinned
from select_contextual_training_targets import target_checks

from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents

ARMS = ("stock", "word-aligned", "phone-aligned")


def code_values(target, edits, arm):
    field = arm.replace("-", "_") + "_codes"
    native = [position for entry in edits for position in entry["native_codes"]]
    human = [position for entry in edits for position in entry[field]]
    if len(native) != len(human) or sorted(set(native)) != native or any(not 0 <= i < len(target) for i in human):
        raise ValueError("Human code targets must match the distinct registered native positions")
    return target[human].contiguous()


def training_evidence(replay, plan, plan_pin):
    comparison = pinned(replay / "comparison.json", replay / "comparison.sha256")
    manifest_path = replay / "render/manifest.json"
    manifest = pinned(manifest_path, replay / "render.sha256")
    catalog = pinned(replay / "catalog/registration.json", replay / "catalog/acoustic-capture.sha256")
    keys = [row["id"] for row in plan["rows"]]
    waveforms = {row["id"]: row["arms"] for row in manifest["rows"]}
    expected = {(key, arm) for key in keys for arm in ARMS}
    measured = {(row["anchor_case"], row["arm"]): row for row in catalog["cases"]}
    scores = {(row["anchor_case"], row["arm"]): row for row in comparison["rows"]}
    if (manifest["plan_sha256"] != plan_pin
            or catalog["manifest_sha256"] != digest(manifest_path)
            or comparison["measurements_sha256"] != digest(replay / "acoustic-results.sha256")
            or list(waveforms) != keys or len(manifest["rows"]) != len(keys)
            or measured.keys() != expected or scores.keys() != expected
            or len(catalog["cases"]) != len(expected) or len(comparison["rows"]) != len(expected)
            or any((measured[key, arm]["sha256"], measured[key, arm]["samples"])
                   != (waveforms[key][arm]["sha256"], waveforms[key][arm]["samples"]) for key, arm in expected)):
        raise ValueError("Feature capture requires the complete measured training comparison")
    return comparison, waveforms, scores


def qualified_targets(replay, plan, plan_pin, arm):
    comparison, waveforms, scores = training_evidence(replay, plan, plan_pin)
    if arm not in comparison["admitted"] or any(not all(target_checks(scores[key, arm], scores[key, "stock"]).values())
                                               for key in waveforms):
        raise ValueError("Feature capture requires an exact, fully qualified training replay arm")
    return {key: {**arms[arm], "arm": arm} for key, arms in waveforms.items()}


def paired_targets(replay, plan, plan_pin):
    comparison, waveforms, scores = training_evidence(replay, plan, plan_pin)
    admission = pinned(replay / "paired-admission.json", replay / "paired-admission.sha256")
    stock_keys = {scores[key, "stock"]["id"]: key for key in waveforms}
    stock_pairs = {(row["reader"], row["focus"]): sorted(stock_keys[case] for case in row["cases"])
                   for row in comparison["pair_results"] if row["arm"] == "stock"}
    checked_pairs = {(row["reader"], row["focus"]): sorted(row["ids"]) for row in admission["pairs"]}
    covered = [key for pair in checked_pairs.values() for key in pair]
    selected = {row["id"]: row for row in admission["rows"]}
    paired = {key for row in admission["pairs"] if row["admitted"] for key in row["ids"]}
    if (admission["plan_sha256"] != plan_pin or admission["render_sha256"] != digest(replay / "render/manifest.json")
            or admission["comparison_sha256"] != digest(replay / "comparison.json")
            or stock_pairs != checked_pairs or len(stock_pairs) != len(admission["pairs"])
            or any(len(pair) != 2 for pair in checked_pairs.values()) or sorted(covered) != sorted(waveforms)
            or not selected or selected.keys() != paired or len(selected) != len(admission["rows"])):
        raise ValueError("Feature capture must retain both readings of every admitted training pair")
    for key, row in selected.items():
        arm = row["arm"]
        item = waveforms[key][arm]
        if ((row["waveform_sha256"], row["samples"]) != (item["sha256"], item["samples"])
                or not all(target_checks(scores[key, arm], scores[key, "stock"]).values())):
            raise ValueError(f"Selected training waveform lost its acoustic or lexical qualification for {key}")
    return {key: {**waveforms[key][row["arm"]], "arm": row["arm"]} for key, row in selected.items()}


def render(args):
    work = args.work.resolve()
    plan = read_pinned(args.plan, args.plan_sha256)
    native_dir = (args.native or work / "native").resolve()
    code_dir = (args.codecs or work / "codec-targets").resolve()
    source_path = native_dir / "source.json"
    source = (read_pinned(source_path, plan["native_source_sha256"]) if args.native else
              pinned(source_path, work / "native-capture.sha256"))
    stock_path = native_dir / "summary.json"
    stock = read_pinned(stock_path, plan["native_summary_sha256"])
    audit = read_pinned(args.audit, source["audit_sha256"])
    keys = [row["id"] for row in plan["rows"]]
    stock_indices = {row["id"]: index for index, row in enumerate(stock["rows"])}
    indices = [stock_indices[key] for key in keys]
    reference = qualified_targets(work / "vowel-replay", plan, args.plan_sha256, args.export_arm) if args.export_arm else None
    if (not keys or sorted(set(indices)) != indices or len(stock_indices) != stock["replay_exact"]
            or (not args.native and len(keys) != stock["replay_exact"])
            or (args.native and indices != [row["native_panel_index"] for row in plan["rows"]])
            or source["voice_sha256"] != audit["conditioning"]["sha256"]
            or source["waveform_seed"] != "run_seed_plus_zero_based_panel_index" or source["decoder_steps"] != 2
            or source.get("training_arm") not in (None, "stock") or source["overlay_sha256"] is not None):
        raise ValueError("The phone replay needs the complete, unmodified native training references")
    if args.export_pairs:
        reference = paired_targets(work / "vowel-replay", plan, args.plan_sha256)
    total = len(reference) if reference else len(keys)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("The native speech engine differed from its pinned audit")
    verify_capture_model(args.model, audit, None)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("Phone-code replay requires one broker-scoped CUDA device")
    capacity = torch.cuda.get_device_properties(0).total_memory
    if not 0 < args.memory_mib * 1024**2 <= capacity:
        raise ValueError("The original decoder allocation exceeds its scoped GPU budget")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / capacity)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model.resolve()), S220_SLOTS="1", S220_NT="2", S220_AHEAD="0",
                      S220_KVC_WARM="0", S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0",
                      S220_HIFT_FOLD="1", S220_E2B_ALL="1", S220_RENDER_EVERY="2", E2V2_OUT_GAIN="0.5",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    torch.manual_seed(source["seed"])
    args.out.mkdir(mode=0o700)
    # Retain the capture's initialization order for the decoder excitation tables.
    core = engine.Core()
    trace = WordConditioningReplay(engine, core)
    (args.out / "ready").touch()
    rows = []
    exported = []
    try:
        for registered, index in zip(plan["rows"], indices, strict=True):
            anchor = stock["rows"][index]
            key = registered["id"]
            if reference and key not in reference:
                continue
            original = native_dir / f"{key}.safetensors"
            target_path = (code_dir / registered["human_codec_file"]).resolve(strict=True)
            if (registered["source_pcm_sha256"] != anchor["waveform_sha256"]
                    or not target_path.is_relative_to(code_dir) or digest(original) != anchor["latent_sha256"]
                    or digest(target_path) != registered["human_codec_sha256"]):
                raise ValueError(f"Native frame or human codec source changed for {key}")
            native = load_file(original, device="cuda")["frames"]
            target = load_file(target_path, device="cuda")["speech_token"].flatten().long()
            edits = registered["edits"]
            positions = torch.as_tensor([pos for edit in edits for pos in edit["native_codes"]],
                                        device="cuda", dtype=torch.long)
            if (list(native.shape) != anchor["latent_shape"] or (target < 0).any() or (target >= 6561).any()
                    or (positions < 0).any() or (positions >= anchor["replay_samples"] // 960).any()):
                raise ValueError(f"Replay target exceeds the native frame or hard-code range for {key}")
            result = {}
            chosen = reference[key]["arm"] if reference else None
            names = tuple(dict.fromkeys(("stock", chosen))) if chosen else ARMS
            for name in names:
                values = None if name == "stock" else code_values(target, edits, name)
                trace.begin("stock" if name == "stock" else "word-codes", positions, collect=bool(reference),
                            code_values=values)
                torch.manual_seed(source["seed"] + index)
                pcm = replay_latents(core, engine, anchor["language"], native, anchor["native_adapter_plans"],
                                     anchor["native_decoder_batches"])
                emitted = trace.finish()
                path = args.out / f"{key}-{name}.wav"
                _wav(path, pcm)
                checksum = digest(path)
                if (len(pcm) != 2 * anchor["replay_samples"] or
                        ((name == "stock" or not edits) and checksum != anchor["waveform_sha256"])):
                    raise RuntimeError(f"Reference PCM or output clock changed for {key}/{name}")
                result[name] = {"file": path.name, "sha256": checksum, "samples": len(pcm) // 2}
                if reference and name == "stock":
                    stock_codes = emitted["speech_token"]
                if name == chosen:
                    count = anchor["replay_samples"] // 960
                    if (checksum != reference[key]["sha256"] or len(pcm) != 2 * reference[key]["samples"]
                            or emitted["speech_token"].shape != (1, count)
                            or emitted["mel_conditioning"].shape != (80, 2 * count)
                            or not torch.isfinite(emitted["mel_conditioning"]).all()):
                        raise RuntimeError(f"Captured features differ from admitted PCM or its clock for {key}")
                    allowed = positions.tolist() if name != "stock" else []
                    changed = (emitted["speech_token"] != stock_codes).flatten().nonzero().flatten().tolist()
                    if not set(changed) <= set(allowed):
                        raise RuntimeError(f"Qualified training replay changed unregistered codes for {key}")
                    path = args.out / f"{key}.safetensors"
                    save_file({**emitted, "stock_speech_token": stock_codes.clone()}, str(path))
                    exported.append({"id": key, "arm": name, "file": path.name, "sha256": digest(path), "codes": count,
                                     "waveform_sha256": checksum, "samples": len(pcm) // 2,
                                     "edited_code_indices": allowed, "changed_code_indices": changed})
            rows.append({"id": key, "arms": result})
            print(f"{len(rows)}/{total} {key} native replay paired", flush=True)
    finally:
        trace.hook.remove()
        with core.cv:
            core.stop = True
            core.cv.notify_all()
        core.th.join(timeout=3)
    write_json(args.out / "manifest.json", {"scope": "Training-only fixed-clock native vowel-code replay",
                                            "plan_sha256": args.plan_sha256, "source_sha256": digest(source_path),
                                            "rows": rows})
    if reference:
        if {row["id"] for row in exported} != reference.keys():
            raise RuntimeError("The exported features omit qualified training readings")
        write_json(args.out / "targets.json", {"scope": "Training-only byte-exact qualified native vowel-code targets",
                                              "arm": args.export_arm, "plan_sha256": args.plan_sha256,
                                              "comparison_sha256": digest(work / "vowel-replay/comparison.json"),
                                              "admission_sha256": digest(work / "vowel-replay/paired-admission.json") if args.export_pairs else None,
                                              "native_source_sha256": digest(source_path), "rows": exported})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("work", "plan", "audit", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--codecs", type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", required=True, type=int)
    export = parser.add_mutually_exclusive_group()
    export.add_argument("--export-arm", choices=ARMS[1:])
    export.add_argument("--export-pairs", action="store_true")
    render(parser.parse_args())
