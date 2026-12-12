"""Measure the teacher-forced pitch response on registered training prompts."""

from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
import os
from pathlib import Path
import sys
import wave

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_native_delivery import decode, load_example, projected_frames
from hift_reference_oracle import verify
from native_delivery_pitch import load_engine, local_pitch, prepare_pitch, render_relative_pitch
from prepare_talker_word_alignment import anchors_on_reference
from score_delivery_word_pitch import spans_for
from score_native_delivery import capture_rows
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import replay_latents


STRENGTHS = {"50": .5, "100": 1., "150": 1.5}


def scored_replays(args, plan, voice):
    result = {}
    for phase, path, pin, arm in (("stock", args.stock_score, args.stock_score_sha256, "stock"),
                                  ("candidate", args.candidate_score, args.candidate_score_sha256, "100")):
        recognized = read_pinned(path, pin)
        if (recognized["registration_sha256"] != args.registration_sha256
                or (phase == "candidate" and recognized["fit_sha256"] != args.fit_sha256)):
            raise ValueError("the generated word timing must describe the same voice checkpoint and training panel")
        files, native, pins = capture_rows(args.registration.parent, plan, phase, voice,
                                          recognized["fit_sha256"], recognized["condition_sha256"])
        if recognized["captures"] != pins or recognized["native_settings"] != native:
            raise ValueError("the score must bind the exact waveform capture")
        for row in recognized["rows"]:
            if row["arm"] != arm:
                continue
            waveform = files[row["style"], row["case"], arm]
            if row["waveform_sha256"] != waveform["waveform_sha256"]:
                raise ValueError("the recognized pitch neighborhood describes a different waveform")
            result[row["case"], arm] = (row, waveform)
    return result


def pcm_pitch(engine, core, estimator, recognition, capture, contexts):
    file = capture["path"]
    latent = file.with_suffix(".safetensors")
    verify(file, capture["waveform_sha256"])
    verify(latent, capture["latent_sha256"])
    with wave.open(str(file), "rb") as wav:
        archived = wav.readframes(wav.getnframes())
    observed = []

    def collect(hift, windows):
        observed[:] = [windows[-1][0].mel_cum]
        return engine.EN._hift_batch(hift, windows)

    frames = load_file(latent, device="cuda")["frames"]
    pcm = replay_latents(core, engine, capture["language"], frames, capture["native_adapter_plans"],
                         capture["native_decoder_batches"], vocode=collect)
    if not observed or pcm != archived:
        return None
    estimate = estimator(observed[0].to(torch.float64), finalize=True)[0].float()
    centers = (torch.arange(len(estimate), device=estimate.device) + .5) * .02
    spans = [dict(span, word=term, posterior_mean=1.) for span in recognition["words"] for term in words(span["word"])]
    lexical = words(recognition["reference"])
    anchors = anchors_on_reference(lexical, {"word_spans": spans})
    results = {}
    for row in contexts:
        index = row["word_index"]
        windows = spans_for(anchors, index, capture["replay_samples"] / 24000)
        if windows is None or lexical[index-1:index+2] != row["words"]:
            continue
        left, focus, right = [(centers >= lo) & (centers < hi) & (estimate > 55) for lo, hi in windows]
        if min(int(side.sum()) for side in (left, focus, right)) >= 2:
            results[index] = float(local_pitch(estimate, [(focus, left | right)])[0])
    return results


def reviewed_examples(args, plan, panel):
    recorded = read_pinned(args.optimizer, plan["sources"]["optimizer"])
    targets = read_pinned(args.targets, plan["sources"]["targets"])
    by_id = {row["pair"]["id"]: row for row in targets["rows"]}
    train = set(recorded["groups"]["train"])
    selected = defaultdict(list)
    for row in panel["rows"]:
        case = plan["cases"][row["case"]]
        if (case["source_target"] not in train or case["human_directed"] != row["recordings"]["human_directed"]
                or case["style"] != row["style"] or case["script_sha256"] != row["script_sha256"]):
            raise ValueError("the transfer audit requires the original optimizer-training pair")
        selected[row["case"]].append({**row, "pitch": {"human_directed": row["pitch"]["directed"]}})
    for name, case in plan["cases"].items():
        key = case["source_target"]
        link = recorded["links"][key]
        if (key not in train or by_id[key]["pair"]["human_recording"] != case["human_directed"]
                or link["style"] != case["style"] or link["text_sha256"] != case["script_sha256"]):
            raise ValueError(f"transfer case changed: {name}")
        yield name, case["style"], by_id[key], selected[name]


@torch.no_grad()
def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise ValueError("configure one broker-scoped CUDA device for the pitch audit")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    audit = read_pinned(args.audit, args.audit_sha256)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("the acoustic path differs from the verified native release")
    verify_speech_assets(args.model, audit)
    plan = read_pinned(args.registration, args.registration_sha256)
    panel = read_pinned(args.pitch_panel, args.pitch_panel_sha256)
    fit = read_pinned(args.fit, args.fit_sha256)
    if (panel["registration_sha256"] != args.registration_sha256
            or panel["source_sha256"] != plan["sources"]["human_pitch"]
            or fit["pitch_targets_sha256"] != panel["source_sha256"] or not fit["best"]
            or fit["audit_sha256"] != args.audit_sha256 or fit["voice_sha256"] != audit["conditioning"]["sha256"]):
        raise ValueError("require the original pronunciation and pitch supervision registration")
    parameter_file = args.fit.parent / "conditions.safetensors"
    verify(parameter_file, fit["best"]["condition_sha256"])
    vectors = load_file(parameter_file, device="cuda")["global_condition"]
    expected = (len(fit["styles"]), audit["representation"]["talker_hidden_width"])
    if vectors.shape != expected or not torch.isfinite(vectors).all():
        raise ValueError("the archived condition vectors changed geometry")
    torch.manual_seed(plan["seed"])
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)
    write_json(args.out.with_name("teacher-ready.json"), {"gpu": args.gpu, "memory_mib": args.memory_mib})
    observed, excluded, replay_misses, free_estimates = [], [], [], []
    cases = list(reviewed_examples(args, plan, panel))
    total = len(cases) + 2 * sum(bool(contexts) for _, _, _, contexts in cases)
    completed = 0
    replays = scored_replays(args, plan, audit["conditioning"]["sha256"])
    estimator = deepcopy(core.hift.f0_predictor).double()
    torch.use_deterministic_algorithms(False)
    for name, _, _, contexts in cases:
        if not contexts:
            continue
        arms = {}
        for arm in ("stock", "100"):
            values = pcm_pitch(engine, core, estimator, *replays[name, arm], contexts)
            arms[arm] = values
            if values is None:
                replay_misses.append({"case": name, "arm": arm})
            completed += 1
            print(f"progress {completed}/{total} {name} emitted {arm}", flush=True)
        if all(values is not None for values in arms.values()):
            for index in sorted(set(arms["stock"]) & set(arms["100"])):
                free_estimates.append({"case": name, "word_index": index, "stock_st": arms["stock"][index],
                                       "unit_st": arms["100"][index]})
    print(f"emitted replay matched {completed - len(replay_misses)}/{completed} PCM files; "
          f"{len(free_estimates)} contexts measured in both arms", flush=True)
    del estimator
    torch.use_deterministic_algorithms(True)
    core.hift.f0_predictor.to(torch.float64)
    for index, (name, style, row, contexts) in enumerate(cases, 1):
        if not contexts:
            print(f"progress {completed + index}/{total} {name} no voiced human context", flush=True)
            continue
        example = load_example(row, args.targets.parent)
        frames, memory, _, clock = example
        frames, memory = frames.cuda(), memory.cuda()

        def project(condition):
            decoded, _ = decode(core.m, engine.S, frames, memory, clock, clock["training_target_cursors"], condition)
            return projected_frames(core.m, engine.S, decoded, training=False)

        anchor = prepare_pitch(engine, core, example, project(None), contexts)
        available = set(anchor.word_indices) if anchor is not None else set()
        excluded.extend({"case": name, "word_index": item["word_index"]} for item in contexts
                        if item["word_index"] not in available)
        if anchor is not None:
            vector = vectors[fit["styles"].index(style)]
            strengths = {arm: render_relative_pitch(core, anchor, project(vector * strength), training=False).tolist()
                         for arm, strength in STRENGTHS.items()}
            for offset, word_index in enumerate(anchor.word_indices):
                observed.append({"case": name, "style": style, "word_index": word_index,
                                 "target_st": float(anchor.target_st[offset]), "stock_st": float(anchor.reference_st[offset]),
                                 "strengths_st": {arm: values[offset] for arm, values in strengths.items()}})
        print(f"progress {completed + index}/{total} {name} teacher-forced", flush=True)
    if len(observed) + len(excluded) != len(panel["rows"]):
        raise ValueError("the pitch audit lost registered word contexts")
    write_json(args.out, {
        "scope": "Pitch estimator on fitted recovery frames under teacher forcing. Native E2 and HiFT with fixed left context.",
        "registration_sha256": args.registration_sha256, "pitch_panel_sha256": args.pitch_panel_sha256,
        "fit_sha256": args.fit_sha256, "audit_sha256": args.audit_sha256, "source_sha256": digest(Path(__file__)),
        "stock_score_sha256": args.stock_score_sha256, "candidate_score_sha256": args.candidate_score_sha256,
        "gpu": args.gpu, "registered_prompts": len(cases), "registered_contexts": len(panel["rows"]),
        "work_units": total,
        "rows": observed, "unvoiced_reference": excluded, "native_replay_misses": replay_misses,
        "emitted_estimator": free_estimates,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("audit", "upstream", "model", "registration", "pitch-panel", "fit", "optimizer", "targets",
                 "stock-score", "candidate-score", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("audit-sha256", "registration-sha256", "pitch-panel-sha256", "fit-sha256",
                 "stock-score-sha256", "candidate-score-sha256", "gpu"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    run(cli.parse_args())
