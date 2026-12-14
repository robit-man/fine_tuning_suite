"""Check whether native spectral effort and both lexical guards share a fitting direction."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import partial
from hashlib import sha256
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_delivery import (GRADED_STRENGTHS, LEXICAL_GUARDS, lexical_replay_loss, load_example,
                                 load_native_replay, native_retention, prepare_lexical_anchor, projected_frames,
                                 retention_loss)
from fit_native_mel_effort import FEATURES, spectral_profile
from native_delivery_pitch import load_engine
from native_phrase_delivery import anchored_mel, prepare_anchor
from phrase_common_descent import common_direction
from search_native_effort import checkpoint
from training_suite.training.sophon_voice.affect_strength import apply_strength
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets


def choose_cases(rows, styles):
    chosen = []
    for style in styles:
        candidates = defaultdict(list)
        for row in rows:
            if row["style"] == style:
                candidates[row["actor"]].append(row)
        if len(candidates) < 2:
            raise ValueError(f"Need two original fitting readers for {style}")
        for actor in sorted(candidates)[:2]:
            chosen.append(min(candidates[actor], key=lambda row: sha256(row["case"].encode()).digest()))
    return chosen


def spectral_readout(coefficients, mel):
    return spectral_profile(mel.double()) @ coefficients


def prepare_evaluation(engine, core, target_folder, row, refs, target, scale):
    pair = row["pair"]
    ref_path = Path(pair["native_latent_file"])
    native = load_native_replay(pair)
    example = load_example(row, target_folder)
    model, spec, adapter = core.m, engine.S, core.m2
    with torch.no_grad():
        decoded = native_retention(model, spec, native, example, None)
        lexical = prepare_lexical_anchor(model, spec, adapter, native[0].cuda(), decoded,
                                         refs.lexical[pair["native_latent_sha256"]])
    neutral = torch.zeros_like(model.bos, dtype=torch.float32).requires_grad_()
    reference = projected_frames(model, spec, native_retention(model, spec, native, example, neutral),
                                 training=True).detach()
    anchor = prepare_anchor(engine, core, refs, ref_path.stem, native[0].cuda(), reference)
    # Match the differentiable adapter kernel used to freeze the neutral anchor.
    zero = anchored_mel(engine, core, anchor, reference.detach().requires_grad_(), training=False)
    torch.testing.assert_close(zero, anchor.original_mel, rtol=0., atol=0.)
    desired = float(target["native_mel_effort_delta_db"])

    def evaluate(current, strength, *, protect_timing=False):
        control = apply_strength(current[0], strength, current[1])
        conditioned = native_retention(model, spec, native, example, control)
        predicted = projected_frames(model, spec, conditioned, training=True)
        mel = anchored_mel(engine, core, anchor, predicted, training=True)
        effort = refs.readout(mel) - anchor.reference_response
        spectral = F.smooth_l1_loss(effort / scale, effort.new_tensor(strength * desired / scale))
        _, words = lexical_replay_loss(adapter, predicted, lexical)
        losses = (spectral, *(words[name].double() for name in LEXICAL_GUARDS))
        if protect_timing:
            _, timing = retention_loss(model, decoded, conditioned)
            losses += (timing["replay_cursor_loss"].double(), timing["replay_stop_loss"].double())
        return losses, effort

    return evaluate


def check_case(engine, core, args, sources, refs, target, conditions, styles, scale):
    key = target["case"]
    evaluate = prepare_evaluation(engine, core, args.paired_frames.parent, sources[key], refs, target, scale)
    style = styles.index(target["style"])
    warm = conditions[:, style].detach()
    coefficient = warm.clone().requires_grad_()
    desired = float(target["native_mel_effort_delta_db"])
    measures, gradients = [], []

    initial = []
    for strength in GRADED_STRENGTHS:
        losses, effort = evaluate(coefficient, strength)
        initial.append(torch.stack(losses).detach())
        current = [torch.autograd.grad(item, coefficient, retain_graph=i + 1 < len(losses))[0]
                   for i, item in enumerate(losses)]
        gradients.extend(current)
        measures.append({"strength": strength, "native_effort_change_db": float(effort.detach()),
                         "human_target_db": strength * desired,
                         "gradient_norms": [float(vector.norm()) for vector in current]})
        del losses, effort
    direction, decision = common_direction(torch.stack(gradients))
    finite_checks = []
    if direction is not None:
        step_direction = direction / direction.norm()
        before = torch.stack(initial)
        for radius in (.015, .05):
            proposed = (warm - radius * step_direction).requires_grad_()
            after = torch.stack([torch.stack(evaluate(proposed, strength)[0]).detach() for strength in GRADED_STRENGTHS])
            changes = (after - before).cpu()
            finite_checks.append({"condition_step_l2": radius, "loss_changes": changes.tolist(),
                                  "all_losses_nonincreasing": bool((changes <= 0.).all()),
                                  "effort_improved": bool((changes[:, 0] < 0.).any())})
    return {"case": key, "style": target["style"], "actor": target["actor"], "zero_mel_exact": True,
            "objectives": ["native_mel_effort", *LEXICAL_GUARDS], "strengths": measures,
            "common_descent": decision, "finite_checks": finite_checks}


def load_setup(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or not args.gpu.startswith("GPU-") or torch.cuda.device_count() != 1:
        raise ValueError("Use the exact scoped CUDA device")
    torch.cuda.set_per_process_memory_fraction(
        args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    audit = read_pinned(args.audit, args.audit_sha256)
    guarded = read_pinned(args.guarded, args.guarded_sha256)
    targets = read_pinned(args.targets, args.targets_sha256)
    calibration = read_pinned(args.calibration, targets["calibration_sha256"])
    paired = read_pinned(args.paired_frames, guarded["targets_sha256"])
    lexical = read_pinned(args.lexical, guarded["native_lexical_replay_sha256"])
    anchors = read_pinned(args.anchors, args.anchors_sha256)
    voice = audit["conditioning"]["sha256"]
    if (targets["features"] != list(FEATURES) or calibration["features"] != list(FEATURES)
            or not calibration["accepted_for_native_spectral_gradient_preflight"]
            or guarded["audit_sha256"] != args.audit_sha256 or guarded["registration_sha256"] != targets["native_registration_sha256"]
            or anchors["audit_sha256"] != args.audit_sha256 or anchors["voice_sha256"] != voice
            or anchors["targets_sha256"] != args.targets_sha256 or anchors["paired_frames_sha256"] != guarded["targets_sha256"]
            or lexical["targets_sha256"] != guarded["targets_sha256"]
            or any(row["split"] != "train" for row in targets["rows"])):
        raise ValueError("Require the sealed native mel and lexical references on the fitting split")
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("The original Talker source changed")
    verify_speech_assets(args.model, audit)
    weights = checkpoint(args.guarded, guarded, audit)
    controls = torch.stack((weights["global_condition"], weights["strength_curvature"])).cuda()
    sources = {row["pair"]["id"]: row for row in paired["rows"]}
    takes = {}
    for path, pins in anchors["original_capture_receipts"].items():
        summary = read_pinned(Path(path) / "summary.json", pins["summary_sha256"])
        takes.update({row["id"]: row for row in summary["rows"]})
    entries = {row["id"]: (takes[row["id"]], row) for row in anchors["rows"]}
    if sorted(key for row in anchors["rows"] for key in row["paired_targets"]) != sorted(
        row["case"] for row in targets["rows"]
    ):
        raise ValueError("The neutral mel receipts must cover all paired spectral targets")
    refs = SimpleNamespace(anchors=entries, center=args.anchors.parent, lexical=lexical["rows"],
                           readout=partial(spectral_readout, torch.tensor(calibration["coefficients"],
                                                                         dtype=torch.float64, device="cuda")))
    scale = float(torch.quantile(torch.tensor([abs(row["native_mel_effort_delta_db"]) for row in targets["rows"]]), .75))
    if not 0. < scale < float("inf"):
        raise ValueError("Require a positive fitting-only effort loss scale")
    torch.manual_seed(anchors["seed"])
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model)
    return SimpleNamespace(engine=engine, core=core, sources=sources, refs=refs, scale=scale,
                           targets=targets["rows"], controls=controls, styles=guarded["styles"])


def run(args):
    setup = load_setup(args)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    cases = choose_cases(setup.targets, setup.styles)
    results = []
    for index, case in enumerate(cases, 1):
        item = check_case(setup.engine, setup.core, args, setup.sources, setup.refs, case, setup.controls,
                          setup.styles, setup.scale)
        results.append(item)
        print(f"Native spectral fitting gradient {index}/{len(cases)} {item['case']}", flush=True)
    write_json(args.out / "report.json", {
        "scope": "Original Talker condition-space spectral and lexical gradient preflight on fitting speech",
        "anchors_sha256": args.anchors_sha256, "targets_sha256": args.targets_sha256,
        "guarded_sha256": args.guarded_sha256, "source_sha256": digest(Path(__file__)),
        "fitting_effort_scale_db": setup.scale, "cases": len(results),
        "shared_gradient_cases": sum(row["common_descent"]["decision"] == "apply" for row in results),
        "finite_shared_improvement_cases": sum(any(check["all_losses_nonincreasing"] and check["effort_improved"]
                                                   for check in row["finite_checks"]) for row in results),
        "rows": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("audit", "model", "upstream", "guarded", "paired-frames", "targets", "calibration", "anchors", "lexical", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audit", "guarded", "targets", "anchors"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
