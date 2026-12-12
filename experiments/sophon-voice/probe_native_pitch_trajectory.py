"""Check pitch-gradient transfer through exact native Talker replay schedules."""

from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from math import log2
import os
from pathlib import Path
import re
from statistics import median
import sys
import wave

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_delivery_word_pitch import MATERIAL_SEMITONES, MIN_VOICED_FRAMES, index, word_pitch
from prepare_talker_word_alignment import anchors_on_reference
from score_delivery_word_pitch import measure, spans_for


ARMS = ("stock", "learned", "descent", "ascent")
MIN_MOVEMENT_ST = .1
SIGNED_MEL_COMMANDS = {"down-3": -3., "down-1.5": -1.5, "up-1.5": 1.5, "up-3": 3.}


def register_cases(args):
    plan = read_pinned(args.panel, args.panel_sha256)
    pitch = read_pinned(args.pitch, args.pitch_sha256)
    native = read_pinned(args.trajectories, args.trajectories_sha256)
    recovered = read_pinned(args.targets, native["sources"]["targets"])
    stock = read_pinned(args.stock, native["sources"]["stock"])
    if (pitch["registration_sha256"] != args.panel_sha256 or pitch["source_sha256"] != native["sources"]["pitch"]
            or plan["sources"]["optimizer"] != native["sources"]["optimizer"]):
        raise ValueError("native trajectories must describe the same frozen pitch training panel")
    cases = defaultdict(dict)
    for row in pitch["rows"]:
        case = plan["cases"][row["case"]]
        key = case["source_target"]
        entry = native["examples"][key]
        position = str(row["word_index"])
        context = entry["contexts"][position]
        if (entry["cohort"], entry["style"], entry["script_sha256"], entry["trajectory"], context["words"]) != (
                "train", row["style"], row["script_sha256"], row["recordings"]["native"], row["words"]):
            raise ValueError(f"native trajectory is outside the registered training word context: {key}")
        if (position in cases[key] or context["target_st"] != row["pitch"]["directed"]["relative_semitones"]):
            raise ValueError(f"duplication or changed target in native trajectory: {key}")
        cases[key][position] = context
    return native, index(stock["rows"], "id"), index([row["pair"] for row in recovered["rows"]], "id"), cases


def trial_directions(engine, core, estimator, frames, memory, clock, vector, contexts, code_count, updates):
    import torch
    from torch.nn.functional import smooth_l1_loss

    from fit_native_delivery import decode, projected_frames
    from native_delivery_pitch import PITCH_SCALE_ST, prepare_pitch, render_relative_pitch

    def project(condition, *, training=False):
        decoded, _ = decode(core.m, engine.S, frames, memory, clock, clock["pre_step_cursors"], condition)
        return projected_frames(core.m, engine.S, decoded, training=training)

    with torch.no_grad():
        reference = project(None)
        learned = project(vector) - reference
        selected = [{"word_index": int(position), "clocks": {"human_directed": row["windows_s"]},
                     "pitch": {"human_directed": {"relative_semitones": row["target_st"]}}}
                    for position, row in contexts.items()]
        # Native Talker emits eight 20 ms mel frames per saved frame, dropping the original 25/26 boundary pairs.
        codes = torch.empty(code_count, device=frames.device)
        anchor = prepare_pitch(engine, core, (frames, None, codes, None), reference, selected, estimator=estimator)
    residuals = {"stock": torch.zeros_like(frames), "learned": learned}
    proxy = {"contexts": [], "status": "no_voiced_reference"}
    if anchor is not None:
        condition = torch.zeros_like(vector, requires_grad=True)
        predicted = render_relative_pitch(core, anchor, project(condition, training=True), training=True, estimator=estimator)
        target = anchor.target_st / PITCH_SCALE_ST
        loss = smooth_l1_loss(predicted / PITCH_SCALE_ST, target)
        gradient, = torch.autograd.grad(loss, condition)
        norm = float(gradient.norm())
        if not torch.isfinite(gradient).all():
            raise ValueError("pitch gradient through the native-clock training proxy was nonfinite")
        proxy = {"contexts": anchor.word_indices, "gradient_norm": norm, "status": "zero_gradient"}
        if norm > 0:
            # Compare both signs at the already trained condition norm. This is a per-case sensitivity probe.
            direction = -gradient * (vector.norm() / norm)
            with torch.no_grad():
                for arm, strength in updates.items():
                    projection = project(strength * direction)
                    residuals[arm] = projection - reference
                    result = render_relative_pitch(core, anchor, projection, training=False, estimator=estimator)
                    proxy[f"{arm}_pitch_st"] = result.tolist()
            proxy.update(status="measured", stock_pitch_st=anchor.reference_st.tolist(), target_pitch_st=anchor.target_st.tolist())
    return residuals, proxy


def local_support_gate(support, key, trajectory, contexts, samples, *, device):
    import torch

    example = support["examples"][key]
    count = samples // support["hop_samples"]
    if example["cohort"] != "train" or example["trajectory"] != trajectory or example["frame_count"] != count:
        raise ValueError(f"localized replay needs the same training trajectory and native frame grid: {key}")
    labels = {position: example["contexts"][position] for position in contexts}
    eligible = sorted({frame for row in labels.values() for frame in row["eligible_frames"]})
    protected = set(example["protected_frames"])
    if any(frame < 0 or frame >= count or frame in protected for frame in eligible):
        raise ValueError(f"the local pitch gate exceeds its registered unprotected frames: {key}")
    gate = torch.zeros(count, dtype=torch.bool, device=device)
    gate[eligible] = True
    return gate, {"eligible_frames": len(eligible), "protected_frames": len(protected),
                  "contexts": {position: label["status"] for position, label in labels.items()}}


def signed_mel_target(example, contexts):
    # The widest fully available word has the most room for both edges of the 40 ms taper.
    candidates = [(row["eligible_frames"], int(position)) for position, row in example["contexts"].items()
                  if position in contexts and row["status"] == "available" and len(row["eligible_frames"]) >= 4]
    if not candidates:
        return None
    frames, word = max(candidates, key=lambda choice: (len(choice[0]), -choice[1]))
    if frames != list(range(frames[0], frames[-1] + 1)):
        raise ValueError("a fully available word needs a continuous native frame window")
    return {"word_index": word, "start_frame": frames[0], "stop_frame": frames[-1] + 1}


def load_delivery_fit(args, plan, audit):
    from safetensors.torch import load_file
    import torch

    fit = read_pinned(args.fit, args.fit_sha256)
    if (fit["pitch_targets_sha256"] != plan["sources"]["pitch"] or fit["audit_sha256"] != args.audit_sha256
            or fit["voice_sha256"] != audit["conditioning"]["sha256"]):
        raise ValueError("the learned comparison uses a different acoustic release or pitch registration")
    vector_path = args.fit.parent / "conditions.safetensors"
    if digest(vector_path) != fit["best"]["condition_sha256"]:
        raise ValueError("the fitted delivery conditions changed")
    vectors = load_file(vector_path, device="cuda")["global_condition"]
    expected = (len(fit["styles"]), audit["representation"]["talker_hidden_width"])
    if vectors.shape != expected or not torch.isfinite(vectors).all():
        raise ValueError("the fitted delivery conditions changed geometry")
    return fit, vectors


def render(args):
    from safetensors.torch import load_file
    import torch

    from native_delivery_pitch import load_engine
    from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
    from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents

    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or not args.gpu.startswith("GPU-") or torch.cuda.device_count() != 1:
        raise ValueError("the native renderer probe requires its exact scoped CUDA device")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    audit = read_pinned(args.audit, args.audit_sha256)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("the acoustic path differs from the verified native release")
    verify_speech_assets(args.model, audit)
    plan, captures, pairs, cases = register_cases(args)
    support = read_pinned(args.local_pitch_support, args.local_pitch_support_sha256) if args.local_pitch_support else None
    if support and (support["trajectories_sha256"] != args.trajectories_sha256 or support["hop_samples"] != 480
                    or support["sample_rate_hz"] != 24_000 or support["material_semitones"] != MATERIAL_SEMITONES):
        raise ValueError("local pitch support must use the same original trajectories and 20 ms word grid")
    signed_mel = args.signed_mel_probe
    if signed_mel:
        from native_mel_pitch import MelPitch
        from render_native_axis_control import signed_vocoder

        if not support["stock_recognition_sha256"]:
            raise ValueError("signed mel calibration requires the pinned recognized stock word clock")
        mel_pitch = MelPitch("cuda")
    else:
        fit, vectors = load_delivery_fit(args, plan, audit)
    torch.manual_seed(20261211)
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)
    localized = bool(support and not signed_mel)
    estimator = None if signed_mel else deepcopy(core.hift.f0_predictor).double()
    updates = {} if signed_mel else {"descent": 1., "ascent": -1., **{
        f"descent-{index}": strength for index, strength in enumerate(args.descent_strengths, 1)}}
    if localized and args.localize_arm not in updates:
        raise ValueError("localization must compare against a registered gradient update")
    localized_arm = f"localized-{args.localize_arm}" if localized else None
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    result = {}
    for completed, (key, contexts) in enumerate(cases.items(), 1):
        entry, pair = plan["examples"][key], pairs[key]
        capture, native = captures[entry["trajectory"]], plan["trajectories"][entry["trajectory"]]
        latent = Path(native["path"])
        source = latent.with_suffix(".wav")
        if digest(latent) != native["latent_sha256"] or digest(source) != native["waveform_sha256"]:
            raise ValueError(f"archived native frames or PCM changed: {key}")
        with wave.open(str(source), "rb") as wav:
            archived = wav.readframes(wav.getnframes())
        prepared = load_file(latent, device="cuda")
        frames, memory = prepared["frames"], prepared["text_memory"]
        if len(frames) != pair["native_frames"] or capture["text_alignment"] != {
                name: pair["text_alignment"][name] for name in capture["text_alignment"]}:
            raise ValueError("the reference clock changed on the emitted Talker trajectory")

        stock_features = {}

        def remember(features, offset):
            stock_features[offset] = features.clone()
            return features

        def replay(values, condition=None, vocode=None):
            return replay_latents(core, engine, capture["language"], values, capture["native_adapter_plans"],
                                  capture["native_decoder_batches"], condition=condition, vocode=vocode)

        baseline = replay(frames, condition=remember if localized else None)
        row = {"style": entry["style"], "script_sha256": entry["script_sha256"], "text": capture["tagged_text"],
               "language": capture["language"], "contexts": contexts, "native_pcm_exact": baseline == archived, "arms": {}}
        samples = native["samples"]
        if support:
            gate, row["local_support"] = local_support_gate(support, key, entry["trajectory"], contexts, samples,
                                                             device=frames.device)
        if signed_mel:
            row["signed_target"] = signed_mel_target(support["examples"][key], contexts)
        if baseline == archived:
            if samples * 2 != len(baseline) or samples % 960:
                raise ValueError(f"waveform changed the original pairwise 20 ms mel clock: {key}")

            rendered = {}
            if signed_mel:
                rendered["stock"] = (baseline, 0.)
                if (target := row["signed_target"]) is not None:
                    frame_seconds = support["hop_samples"] / support["sample_rate_hz"]
                    window = tuple(target[side] * frame_seconds for side in ("start_frame", "stop_frame"))
                    for arm, amount in SIGNED_MEL_COMMANDS.items():
                        vocode = signed_vocoder(engine.EN._hift_batch, window, 0., amount, mel_pitch=mel_pitch,
                                                shift_excitation=False)
                        rendered[arm] = (replay(frames, vocode=vocode), 0.)
            else:
                def limit_to_support(features, offset):
                    return torch.where(gate[offset:offset + features.shape[-1]], features, stock_features[offset])

                residuals, row["proxy"] = trial_directions(engine, core, estimator, frames, memory, pair["text_alignment"],
                                                           vectors[fit["styles"].index(entry["style"])], contexts,
                                                           samples // 960, updates)
                for arm, difference in residuals.items():
                    delta = float(difference.square().mean().sqrt())
                    rendered[arm] = (baseline if arm == "stock" else replay(frames + difference), delta)
                    if localized and arm == args.localize_arm:
                        restricted = replay(frames + difference, condition=limit_to_support)
                        if not row["local_support"]["eligible_frames"] and restricted != baseline:
                            raise ValueError(f"an empty local pitch gate changed original PCM: {key}")
                        rendered[localized_arm] = (restricted, delta)
            for name, (signal, delta) in rendered.items():
                if len(signal) != len(baseline):
                    raise ValueError(f"fixed trajectory changed its sample count: {key}/{name}")
                path = args.out / f"{key}-{name}.wav"
                _wav(path, signal)
                row["arms"][name] = {"file": path.name, "waveform_sha256": digest(path), "samples": samples,
                                      "latent_delta_rms": delta}
        result[key] = row
        print(f"progress {completed}/{len(cases)} {key} exact={baseline == archived} arms={len(row['arms'])}", flush=True)
    localization = None
    if localized:
        updates[localized_arm] = updates[args.localize_arm]
        localization = {"support_sha256": args.local_pitch_support_sha256, "reference_arm": args.localize_arm,
                        "localized_arm": localized_arm}
    signed_probe = {"commands_st": SIGNED_MEL_COMMANDS, "support_sha256": args.local_pitch_support_sha256,
                    "mel_filter_sha256": mel_pitch.filter_sha256} if signed_mel else None
    write_json(args.out / "renders.json", {
        "scope": "Optimizer-training prompts with fixed emitted frames, native decoder schedule and pinned original voice.",
        "source_sha256": digest(Path(__file__)), "voice_sha256": audit["conditioning"]["sha256"], "fit_sha256": args.fit_sha256,
        "trajectories_sha256": args.trajectories_sha256, "panel_sha256": args.panel_sha256,
        "pitch_sha256": args.pitch_sha256, "gradient_update_strengths": updates, "localization": localization,
        "signed_mel_probe": signed_probe, "cases": result,
    })


def summarize(rows, field, arm):
    paired = [row for row in rows if {"stock", arm} <= row[field].keys()]
    shifts, errors, correct, material = [], [], 0, 0
    for row in paired:
        stock, intervention = (row[field][key] for key in ("stock", arm))
        target = row["target_st"]
        shift = intervention - stock
        shifts.append(abs(shift))
        errors.append(abs(intervention - target) - abs(stock - target))
        if abs(target - stock) >= MATERIAL_SEMITONES:
            material += 1
            correct += int(shift * (target - stock) > 0 and abs(shift) >= MIN_MOVEMENT_ST)
    return {"pairs": len(paired), "closer": sum(value < -1e-8 for value in errors), "material": material,
            "correct_direction": correct, "median_abs_pitch_shift_st": median(shifts) if shifts else None,
            "median_error_change_st": median(errors) if errors else None}


def summarize_by_target(rows, field, arm):
    matched = [row for row in rows if {"stock", arm} <= row[field].keys()]
    material, near = [], []
    for row in matched:
        stock = row[field]["stock"]
        selected = material if abs(row["target_st"] - stock) >= MATERIAL_SEMITONES else near
        selected.append(row)
    return {"all": summarize(matched, field, arm), "material": summarize(material, field, arm),
            "near_target": summarize(near, field, arm)}


def summarize_signed_response(rows, field, commands):
    targeted = [row for row in rows if row["signed_target"]]
    protected = [row for row in rows if row.get("local_support") == "near_target"]
    response = {}
    for arm, command in commands.items():
        shifts = [row[field][arm] - row[field]["stock"] for row in targeted if {"stock", arm} <= row[field].keys()]
        response[arm] = {"command_st": command, "registered_targets": len(targeted), "measured_targets": len(shifts),
                         "correct_command_direction": sum(shift * command > 0 and abs(shift) >= MIN_MOVEMENT_ST
                                                          for shift in shifts),
                         "median_signed_shift_st": median(shifts) if shifts else None,
                         "target_error": summarize(targeted, field, arm),
                         "near_target": summarize(protected, field, arm)}
    return response


def summarize_directive_response(rows, field, arm, requested):
    observed = [row[field] for row in rows if {"stock", arm} <= row[field].keys()]
    shifts = [[after - before for before, after in zip(row["stock"], row[arm], strict=True)] for row in observed]
    center = [change[1] for change in shifts]
    neighborhood = [max(abs(change[0]), abs(change[2])) for change in shifts]
    return {"registered": len(rows), "measured": len(shifts), "command_st": requested,
            "correct_direction": sum(value * requested > 0 and abs(value) >= MIN_MOVEMENT_ST for value in center),
            "median_focus_shift_st": median(center) if shifts else None,
            "median_abs_amount_error_st": median(abs(value - requested) for value in center) if shifts else None,
            "median_max_neighbor_movement_st": median(neighborhood) if shifts else None}


def score(args):
    from score_shared_talker import WaveformScorer

    renders = read_pinned(args.renders, args.renders_sha256)
    if renders["voice_sha256"] != args.voice_sha256:
        raise ValueError("clone comparison requires the original pinned conditioning voice")
    signed_probe = renders.get("signed_mel_probe")
    directive_probe = renders.get("directive_pitch_probe")
    scorer = WaveformScorer(args)
    args.out.with_suffix(".ready").touch(exist_ok=False)
    recordings, intervals = {}, defaultdict(set)
    frozen, observed, speech, rows = {}, {}, defaultdict(dict), []
    total = sum(len(case["arms"]) for case in renders["cases"].values())
    for identifier, case in renders["cases"].items():
        word_count = len(re.findall(r"\w+", case["text"].casefold()))
        lexical = words(case["text"])
        for arm, recording in case["arms"].items():
            key = identifier, arm
            path = args.renders.parent / recording["file"]
            duration = recording["samples"] / 24_000
            recordings[key] = path, recording["waveform_sha256"], recording["samples"]
            quality = scorer.score(path, recording["waveform_sha256"], case["text"], word_count, case["language"],
                                   duration, timestamps=True)
            speech[identifier][arm] = {**quality, "reference_words": word_count}
            timestamps = [dict(span, word=token, posterior_mean=1.) for span in quality["words"] for token in words(span["word"])]
            anchors = anchors_on_reference(lexical, {"word_spans": timestamps})
            for position, context in case["contexts"].items():
                index = int(position)
                clock = tuple(map(tuple, context["windows_s"]))
                frozen[key, position] = clock
                intervals[key].update(clock)
                clock = spans_for(anchors, index, duration)
                if clock is not None and lexical[index - 1:index + 2] == context["words"]:
                    observed[key, position] = clock
                    intervals[key].update(clock)
            print(f"speech {len(recordings)}/{total} {identifier} {arm}", flush=True)
    signal = measure(recordings, intervals)
    for identifier, case in renders["cases"].items():
        for position, context in case["contexts"].items():
            row = {"case": identifier, "style": case["style"], "word_index": int(position),
                   "fixed_clock": {}, "recognized_clock": {}}
            if directive_probe:
                row.update(cohort=case["cohort"], fixed_absolute={}, recognized_absolute={})
            else:
                row["target_st"] = context["target_st"]
            if "local_support" in case:
                row["local_support"] = case["local_support"]["contexts"][position]
            if signed_probe:
                target = case.get("signed_target")
                row["signed_target"] = bool(target and target["word_index"] == int(position))
            for arm in case["arms"]:
                key = identifier, arm
                for field, clocks in (("fixed_clock", frozen), ("recognized_clock", observed)):
                    clock = clocks.get((key, position))
                    windows = [signal[key][span] for span in clock] if clock is not None else None
                    pitch = word_pitch(windows) if windows is not None else None
                    if pitch is not None:
                        row[field][arm] = pitch["relative_semitones"]
                    if directive_probe and windows and all(len(window["pitch_hz"]) >= MIN_VOICED_FRAMES for window in windows):
                        row[field.replace("_clock", "_absolute")][arm] = [12 * log2(median(window["pitch_hz"])) for window in windows]
            rows.append(row)
    signed = signed_probe or directive_probe
    arms = dict.fromkeys(("stock", *signed["commands_st"])) if signed else dict.fromkeys(
        (*ARMS, *renders.get("gradient_update_strengths", ())))
    comparisons = {arm: {} for arm in arms if arm != "stock"}
    if not directive_probe:
        for arm in comparisons:
            comparisons[arm].update({field: summarize(rows, field, arm) for field in ("fixed_clock", "recognized_clock")})
    if not directive_probe and len(arms) > len(ARMS):
        common = {field: [row for row in rows if arms.keys() <= row[field].keys()]
                  for field in ("fixed_clock", "recognized_clock")}
        for arm in comparisons:
            comparisons[arm]["by_target"] = {field: summarize_by_target(rows, field, arm)
                                              for field in common}
            comparisons[arm]["matched_by_target"] = {field: summarize_by_target(matched, field, arm)
                                                       for field, matched in common.items()}
    for arm, summary in comparisons.items():
        paired = [(value["stock"], value[arm]) for value in speech.values() if arm in value]
        summary["speech"] = {"pairs": len(paired), "reference_words": sum(a["reference_words"] for a, _ in paired),
                             "stock_word_edits": sum(a["word_edits"] for a, _ in paired),
                             "word_edits": sum(b["word_edits"] for _, b in paired),
                             "median_clone_cosine_change": (median(b["baked_voice_cosine"] - a["baked_voice_cosine"]
                                                                  for a, b in paired) if paired else None)}
    localization = renders.get("localization")
    if localization:
        reference, restricted = (localization[key] for key in ("reference_arm", "localized_arm"))
        statuses = ("available", "partial_overlap", "protected_overlap", "near_target", "unmeasured_stock_clock")
        localization["matched_support"] = {}
        for field in ("fixed_clock", "recognized_clock"):
            matched = [row for row in rows if {"stock", reference, restricted} <= row[field].keys()]
            groups = {status: [row for row in matched if row["local_support"] == status] for status in statuses}
            localization["matched_support"][field] = {
                status: {arm: summarize(group, field, arm) for arm in (reference, restricted)} for status, group in groups.items()}
    if signed_probe:
        signed_probe["response"] = {field: summarize_signed_response(rows, field, signed_probe["commands_st"])
                                    for field in ("fixed_clock", "recognized_clock")}
    if directive_probe:
        for cohort in ("train", "validation"):
            distinct = [row for row in rows if row["cohort"] == cohort]
            directive_probe[cohort] = {
                field: {arm: summarize_directive_response(distinct, field, arm, amount)
                        for arm, amount in directive_probe["commands_st"].items()}
                for field in ("fixed_absolute", "recognized_absolute")}
    write_json(args.out, {"scope": renders["scope"], "renders_sha256": args.renders_sha256, "source_sha256": digest(Path(__file__)),
                          "asr_sha256": args.asr_sha256, "asr_device": args.asr_device, "asr_type": scorer.compute_type,
                          "speaker_model_sha256": args.speaker_model_sha256, "registered_contexts": len(rows),
                          "native_pcm_matches": sum(case["native_pcm_exact"] for case in renders["cases"].values()),
                          "gradient_update_strengths": renders.get("gradient_update_strengths"),
                          "localization": localization, "signed_mel_probe": signed_probe,
                          "directive_pitch_probe": directive_probe, "comparisons": comparisons, "rows": rows, "speech": speech})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    renderer = commands.add_parser("render")
    renderer.set_defaults(command=render)
    for name in ("audit", "model", "upstream", "panel", "pitch", "trajectories", "targets", "stock", "out"):
        renderer.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audit", "panel", "pitch", "trajectories"):
        renderer.add_argument(f"--{name}-sha256", required=True)
    renderer.add_argument("--fit", type=Path)
    renderer.add_argument("--fit-sha256")
    renderer.add_argument("--gpu", required=True)
    renderer.add_argument("--memory-mib", type=int, required=True)
    renderer.add_argument("--descent-strengths", type=float, nargs="+", default=[])
    renderer.add_argument("--local-pitch-support", type=Path)
    renderer.add_argument("--local-pitch-support-sha256")
    renderer.add_argument("--localize-arm", default="descent")
    renderer.add_argument("--signed-mel-probe", action="store_true")
    scorer = commands.add_parser("score")
    scorer.set_defaults(command=score)
    for name in ("renders", "voice", "asr", "speaker-model", "out"):
        scorer.add_argument(f"--{name}", type=Path, required=True)
    for name in ("renders", "voice", "asr", "speaker-model"):
        scorer.add_argument(f"--{name}-sha256", required=True)
    scorer.add_argument("--asr-device", choices=("cpu", "cuda"), required=True)
    args = cli.parse_args()
    if args.command is render and (args.descent_strengths != sorted(set(args.descent_strengths))
                                   or any(not 0 < value < 1 for value in args.descent_strengths)):
        cli.error("additional descent strengths must be increasing, distinct and between zero and one")
    if args.command is render and bool(args.local_pitch_support) != bool(args.local_pitch_support_sha256):
        cli.error("local pitch support requires its pinned registration")
    if args.command is render:
        if args.signed_mel_probe and (not args.local_pitch_support or args.fit or args.fit_sha256 or args.descent_strengths):
            cli.error("signed mel calibration requires local support and does not take gradient fit arguments")
        if not args.signed_mel_probe and not (args.fit and args.fit_sha256):
            cli.error("gradient replay requires its pinned delivery fit")
    args.command(args)
