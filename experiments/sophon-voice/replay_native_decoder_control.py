"""Replay frozen native speech frames with the selected decoder word controls."""

from argparse import ArgumentParser
import importlib
import math
import os
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_word_control import adjust_decoder_conditioning
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav, read_panel, replay_latents


AXES = ("relative_energy", "pitch")
SETTINGS = {"0": [0., 0.], "50": [.5, .5], "100": [1., 1.], "150": [1.5, 1.5],
            "energy": [1., 0.], "pitch": [0., 1.]}


def make_condition(window, residual):
    first, last = (math.ceil(boundary / .02 - .5) for boundary in window)

    def condition(features, offset):
        stop = offset + features.shape[-1]
        if stop <= first or last <= offset:
            return features
        frames = torch.arange(offset, stop, device=features.device)
        focus = (first <= frames) & (frames < last)
        return adjust_decoder_conditioning(features[0], focus, residual).unsqueeze(0)

    return condition


def read_replay_panel(args):
    registration = read_pinned(args.registration, args.registration_sha256)
    evaluation = read_pinned(args.evaluation, registration["evaluation_sha256"])
    panel = read_panel(args.evaluation.parent / "panel.json", evaluation["panel_sha256"])
    summary = read_pinned(args.stock / "summary.json", registration["native_stock_index_sha256"])
    stock = read_pinned(args.stock / "source.json", args.stock_source_sha256)
    audit = read_pinned(args.audit, stock["audit_sha256"])
    if (registration["gauges"] != SETTINGS
            or [(row["id"], row["language"], row["tagged_text"]) for row in summary["rows"]] != list(map(tuple, panel))
            or summary["completed"] != len(panel) or summary["replay_exact"] != len(panel)
            or stock["panel_sha256"] != evaluation["panel_sha256"]
            or stock["voice_sha256"] != audit["conditioning"]["sha256"] or not stock["causal_drain"]
            or stock["word_control_strength"] != 0 or stock["decoder_steps"] != 2 or stock["sample_rate_hz"] != 24000
            or stock["waveform_seed"] != "run_seed_plus_zero_based_panel_index"):
        raise ValueError("native replay requires the original zero-strength capture in registered seed order")
    cases = {row["case"]: row for row in registration["cases"]}
    if (len(cases) != len(registration["cases"])
            or set(cases) != {f"{pair['case']}-marked" for pair in evaluation["pairs"]}):
        raise ValueError("frozen decoder replay omitted or duplicated marked cases")
    for row in summary["rows"]:
        name = row["id"]
        case = cases.get(name)
        if (not row["native_replay_exact"] or row["waveform_sha256"] != row["replay_sha256"]
                or digest(args.stock / f"{name}.safetensors") != row["latent_sha256"]):
            raise ValueError(f"native source frames changed for {name}")
        if case:
            start, end = case["estimated_s"]
            if (row["waveform_sha256"] != case["waveform_sha256"]
                    or read_pinned(args.stock / f"{name}.json", case["capture_sha256"]) != row
                    or not all(map(math.isfinite, (start, end))) or not start < end or not 0 < end <= row["audio_seconds"] + .02
                    or start >= row["audio_seconds"]):
                raise ValueError(f"causal word range or source capture changed for {name}")
    return registration, evaluation, audit, stock, summary["rows"], cases


def read_affine_weights(path, registration, evaluation, stock):
    fit = read_pinned(path, registration["fit_sha256"])
    fit_weights = path.parent / "word-control.safetensors"
    if (fit["control_layer"] != "decoder_conditioning" or not fit["decoder_affine"]
            or fit["control_axes"] != list(AXES) or fit["clocks_sha256"] != evaluation["training_clock_sha256"]
            or fit["audit_sha256"] != stock["audit_sha256"]
            or fit["best"]["checkpoint_sha256"] != registration["weight_sha256"]
            or digest(fit_weights) != registration["weight_sha256"]):
        raise ValueError("decoder replay requires the selected frozen control and graded settings")
    return fit_weights


def capture_ready_context(args, core, engine, stock, rows, calibrated):
    """Observe only original mels present at the first affected vocoder call."""
    import numpy as np

    from capture_stock_mel_context import ready_mels

    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    selected = [(index, row) for index, row in enumerate(rows) if row["id"] in calibrated["cases"]]
    observed = []
    anchor = args.out / "verify-stock.wav"
    for number, (index, row) in enumerate(selected, 1):
        label = row["id"]
        window = calibrated["cases"][label]["window_s"]
        frames = load_file(args.stock / f"{label}.safetensors", device="cuda")["frames"]
        sample = {}
        torch.manual_seed(stock["seed"] + index)
        pcm = replay_latents(core, engine, row["language"], frames, row["native_adapter_plans"],
                             row["native_decoder_batches"], vocode=ready_mels(engine.EN._hift_batch, window, sample))
        _wav(anchor, pcm)
        if len(pcm) != 2 * row["replay_samples"] or digest(anchor) != row["waveform_sha256"]:
            raise RuntimeError(f"Stock audio changed while observing ready context for {label}")
        anchor.unlink()
        record = {"id": label, "window_s": window, "waveform_sha256": row["waveform_sha256"]}
        if sample:
            path = args.out / f"{label}.npy"
            np.save(path, sample.pop("mel"), allow_pickle=False)
            record.update(sample, mel=path.name, mel_sha256=digest(path))
        observed.append(record)
        print(f"progress {number}/{len(selected)} ready original mel for {label}", flush=True)
    write_json(args.out / "summary.json", {"scope": "Original independent stock mels available before first pitch control",
                                           "replay_plan_sha256": args.calibrated_plan_sha256,
                                           "stock_sha256": args.stock_source_sha256,
                                           "mel_filter_sha256": calibrated["mel_filter_sha256"],
                                           "replay_exact": len(observed), "available": sum("mel" in row for row in observed),
                                           "rows": observed})


def render(args):
    registration, evaluation, audit, stock, rows, cases = read_replay_panel(args)
    fit_sha = registration["fit_sha256"]
    calibrated = None
    output_gain = None
    if args.calibrated_plan:
        from native_mel_pitch import MelPitch
        from render_native_axis_control import signed_vocoder

        fit_sha = args.calibrated_plan_sha256
        calibrated = read_pinned(args.calibrated_plan, fit_sha)
        if (calibrated["control_axes"] != list(AXES) or calibrated["gauges"] != SETTINGS
                or calibrated["registration_sha256"] != args.registration_sha256
                or calibrated["stock_source_sha256"] != args.stock_source_sha256
                or calibrated["evaluation_sha256"] != registration["evaluation_sha256"]
                or calibrated["mel_pitch_source_sha256"] != digest(Path(__file__).with_name("native_mel_pitch.py"))
                or calibrated["signed_vocoder_source_sha256"] != digest(Path(__file__).with_name("render_native_axis_control.py"))
                or set(calibrated["cases"]) != set(cases)):
            raise ValueError("calibrated replay differs from the frozen control plan or source panel")
        if output_gain := calibrated.get("emitted_loudness"):
            from emitted_loudness import apply_gain

            if (output_gain["source_sha256"] != digest(Path(__file__).with_name("emitted_loudness.py"))
                    or not 0 < output_gain["limit_db"] <= 12):
                raise ValueError("Output gain differs from the registered emitted-PCM actuator")
    else:
        weights_path = read_affine_weights(args.fit, registration, evaluation, stock)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("decoder replay requires the audited original Talker source")
    verify_speech_assets(args.model, audit)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise ValueError("decoder replay requires exactly the broker-scoped CUDA GPU")
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("decoder replay memory cap must fit the broker GPU")
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.manual_seed(stock["seed"])
    os.environ.update(SOPHON_MODEL_DIR=str(args.model), S220_SLOTS="1", S220_NT="2", S220_KVC_WARM="0",
                      S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0", S220_AHEAD="0",
                      S220_HIFT_FOLD="1", S220_E2B_ALL="1", E2V2_CFG="0", E2V2_KVC="1", E2V2_OUT_GAIN="0.5",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    core = engine.Core()
    with core.cv:
        core.stop = True
        core.cv.notify_all()
    core.th.join()
    if args.capture_ready_mels:
        return capture_ready_context(args, core, engine, stock, rows, calibrated)
    if calibrated:
        mel_pitch = MelPitch("cuda")
        if mel_pitch.filter_sha256 != calibrated["mel_filter_sha256"]:
            raise ValueError("native replay mel filterbank differs from the calibrated path")
    else:
        weights = load_file(weights_path, device="cuda")["marked_decoder_conditioning"]
        width = core.prompts["en"][0].shape[-2]
        if weights.shape != (len(AXES), 2 * width) or not torch.isfinite(weights).all():
            raise ValueError("frozen decoder conditioning weights do not match the native prompt dimensions")

    args.out.mkdir(mode=0o700)
    (args.out / "evaluation.json").write_bytes(args.evaluation.read_bytes())
    (args.out / "panel.json").write_bytes((args.evaluation.parent / "panel.json").read_bytes())
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    contract = {key: stock[key] for key in ("voice_sha256", "panel_sha256", "decoder_steps", "seed", "sample_rate_hz")}
    contract.update(word_control_fit_sha256=fit_sha, waveform_mode="fixed_native_frame_replay",
                    decoder_replay_plan_sha256=args.registration_sha256, stock_source_sha256=args.stock_source_sha256,
                    renderer_sha256=digest(Path(__file__)))
    completed, total = 0, len(rows) * len(SETTINGS)
    for arm, controls in SETTINGS.items():
        custom = arm in ("energy", "pitch")
        strength = 1. if custom else float(arm) / 100
        source = {**contract, "word_control_strength": strength}
        if custom:
            source["word_control_explicit_strengths"] = dict(zip(AXES, controls, strict=True))
        output = args.out / "audio" / arm
        output.mkdir(parents=True)
        write_json(output / "source.json", source)
        arm_rows = []
        residual = None if calibrated else weights.new_tensor(controls) @ weights
        for index, row in enumerate(rows):
            name = row["id"]
            window = cases[name]["estimated_s"] if name in cases and strength else None
            condition = make_condition(window, residual) if window and not calibrated else None
            applied, vocode = None, None
            if window and calibrated:
                case = calibrated["cases"][name]
                window = case.get("window_s", window)
                if not 0 <= window[0] < window[1] <= row["audio_seconds"] + .02 or window[0] >= row["replay_samples"] / 24000:
                    raise ValueError(f"Frozen local window exceeds the native waveform for {name}")
                applied = case["commands"][arm]
                if output_gain and abs(applied["level_db"]) > output_gain["limit_db"]:
                    raise ValueError(f"Registered output gain exceeded the measured range for {name}")
                vocode = signed_vocoder(engine.EN._hift_batch, window, 0. if output_gain else applied["level_db"], applied["pitch_st"],
                                        mel_pitch=mel_pitch if applied["pitch_st"] else None,
                                        shift_excitation=calibrated["selected_mode"] == "coupled")
            frames = load_file(args.stock / f"{name}.safetensors", device="cuda")["frames"]
            settings = (core, engine, row["language"], frames, row["native_adapter_plans"], row["native_decoder_batches"])
            torch.manual_seed(stock["seed"] + index)
            pcm = replay_latents(*settings, condition=condition, vocode=vocode)
            torch.manual_seed(stock["seed"] + index)
            if (len(pcm) != 2 * row["replay_samples"] or pcm != replay_latents(*settings, condition=condition, vocode=vocode)):
                raise RuntimeError(f"native decoder replay changed its sample count or repeatability for {arm}/{name}")
            limited_samples = 0
            if applied and output_gain:
                pcm, limited_samples = apply_gain(pcm, window, applied["level_db"])
            waveform = output / f"{name}.wav"
            _wav(waveform, pcm)
            checksum = digest(waveform)
            if (window is None or (applied and not (applied["level_db"] or applied["pitch_st"]))) and checksum != row["waveform_sha256"]:
                raise RuntimeError(f"untouched replay drifted from the archived native waveform for {arm}/{name}")
            emitted = {**row, "waveform_sha256": checksum, "replay_sha256": checksum, "controlled_span_s": window}
            if calibrated:
                emitted["applied_controls"] = applied
            if output_gain:
                emitted["output_loudness_limited_samples"] = limited_samples
            write_json(output / f"{name}.json", emitted)
            arm_rows.append(emitted)
            completed += 1
            print(f"progress {completed}/{total} replay {arm}/{name}", flush=True)
        write_json(output / "summary.json", {"completed": len(arm_rows), "replay_exact": len(arm_rows), "rows": arm_rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "stock", "evaluation", "audit", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--fit", type=Path)
    method.add_argument("--calibrated-plan", type=Path)
    parser.add_argument("--calibrated-plan-sha256")
    parser.add_argument("--capture-ready-mels", action="store_true",
                        help="Capture stock context before first intervention in each marked case")
    for name in ("registration-sha256", "stock-source-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", required=True, type=int)
    args = parser.parse_args()
    if args.calibrated_plan and not args.calibrated_plan_sha256:
        parser.error("--calibrated-plan requires --calibrated-plan-sha256")
    if args.capture_ready_mels and not args.calibrated_plan:
        parser.error("--capture-ready-mels requires --calibrated-plan")
    render(args)
