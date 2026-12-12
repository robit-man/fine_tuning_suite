"""Register and render controlled word-pitch training examples on original Talker speech."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import isfinite
import os
from pathlib import Path
import sys
import wave

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_delivery_word_pitch import index
from prepare_talker_word_alignment import anchors_on_reference
from register_native_pitch_support import HOP, SAMPLE_RATE, word_frames
from score_delivery_word_pitch import spans_for
from training_suite.training.sophon_voice.data import transcript_digest


COMMANDS = {"down-3": -3., "down-1.5": -1.5, "up-1.5": 1.5, "up-3": 3.}
REVIEW_AMOUNTS = {"down-2.25": -2.25, "down-0.75": -.75, "up-0.75": .75, "up-2.25": 2.25}
MIN_CONTROL_FRAMES = 4


def choose_focus(name, lexical, words_on_pcm, samples):
    options = []
    for position in range(1, len(lexical) - 1):
        windows = spans_for(words_on_pcm, position, samples / SAMPLE_RATE)
        if windows is None or any(left[1] > right[0] for left, right in zip(windows, windows[1:])):
            continue
        focus = word_frames([windows[1]], samples // HOP)
        if len(focus) >= MIN_CONTROL_FRAMES:
            # Pick independently of F0, human delivery, or any measured treatment response.
            rank = sha256(f"{name}:{position}".encode()).digest()
            options.append((rank, position, windows, min(focus), max(focus) + 1))
    if not options:
        return None
    _, position, windows, start, stop = min(options)
    return {"word_index": position, "words": lexical[position - 1:position + 2], "windows_s": windows,
            "start_frame": start, "stop_frame": stop, "eligible_interior_words": len(options)}


def register(args):
    plan = read_pinned(args.trajectories, args.trajectories_sha256)
    clocks = read_pinned(args.clocks, args.clocks_sha256)
    registered = index(clocks["rows"], "parent")
    stock = read_pinned(args.stock, plan["sources"]["stock"])
    captures = index(stock["rows"], "id")
    cohorts = {}
    for entry in plan["examples"].values():
        identity = entry["cohort"], entry["script_sha256"]
        if cohorts.setdefault(entry["trajectory"], identity) != identity:
            raise ValueError("one original physical trajectory crosses optimizer cohorts")
    cases, counts = {}, Counter()
    for name, expected in plan["trajectories"].items():
        capture, observed = captures[name], registered[name]
        cohort, script = cohorts[name]
        text = capture["tagged_text"]
        if (expected["waveform_sha256"] != observed["hash"] or expected["waveform_sha256"] != capture["waveform_sha256"]
                or round(observed["seconds"] * SAMPLE_RATE) != expected["samples"]
                or transcript_digest(text) != script):
            raise ValueError(f"stock alignment does not match directive source: {name}")
        lexical = words(text)
        clocks_on_words = anchors_on_reference(lexical, observed)
        focus = choose_focus(name, lexical, clocks_on_words, expected["samples"])
        cases[name] = {"cohort": cohort, "script_sha256": script, "text": text, "language": capture["language"],
                       "stock_sha256": expected["waveform_sha256"], "focus": focus}
        counts[cohort, "qualifies" if focus else "stock_only"] += 1
    split = {name: {case["script_sha256"] for case in cases.values() if case["cohort"] == name}
             for name in ("train", "validation")}
    if split["train"] & split["validation"] or not all(split.values()):
        raise ValueError("explicit pitch examples require script-isolated training and optimizer checks")
    write_json(args.out, {"scope": "Explicit signed pitch directives with one registered stock word interior per qualifying script.",
                          "provenance": "Operator-specified acoustic directions for native augmentation. Original human pitch is not a direction label.",
                          "source_sha256": digest(Path(__file__)), "trajectories_sha256": args.trajectories_sha256,
                          "stock_clock_sha256": args.clocks_sha256, "stock_sha256": plan["sources"]["stock"],
                          "counts": {name: {kind: counts[name, kind] for kind in ("qualifies", "stock_only")}
                                     for name in split},
                          "commands_st": COMMANDS, "hop_samples": HOP, "sample_rate_hz": SAMPLE_RATE, "cases": cases})


def directive_review(dataset, fit, registration):
    cases = {key: case for key, case in dataset["cases"].items() if case["cohort"] == "validation" and case["focus"]}
    if fit["registration_sha256"] != registration or fit["reserved_interpolation"].keys() != cases.keys():
        raise ValueError("requested levels must cover every eligible reserved stock word")
    desired = {f"{mode}-{name}": value for mode in ("raw", "calibrated") for name, value in REVIEW_AMOUNTS.items()}
    applied = {}
    for key, requests in fit["reserved_interpolation"].items():
        if {name: amount["desired_st"] for name, amount in requests.items()} != REVIEW_AMOUNTS:
            raise ValueError(f"held directive amounts changed: {key}")
        commands = {f"raw-{name}": amount for name, amount in REVIEW_AMOUNTS.items()}
        for name, record in requests.items():
            command = record["calibrated_command_st"]
            if not isfinite(command) or abs(command) > 3. or command * REVIEW_AMOUNTS[name] <= 0:
                raise ValueError(f"calibrated pitch command exceeds its signed range: {key}/{name}")
            commands[f"calibrated-{name}"] = command
        applied[key] = commands
    return cases, desired, applied


def render(args):
    import torch
    from safetensors.torch import load_file

    from native_delivery_pitch import load_engine
    from native_mel_pitch import MelPitch
    from native_voicing import NativeVoicingGate
    from render_native_axis_control import signed_vocoder
    from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
    from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents

    plan = read_pinned(args.trajectories, args.trajectories_sha256)
    dataset = read_pinned(args.directives, args.directives_sha256)
    stock = read_pinned(args.stock, plan["sources"]["stock"])
    audit = read_pinned(args.audit, args.audit_sha256)
    if (dataset["trajectories_sha256"] != args.trajectories_sha256 or dataset["stock_sha256"] != plan["sources"]["stock"]
            or dataset["commands_st"] != COMMANDS or dataset["hop_samples"] != HOP or dataset["sample_rate_hz"] != SAMPLE_RATE
            or dataset["cases"].keys() != plan["trajectories"].keys()
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("explicit pitch requires the frozen original streams, words and commands")
    verify_speech_assets(args.model, audit)
    voiced_pitch_floor_hz = None
    voicing_mode, voicing_parameters = None, None
    if args.voicing:
        voicing = read_pinned(args.voicing, args.voicing_sha256)
        if voicing["directive_sha256"] != args.directives_sha256:
            raise ValueError("voicing protection must use the fitted stock and directive panel")
        voicing_mode = voicing.get("selected_mode", "floor")
        if voicing_mode == "classifier":
            if voicing["feature_source_sha256"] != digest(Path(__file__).with_name("native_voicing.py")):
                raise ValueError("runtime voicing features must match the calibrated model")
            voiced_pitch_floor_hz = voicing["native_floor_hz"]
            voicing_parameters = voicing["classifier"]
        elif voicing_mode == "floor":
            voiced_pitch_floor_hz = voicing["selected_floor_hz"]
        else:
            raise ValueError("unrecognized voicing protection mode")
    if args.review:
        fit = read_pinned(args.review, args.review_sha256)
        selection, desired, commands = directive_review(dataset, fit, args.directives_sha256)
    else:
        selection, desired = dataset["cases"], COMMANDS
        commands = dict.fromkeys(selection, COMMANDS)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or not args.gpu.startswith("GPU-") or torch.cuda.device_count() != 1:
        raise ValueError("directive replay requires its exact CUDA scope")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(20261211)
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)
    mel_pitch = MelPitch("cuda")
    voicing_classifier = NativeVoicingGate(voicing_parameters, device="cuda") if voicing_parameters else None
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    captures = index(stock["rows"], "id")
    cases = {}
    for completed, (key, case) in enumerate(selection.items(), 1):
        source, capture = plan["trajectories"][key], captures[key]
        path = Path(source["path"])
        audio = path.with_suffix(".wav")
        if (digest(path) != source["latent_sha256"] or digest(audio) != case["stock_sha256"]
                or source["waveform_sha256"] != case["stock_sha256"]):
            raise ValueError(f"original acoustic source changed: {key}")
        with wave.open(str(audio), "rb") as archived:
            if (archived.getframerate(), archived.getnchannels(), archived.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                raise ValueError(f"original PCM sample geometry changed: {key}")
            reference = archived.readframes(archived.getnframes())
        frames = load_file(path, device="cuda")["frames"]

        def replay(vocode=None):
            return replay_latents(core, engine, capture["language"], frames, capture["native_adapter_plans"],
                                  capture["native_decoder_batches"], vocode=vocode)

        baseline = replay()
        if baseline != reference or len(baseline) != 2 * source["samples"]:
            raise ValueError(f"stock PCM failed its exact replay check: {key}")
        arms, contexts = {"stock": baseline}, {}
        if focus := case["focus"]:
            contexts[str(focus["word_index"])] = {name: focus[name] for name in ("words", "windows_s")}
            window = tuple(focus[name] * HOP / SAMPLE_RATE for name in ("start_frame", "stop_frame"))
            cache = {0.: baseline}
            for name, amount in commands[key].items():
                if amount not in cache:
                    vocode = signed_vocoder(engine.EN._hift_batch, window, 0., amount, mel_pitch=mel_pitch,
                                           shift_excitation=False, voiced_pitch_floor_hz=voiced_pitch_floor_hz,
                                           voicing_classifier=voicing_classifier, protect_stock_excitation=not args.voicing_mel_only,
                                           pitch_synchronous=args.pitch_synchronous)
                    cache[amount] = replay(vocode)
                arms[name] = cache[amount]
        files = {}
        for name, pcm in arms.items():
            if len(pcm) != len(baseline):
                raise ValueError(f"explicit signed pitch changed the output clock: {key}/{name}")
            wav = args.out / f"{key}-{name}.wav"
            _wav(wav, pcm)
            files[name] = {"file": wav.name, "waveform_sha256": digest(wav), "samples": source["samples"],
                           "applied_command_st": commands[key].get(name, 0.)}
        cases[key] = {**case, "style": "explicit_pitch", "contexts": contexts, "arms": files, "native_pcm_exact": True}
        print(f"progress {completed}/{len(selection)} {key} exact=True arms={len(arms)}", flush=True)
    scope = ("Original Talker held-script interpolation with explicit pitch amounts outside the fitted command grid."
             if args.review else dataset["scope"])
    counts = {name: {"qualifies": sum(case["cohort"] == name and bool(case["focus"]) for case in selection.values()),
                     "stock_only": sum(case["cohort"] == name and not case["focus"] for case in selection.values())}
              for name in dataset["counts"]}
    write_json(args.out / "renders.json", {"scope": scope, "source_sha256": digest(Path(__file__)),
                                          "voice_sha256": audit["conditioning"]["sha256"], "cases": cases,
                                          "directive_pitch_probe": {"registration_sha256": args.directives_sha256,
                                                                    "commands_st": desired, "counts": counts,
                                                                    "review_fit_sha256": args.review_sha256,
                                                                    "voicing_fit_sha256": args.voicing_sha256,
                                                                    "voiced_pitch_floor_hz": voiced_pitch_floor_hz,
                                                                    "voicing_mode": voicing_mode,
                                                                    "pitch_synchronous": args.pitch_synchronous,
                                                                    "protect_stock_excitation": bool(args.voicing and not args.voicing_mel_only),
                                                                    "mel_filter_sha256": mel_pitch.filter_sha256}})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    for name, callback in (("register", register), ("render", render)):
        sub = commands.add_parser(name)
        sub.set_defaults(command=callback)
        for path in ("trajectories", "stock", "out"):
            sub.add_argument(f"--{path}", type=Path, required=True)
        sub.add_argument("--trajectories-sha256", required=True)
        if name == "register":
            sub.add_argument("--clocks", type=Path, required=True)
            sub.add_argument("--clocks-sha256", required=True)
        else:
            for path in ("audit", "model", "upstream", "directives"):
                sub.add_argument(f"--{path}", type=Path, required=True)
            for option in ("audit-sha256", "directives-sha256", "gpu"):
                sub.add_argument(f"--{option}", required=True)
            sub.add_argument("--review", type=Path)
            sub.add_argument("--review-sha256")
            sub.add_argument("--voicing", type=Path)
            sub.add_argument("--voicing-sha256")
            sub.add_argument("--voicing-mel-only", action="store_true")
            sub.add_argument("--pitch-synchronous", action="store_true",
                             help="move only mel cepstral detail near periods of the ready stock pitch")
            sub.add_argument("--memory-mib", type=int, required=True)
    args = cli.parse_args()
    if args.command is render and bool(args.review) != bool(args.review_sha256):
        cli.error("held level review requires the fitted amount digest")
    if args.command is render and bool(args.voicing) != bool(args.voicing_sha256):
        cli.error("voiced-frame protection requires the fitted voicing digest")
    if args.command is render and args.voicing_mel_only and not args.voicing:
        cli.error("mel-only protection requires the fitted voicing gate")
    if args.command is render and args.pitch_synchronous and not args.voicing:
        cli.error("pitch-synchronous mel requires a fitted ready-frame voicing gate")
    args.command(args)
