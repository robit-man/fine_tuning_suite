"""Verify a folded E2 velocity projection through the original native decoder."""

from argparse import ArgumentParser
from itertools import accumulate
from pathlib import Path
import shutil
import wave

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from capture_strength_mels import observe_mel, replay_observed_mel
from e2_projection import PACKET_FRAMES, ProjectionCorrection
from fit_paired_whisper_mel import verified_file
from native_emitted_join_loss import emitted_joins
from native_hift_replay import pcm16_bytes, preserve_phase_windows, render_with_excitation
from training_suite.training.sophon_voice.data import transcript_digest
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def install_projection(projection, original_weight, original_bias, delta, strength):
    """Fold the experimental delta into the existing linear layer."""
    bands = delta["weight_delta"].shape[0]
    if not 0 < bands <= original_weight.shape[0] or delta["weight_delta"].shape[1] != original_weight.shape[1]:
        raise ValueError("The learned projection geometry differs from the original native E2 layer")
    projection.weight.copy_(original_weight)
    projection.bias.copy_(original_bias)
    if strength:
        projection.weight[:bands].add_(delta["weight_delta"], alpha=strength)
        projection.bias[:bands].add_(delta["bias_delta"], alpha=strength)


@torch.inference_mode()
def run(args):
    fit = read_pinned(args.fit / "fit.json", args.fit_sha256)
    excitation = "candidate" if args.candidate_excitation else "exact-stock"
    fit_excitation = fit.get("hift_excitation", "exact-stock")
    if fit_excitation == "candidate" and excitation != fit_excitation:
        raise ValueError("Score the native-source fit through its own HiFT excitation")
    panel = read_pinned(args.root / "panel.json", fit["panel_sha256"])
    registered_text = set(fit.get("registered_transcripts", ())) | {transcript_digest(row["text"]) for row in panel}
    target = read_pinned(args.root / "context/summary.json", fit["target_sha256"])
    model = fit["model"]
    edge_frames = model.get("edge_frames", 0)
    label = "Native E2 trailing-edge projection" if edge_frames else "Native E2 projection"
    arms = [{"id": f"projection-{round(ratio * 100)}", "model": label, "strength": ratio}
            for ratio in fit["strengths"]]
    if args.transfer_root is not None:
        if args.held_root is not None or excitation != "candidate" or fit_excitation != excitation:
            raise ValueError("Use an independent development archive and the fit's native-source route")
        split = "development-transfer"
        transfer = read_pinned(args.transfer_root / "context/summary.json", args.transfer_target_sha256)
        panel_pin = transfer["panel_sha256"]
        fresh = read_pinned(args.transfer_root / "panel.json", panel_pin)
        cohort = {row["id"]: row for row in fresh if row["split"] == "fit" and row["partition"] == "calibration"}
        if not cohort or {transcript_digest(row["text"]) for row in cohort.values()} & registered_text:
            raise ValueError("Keep the development transfer separate from the fit panel")
        selection = read_pinned(args.selection, args.selection_sha256)
        locked = read_pinned(args.calibration, selection["render_sha256"])
        if (selection["split"] != "calibration" or selection["panel_sha256"] != fit["panel_sha256"]
                or locked["fit_sha256"] != args.fit_sha256 or locked["hift_excitation"] != excitation):
            raise ValueError("Bind transfer to the same fit's original calibration receipt")
        arms = [arm for arm in arms if arm["id"] == args.transfer_arm and arm in locked["residual_arms"]]
        passed = {arm["id"] for arm in selection["arms"] if arm["eligible"]}
        if len(arms) != 1 or args.transfer_arm not in passed:
            raise ValueError("The registered transfer strength must have passed the original calibration")
        capture_dir = args.transfer_root / "render"
        capture_pin, source_pin = transfer["capture_sha256"], transfer["source_sha256"]
    elif args.held_root is None:
        split = "calibration"
        capture_dir = args.root / "render"
        capture_pin, source_pin = target["capture_sha256"], target["source_sha256"]
        panel_pin = fit["panel_sha256"]
        cohort = {row["id"]: row for row in panel if row["split"] == "fit" and row["partition"] == split}
        if not cohort or cohort.keys() != set(fit["calibration_ids"]):
            raise ValueError("Use the separately registered calibration scripts")
        if args.candidate_excitation and fit_excitation == "exact-stock":
            selection = read_pinned(args.selection, args.selection_sha256)
            locked = read_pinned(args.calibration, selection["render_sha256"])
            if (not selection["eligible"] or selection["split"] != "calibration"
                    or selection["panel_sha256"] != panel_pin or locked["fit_sha256"] != args.fit_sha256
                    or locked["hift_excitation"] != "exact-stock"):
                raise ValueError("The excitation diagnostic needs an exact locked calibration")
            arms = [arm for arm in arms if arm["id"] == selection["candidate"]]
            if len(arms) != 1 or arms[0] not in locked["residual_arms"]:
                raise ValueError("Change only the excitation path for the previously selected projection")
    else:
        if args.candidate_excitation and fit_excitation == "exact-stock":
            raise ValueError("Qualify candidate-driven excitation separately on calibration speech first")
        split = "held"
        capture_dir = args.held_root / "render"
        capture_pin, source_pin = args.held_capture_sha256, args.held_source_sha256
        panel_pin = args.held_panel_sha256
        held = read_pinned(args.held_root / "panel.json", panel_pin)
        cohort = {row["id"]: row for row in held if row["split"] == split}
        if not cohort or {transcript_digest(row["text"]) for row in cohort.values()} & registered_text:
            raise ValueError("Held scripts must be separate from the development panel")
        selection = read_pinned(args.selection, args.selection_sha256)
        calibration = read_pinned(args.calibration, selection["render_sha256"])
        if (not selection["eligible"] or calibration["split"] != selection["split"]
                or calibration["panel_sha256"] != selection["panel_sha256"]
                or calibration["fit_sha256"] != args.fit_sha256 or calibration["hift_excitation"] != excitation):
            raise ValueError("Held replay requires a passing, same-fit decision through the same excitation path")
        if args.held_transfer_panel is not None and selection["split"] == "development-transfer":
            transfer = read_pinned(args.held_transfer_panel, selection["panel_sha256"])
            if {row["text"].casefold() for row in cohort.values()} & {row["text"].casefold() for row in transfer}:
                raise ValueError("Keep confirmation scripts separate from the development transfer")
        elif selection["split"] != "calibration" or selection["panel_sha256"] != fit["panel_sha256"]:
            raise ValueError("Lock the original calibration panel or explicitly verify an independent development transfer")
        arms = [arm for arm in arms if arm["id"] == selection["candidate"]]
        if len(arms) != 1 or arms[0] not in calibration["residual_arms"]:
            raise ValueError("Held replay uses only the exact selected projection")
    identity = read_pinned(capture_dir / "source.json", source_pin)
    capture = read_pinned(capture_dir / "summary.json", capture_pin)
    if identity["panel_sha256"] != panel_pin:
        raise ValueError("The original capture panel changed")
    if split == "development-transfer":
        original = read_pinned(args.root / "render/source.json", target["source_sha256"])
        if (any(original[key] != identity[key] for key in ("voice_sha256", "audit_sha256", "upstream_commit"))
                or cohort.keys() - {row["id"] for row in capture["rows"]}
                or capture["replay_exact"] != len(capture["rows"])):
            raise ValueError("Development transfer needs exact stock capture with the same voice and native source")
    if split == "held" and (cohort.keys() != {row["id"] for row in capture["rows"]}
                            or capture["replay_exact"] != len(cohort)):
        raise ValueError("The exact capture must cover every held case")
    engine, core = load_audited_engine(args, identity)
    import e2v2_kvc as kvc
    import e2v2_stream as stream

    projection = core.dec.estimator.proj_out
    stock_weight, stock_bias = projection.weight.clone(), projection.bias.clone()
    delta = load_file(verified_file(args.fit, model["file"], model["sha256"]), device=engine.dev)
    if edge_frames and not {"edge_weight_delta", "edge_bias_delta"} <= delta.keys():
        raise ValueError("The registered position-conditioned projection is missing its trailing-edge tensors")
    args.out.mkdir(mode=0o700)
    audio = args.out / "audio"
    audio.mkdir()
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    examples = []
    for row in capture["rows"]:
        name = row["id"]
        if name not in cohort:
            continue
        original = capture_dir / f"{name}.wav"
        if row["tagged_text"] != cohort[name]["tagged"] or digest(original) != row["waveform_sha256"]:
            raise ValueError("The original registered speech changed")
        if digest(original.with_suffix(".safetensors")) != row["latent_sha256"]:
            raise ValueError("The original Talker frames changed")
        if edge_frames and engine.Render(core, row["language"]).v2.P <= PACKET_FRAMES:
            raise ValueError("Separate the conditioning prompt from the position-conditioned query geometry")
        with wave.open(str(original), "rb") as reader:
            expected = reader.readframes(reader.getnframes())
        windows = None
        if not args.candidate_excitation:
            schedule = []
            stock = torch.from_numpy(replay_observed_mel(engine, core, row, original, vocoder_batches=schedule))
            windows, _ = preserve_phase_windows(engine, core.hift, stock[None].to(engine.dev), schedule, expected)
        examples.append((row, original, windows, expected))
        shutil.copyfile(original, audio / f"{name}-stock.wav")

    rows = []
    join_schedules = {}
    settings = [("zero", 0.), *((arm["id"], arm["strength"]) for arm in arms)]
    for label, strength in settings:
        torch.cuda.synchronize()
        if edge_frames:
            core.dec.estimator.proj_out = (
                ProjectionCorrection(projection, delta, strength, edge_frames=edge_frames) if strength else projection
            )
        else:
            install_projection(projection, stock_weight, stock_bias, delta, strength)
        # The original conditioning prompt states and graph buffers belong to
        # the velocity projection that produced them. Start a clean arm.
        stream._PS.clear()
        kvc._PKV.clear()
        core.eb.G.clear()
        core.eb.pool = torch.cuda.graph_pool_handle()
        for index, (row, original, windows, expected) in enumerate(examples, 1):
            name = row["id"]
            frames = load_file(original.with_suffix(".safetensors"), device=engine.dev)["frames"]
            final_mel = []
            lengths = []
            rendered = replay_latents(core, engine, row["language"], frames, row["native_adapter_plans"],
                                     row["native_decoder_batches"],
                                     vocode=observe_mel(engine.EN._hift_batch, final_mel),
                                     emitted_samples=lengths)
            mel, = final_mel
            pcm = (rendered if args.candidate_excitation else
                   pcm16_bytes(render_with_excitation(core.hift, torch.from_numpy(mel)[None].to(engine.dev), windows)))
            if len(pcm) != len(expected) or (strength == 0. and (pcm != expected or rendered != expected)):
                raise ValueError("Native E2 replay changed the source duration or the exact zero")
            joins = list(accumulate(lengths))
            if not joins or joins.pop() * 2 != len(expected):
                raise ValueError("Native PCM join schedule did not account for the complete waveform")
            stock_joins = join_schedules.setdefault(name, joins)
            if joins != stock_joins or (windows is not None and joins != emitted_joins(windows, len(expected) // 2)):
                raise ValueError("Native E2 replay changed the original PCM joins")
            _wav(audio / f"{name}-{label}.wav", pcm)
            print(f"arm {label} complete {index}/{len(examples)}", flush=True)

    for row, _, _, expected in examples:
        name = row["id"]
        for label in ("stock", *(label for label, _ in settings)):
            path = audio / f"{name}-{label}.wav"
            rows.append({"id": path.stem, "script": name, "cue": cohort[name]["cue"], "arm": label,
                         "text": cohort[name]["text"], "file": str(path.relative_to(args.out)),
                         "waveform_sha256": digest(path), "samples": len(expected) // 2,
                         "vocoder_joins": join_schedules[name]})
    write_json(args.out / "summary.json", {
        "scope": "Native E2 estimator weight change through the original E2 packet schedule and HiFT",
        "split": split, "panel_sha256": panel_pin, "fit_sha256": args.fit_sha256,
        "source_sha256": source_pin, "capture_sha256": capture_pin,
        "hift_excitation": excitation,
        "projection_bands": model["mel_bands"],
        "edge_frames": edge_frames,
        "residual_arms": arms, "rows": rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "fit", "model", "audit", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("gpu", "fit-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    for name in ("held-root", "selection", "calibration"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--held-transfer-panel", type=Path)
    for name in ("held-capture-sha256", "held-source-sha256", "held-panel-sha256", "selection-sha256"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--candidate-excitation", action="store_true")
    parser.add_argument("--transfer-root", type=Path)
    parser.add_argument("--transfer-target-sha256")
    parser.add_argument("--transfer-arm")
    run(parser.parse_args())
