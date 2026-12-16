"""Calibrate a causal residual through the native E2 and original-source HiFT path."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import accumulate
from pathlib import Path
import shutil

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_e2_packet_residual import load_residual
from fit_original_source_e2_residual import with_original_excitation
from fit_paired_whisper_mel import verified_file
from replay_e2_projection_source_exchange import read_pcm
from training_suite.training.sophon_voice.data import transcript_digest
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def held_inputs(args, arms):
    hold = read_pinned(args.held / "replay.json", args.held_sha256)
    panel = read_pinned(args.held / "panel.json", hold["panel_sha256"])
    registration = read_pinned(args.held / "registration.json", hold["registration_sha256"])
    calibration = args.held.parent / "calibration"
    decision = read_pinned(calibration / "selection.json", hold["selection_sha256"])
    render = read_pinned(calibration / "context/summary.json", decision["render_sha256"])
    selected = [arm for arm in arms if arm["id"] == decision["candidate"]]
    if (registration["panel_sha256"] != hold["panel_sha256"] or registration["shared_transcripts"] != 0
            or decision["split"] != "calibration" or decision["panel_sha256"] != args.panel_sha256
            or not decision["eligible"] or len(selected) != 1 or selected[0] not in render["residual_arms"]
            or render["fit_sha256"] != args.fit_sha256 or render["target_sha256"] != args.target_sha256
            or render["hift_excitation"] != "exact-stock"):
        raise ValueError("The held comparison requires passing calibration of the same stock-source checkpoint")
    if not panel or any(row["split"] != "held" for row in panel) or len({row["id"] for row in panel}) != len(panel):
        raise ValueError("Use the complete preregistered held panel")
    return {row["id"]: row for row in panel}, selected, hold


@torch.inference_mode()
def run(args):
    fit = read_pinned(args.fit / "fit.json", args.fit_sha256)
    panel = read_pinned(args.root / "panel.json", args.panel_sha256)
    target = read_pinned(args.root / "context/summary.json", args.target_sha256)
    catalog = read_pinned(args.targets / "summary.json", fit["targets_sha256"])
    split = read_pinned(args.fit / "split.json", fit["split_sha256"])
    data = catalog["rows"]
    trained = {item["id"] for item in data}
    if trained != set(split["fit_ids"]) | set(split["validation_ids"]):
        raise ValueError("The student must use the registered optimizer development split")
    cohort = {row["id"]: row for row in panel if row["split"] == "fit" and row["partition"] == "calibration"}
    if not cohort or trained.intersection(cohort) or target["panel_sha256"] != args.panel_sha256:
        raise ValueError("Calibration requires an independent registered script cohort")
    training_text = set()
    for archive, target_pin in catalog["archives"]:
        root = Path(archive)
        receipt = read_pinned(root / "context/summary.json", target_pin)
        registered = read_pinned(root / "panel.json", receipt["panel_sha256"])
        training_text.update(transcript_digest(item["text"]) for item in registered if item["id"] in trained)
    if training_text & {transcript_digest(item["text"]) for item in cohort.values()}:
        raise ValueError("Student sides cannot reuse the external calibration transcripts")
    arms = [{"id": f"original-source-{round(strength * 100)}", "model": "Causal E2 residual", "strength": strength}
            for strength in fit["strengths"]]
    capture_dir = args.root / "render"
    source_sha256, capture_sha256 = target["source_sha256"], target["capture_sha256"]
    split_name, panel_sha256 = "calibration", args.panel_sha256
    if args.held is not None:
        calibration_text = {transcript_digest(item["text"]) for item in cohort.values()}
        calibration_ids = cohort.keys()
        cohort, arms, hold = held_inputs(args, arms)
        hold_text = {transcript_digest(item["text"]) for item in cohort.values()}
        if (len(hold_text) != len(cohort) or hold_text & (training_text | calibration_text)
                or cohort.keys() & (trained | calibration_ids)):
            raise ValueError("Held speech must be distinct from all optimizer and calibration speech")
        capture_dir = args.held / "render"
        source_sha256, capture_sha256 = hold["source_sha256"], hold["capture_sha256"]
        split_name, panel_sha256 = "held", hold["panel_sha256"]
    identity = read_pinned(capture_dir / "source.json", source_sha256)
    if any(identity[key] != catalog[key] for key in ("voice_sha256", "upstream_commit")):
        raise ValueError("Evaluation changed the original Talker voice or native source")
    if args.held is not None and identity["panel_sha256"] != panel_sha256:
        raise ValueError("The native held capture must bind the exact reserved panel")
    capture = read_pinned(capture_dir / "summary.json", capture_sha256)
    cases = {row["id"]: row for row in capture["rows"] if row["id"] in cohort}
    if cases.keys() != cohort.keys() or not all(row["native_replay_exact"] for row in cases.values()):
        raise ValueError("Expected exact stock PCM from the entire independent cohort")
    engine, core = load_audited_engine(args, identity)
    model = load_residual(verified_file(args.fit, fit["model"]["file"], fit["model"]["sha256"])).to(engine.dev)
    args.out.mkdir(mode=0o700)
    audio = args.out / "audio"
    audio.mkdir()
    write_json(args.out / "ready.json", {"gpu": args.gpu, "clips": len(cases)})
    results = []
    for index, (name, row) in enumerate(cases.items(), 1):
        wav = capture_dir / f"{name}.wav"
        reference = read_pcm(wav, row["waveform_sha256"])
        frames = load_file(verified_file(capture_dir, f"{name}.safetensors", row["latent_sha256"]), device=engine.dev)["frames"]
        shutil.copyfile(wav, audio / f"{name}-stock.wav")
        controls = {}
        for label, strength in (("zero", 0.), *((arm["id"], arm["strength"]) for arm in arms)):
            lengths = []
            pitch_hash = sha256()

            def observe(_, __, pitch):
                pitch_hash.update(pitch.detach().float().contiguous().cpu().numpy().tobytes())

            hook = core.hift.f0_predictor.register_forward_hook(observe)
            try:
                pcm = replay_latents(core, engine, row["language"], frames, row["native_adapter_plans"],
                                     row["native_decoder_batches"],
                                     vocode=with_original_excitation(engine.EN._hift_batch, model, strength),
                                     emitted_samples=lengths)
            finally:
                hook.remove()
            native = (pitch_hash.hexdigest(), lengths)
            if len(pcm) != len(reference) or sum(lengths) * 2 != len(reference):
                raise ValueError(f"The student moved the original PCM clock for {name}")
            if label == "zero":
                if pcm != reference or pitch_hash.digest() == sha256().digest():
                    raise ValueError(f"The stock control must reproduce native PCM and observe pitch for {name}")
                controls["stock"] = native
            elif controls["stock"] != native:
                raise ValueError(f"The student changed the original pitch or join schedule for {name}")
            _wav(audio / f"{name}-{label}.wav", pcm)
            print(f"arm {label} complete {index}/{len(cases)} {name}", flush=True)
        pitch, lengths = controls["stock"]
        for label in ("stock", "zero", *(arm["id"] for arm in arms)):
            path = audio / f"{name}-{label}.wav"
            results.append({"id": path.stem, "script": name, "cue": cohort[name]["cue"], "arm": label,
                            "text": cohort[name]["text"], "file": str(path.relative_to(args.out)),
                            "waveform_sha256": digest(path), "samples": len(reference) // 2,
                            "vocoder_joins": list(accumulate(lengths))[:-1], "original_pitch_sha256": pitch})
    write_json(args.out / "summary.json", {"scope": "Causal native E2 residual with unchanged original HiFT pitch and PCM joins",
               "split": split_name, "hift_excitation": "exact-stock", "panel_sha256": panel_sha256,
               "fit_sha256": args.fit_sha256, "target_sha256": args.target_sha256, "capture_sha256": capture_sha256,
               "residual_arms": arms, "projection_bands": 80, "rows": results})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("fit", "root", "targets", "model", "audit", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fit-sha256", "target-sha256", "panel-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--held", type=Path)
    parser.add_argument("--held-sha256")
    args = parser.parse_args()
    if bool(args.held) != bool(args.held_sha256):
        parser.error("Supply both the held receipt directory and its replay manifest digest")
    run(args)
