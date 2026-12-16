"""Record matched stock and projected E2 mels on the frozen optimizer speech."""

from argparse import ArgumentParser
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from capture_strength_mels import observe_mel
from e2_projection import ProjectionCorrection
from fit_e2_packet_waveform import records
from fit_paired_whisper_mel import verified_file
from replay_e2_packet_projection import install_projection
from training_suite.training.sophon_voice.data import transcript_digest
from training_suite.training.sophon_voice.latent_targets import replay_latents


@torch.inference_mode()
def run(args):
    fit = read_pinned(args.fit / "fit.json", args.fit_sha256)
    inventory = read_pinned(args.fit / "anchor-audit.json", fit["anchor_audit_sha256"])
    optimizer_ids = {row["id"] for rows in inventory["groups"].values() for row in rows}
    registered = set(fit["registered_transcripts"])
    cases = []
    voice = None
    for archive, target_pin in args.archive:
        archive = Path(archive).resolve()
        subset, target = records(archive, target_pin, ("optimize",))
        identity = read_pinned(archive / "render/source.json", target["source_sha256"])
        voice_key = ("voice_sha256", "upstream_commit", "audit_sha256")
        if voice is not None and any(identity[key] != voice[key] for key in voice_key):
            raise ValueError("All mel pairs must use the same verified Talker and voice")
        voice = identity
        capture = read_pinned(archive / "render/summary.json", target["capture_sha256"])
        latent_rows = {row["id"]: row for row in capture["rows"]}
        cases.extend((archive, row, panel, latent_rows[row["id"]]) for row, panel, _ in subset)
    texts = {transcript_digest(panel["text"]) for _, _, panel, _ in cases}
    if (not cases or len(cases) != len(optimizer_ids) or len(texts) != len(cases) or not texts <= registered
            or {row["id"] for _, row, _, _ in cases} != optimizer_ids or optimizer_ids.intersection(fit["calibration_ids"])):
        raise ValueError("Match the exact optimizer cohort and exclude every calibration script")

    engine, core = load_audited_engine(args, voice)
    model = fit["model"]
    delta = load_file(verified_file(args.fit, model["file"], model["sha256"]), device=engine.dev)
    layer = core.dec.estimator.proj_out
    if model.get("edge_frames", 0):
        core.dec.estimator.proj_out = ProjectionCorrection(layer, delta, 1., edge_frames=model["edge_frames"])
    else:
        install_projection(layer, layer.weight.clone(), layer.bias.clone(), delta, 1.)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "clips": len(cases)})

    rows = []
    for index, (archive, row, panel, native) in enumerate(cases, 1):
        name = row["id"]
        baseline = load_file(verified_file(archive / "context", row["file"], row["sha256"]))["stock"]
        waveform = verified_file(archive / "render", f"{name}.wav", native["waveform_sha256"])
        if row["waveform_sha256"] != native["waveform_sha256"] or panel["tagged"] != native["tagged_text"]:
            raise ValueError(f"The original captured PCM and conditioning row disagree for {name}")
        latent_path = verified_file(waveform.parent, waveform.with_suffix(".safetensors").name, native["latent_sha256"])
        frames = load_file(latent_path, device=engine.dev)["frames"]
        mels, schedule = [], []
        rendered = replay_latents(core, engine, native["language"], frames, native["native_adapter_plans"],
                                 native["native_decoder_batches"],
                                 vocode=observe_mel(engine.EN._hift_batch, mels, vocoder_batches=schedule))
        (projected,) = [torch.from_numpy(mel) for mel in mels]
        if (baseline.shape != projected.shape or len(rendered) != 2 * native["replay_samples"]
                or schedule != row["schedule"] or not torch.isfinite(projected).all()):
            raise ValueError(f"The learned E2 trajectory changed the original schedule for {name}")
        path = args.out / f"{name}.safetensors"
        save_file({"stock": baseline.contiguous(), "projected": projected.contiguous()}, path)
        rows.append({"id": name, "archive": str(archive), "cue": panel["cue"], "frames": row["frames"],
                     "waveform_sha256": native["waveform_sha256"], "latent_sha256": native["latent_sha256"],
                     "stock_features_sha256": row["sha256"], "file": path.name, "sha256": digest(path)})
        print(f"complete {index}/{len(cases)} {name}", flush=True)
    write_json(args.out / "summary.json", {
        "scope": "Complete original-clock E2 feature pairs on the registered optimizer speech",
        "fit_sha256": args.fit_sha256, "archives": args.archive, "voice_sha256": voice["voice_sha256"],
        "upstream_commit": voice["upstream_commit"], "strength": 1., "rows": rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("fit", "model", "audit", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fit-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--archive", action="append", nargs=2, required=True, metavar=("PATH", "TARGET_SHA256"))
    run(parser.parse_args())
