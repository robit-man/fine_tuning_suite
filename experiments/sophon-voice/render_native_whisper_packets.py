"""Replay newly generated original Talker frames with a causal whisper spectrum."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys
import wave

import numpy as np
from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from compare_expanded_whisper_spectrum import smooth_spectral_weights
from fit_native_whisper_spectrum import (
    OpeningContrast, OpeningContrastProfile, OpeningSpectrum, SpectralStreamState, WhisperVoicingGuard,
    apply_adapter, input_file,
)
from native_delivery_pitch import load_engine
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import SAMPLE_RATE, _wav, replay_latents
from whisper_phonation_gain import WhisperPhonationGain


def whisper_vocoder(native, weights, strength, plan, guard=None, opening=None, phonation=None, *, postprocess=None):
    """Transform each newly emitted mel frame once, before the original overlapping vocoder windows."""
    state = SpectralStreamState()
    transformed = None
    if isinstance(opening, OpeningContrastProfile):
        opening = opening.at_strength(strength)

    def vocode(hift, windows):
        nonlocal transformed
        render = windows[0][0]
        if any(window[0] is not render for window in windows):
            raise ValueError("Use a separate whisper state for each rendered utterance")
        original = render.mel_cum
        seen = 0 if transformed is None else transformed.shape[-1]
        if seen > original.shape[-1]:
            raise RuntimeError("The native mel prefix narrowed during incremental rendering")
        new = original[0, :, seen:].detach().float().cpu()
        block = apply_adapter(new, weights, plan["max_log_mel_delta"], plan["inactive_log_mel_margin"],
                              strength=strength, causal_floor=plan["activity_floor_log_mel"], state=state, guard=guard,
                              opening=opening, phonation=phonation)
        if postprocess is not None:
            block = postprocess(new, block)
        block = block.to(original.device, dtype=original.dtype).unsqueeze(0)
        transformed = block if transformed is None else torch.cat((transformed, block), dim=-1)
        render.mel_cum = transformed
        try:
            return native(hift, windows)
        finally:
            render.mel_cum = original

    return vocode


def load_whisper_profile(registration):
    """Load the pinned spectral profile and optional phonation and opening controls."""
    fit = input_file(registration["expanded_fit"])
    plan = input_file(registration["spectral_plan"])
    assets = Path(registration["expanded_fit"]["path"]).parent / "spectral-residual.npz"
    if fit["plan_sha256"] != registration["spectral_plan"]["sha256"] or digest(assets) != fit["weights_sha256"]:
        raise ValueError("Match the pinned whisper spectral profile")
    gain = fit.get("phonation_gain")
    phonation = WhisperPhonationGain.load(input_file(gain["readout"]), gain["maximum_change"]) if gain else None
    guard_source = registration.get("voicing_guard")
    guard = WhisperVoicingGuard(input_file(guard_source)) if guard_source is not None else None
    with np.load(assets, allow_pickle=False) as weights:
        smooth = smooth_spectral_weights({name: weights[name] for name in ("coef", "bias")}, plan["smoothing_mel_bins"])
        opening = None
        if "opening_contrast_profile" in fit:
            profile = fit["opening_contrast_profile"]
            opening = OpeningContrastProfile(fit["opening_fade_frames"], tuple(profile["strengths"]),
                                             tuple(tuple(amounts) for amounts in profile["amounts"]))
        elif "opening_contrast" in fit:
            opening = OpeningContrast(fit["opening_fade_frames"], tuple(fit["opening_contrast"]))
        elif "opening_fade_frames" in fit:
            endpoint = {name: weights[f"opening_{name}"] for name in ("coef", "bias")}
            if any(value.shape != smooth[name].shape or not np.isfinite(value).all()
                   for name, value in endpoint.items()):
                raise ValueError("The opening spectral weights must match the parent bands")
            opening = OpeningSpectrum(fit["opening_fade_frames"], smooth_spectral_weights(endpoint, plan["smoothing_mel_bins"]))
    return smooth, plan, guard, opening, phonation


def render(args, registration):
    stock = read_pinned(args.stock / "summary.json", args.stock_sha256)
    source = read_pinned(args.stock / "source.json", args.stock_source_sha256)
    audit = input_file(registration["native_audit"])
    if (source["panel_sha256"] != registration["panel_sha256"] or stock["completed"] != stock["replay_exact"]
            or source["voice_sha256"] != audit["conditioning"]["sha256"]
            or source["audit_sha256"] != registration["native_audit"]["sha256"]
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("Match the original native Talker, pinned voice and expanded whisper checkpoint")
    verify_speech_assets(args.model, audit)
    smooth, plan, guard, opening, phonation = load_whisper_profile(registration)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise ValueError("Use the exact broker-scoped GPU for scheduled native replay")
    memory_fraction = args.memory_mib * 1024 ** 2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < memory_fraction <= 1:
        raise ValueError("The CUDA allocation exceeds the scoped device")
    torch.cuda.set_per_process_memory_fraction(memory_fraction)
    torch.manual_seed(source["seed"])
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    rows, ctc, whisper = [], [], []
    cases = {row["id"]: row for row in registration["cases"]}
    if set(cases) != {row["id"] for row in stock["rows"]}:
        raise ValueError("Preserve all freshly generated panel scripts on replay")
    for index, take in enumerate(stock["rows"], 1):
        key = take["id"]
        stored = args.stock / f"{key}.safetensors"
        reference = args.stock / f"{key}.wav"
        if digest(stored) != take["latent_sha256"] or digest(reference) != take["waveform_sha256"]:
            raise ValueError(f"A frozen native input changed for {key}")
        frames = load_file(stored, device="cuda")["frames"]
        with wave.open(str(reference), "rb") as archived:
            original = archived.readframes(archived.getnframes())
        for arm, strength in registration["strengths"].items():
            handler = whisper_vocoder(engine.EN._hift_batch, smooth, strength, plan, guard, opening,
                                      phonation) if strength else None
            pcm = replay_latents(core, engine, take["language"], frames, take["native_adapter_plans"],
                                 take["native_decoder_batches"], vocode=handler)
            if len(pcm) != len(original) or (not strength and pcm != original):
                raise ValueError(f"The native sample clock or neutral PCM changed for {key}/{arm}")
            identifier = f"{key}-{arm}"
            audio = args.out / f"{identifier}.wav"
            _wav(audio, pcm)
            pin = digest(audio)
            text = take["tagged_text"]
            rows.append({"id": identifier, "case": key, "arm": arm, "text": text, "sha256": pin,
                         "file": audio.name, "samples": len(pcm) // 2, "source_audio_sha256": take["waveform_sha256"]})
            ctc.append({"parent": identifier, "speaker": "stock", "annotation": text, "review_stratum": arm,
                        "playback": {"file": audio.name, "sha256": pin}})
            whisper.append({"id": identifier, "text": text, "file": audio.name, "waveform_sha256": pin,
                            "samples": len(pcm) // 2, "language": take["language"], "max_arrival_gap_ms": None})
        print(f"{index}/{len(cases)} {key}", flush=True)
    write_json(args.out / "ctc.json", {"review": ctc})
    write_json(args.out / "whisper.json", {"cases": whisper})
    write_json(args.out / "capture.json", {"registration_sha256": args.registration_sha256,
                                          "stock_sha256": args.stock_sha256, "voice_sha256": source["voice_sha256"],
                                          "sample_rate_hz": SAMPLE_RATE, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "stock", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration-sha256", "stock-sha256", "stock-source-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    args = parser.parse_args()
    render(args, read_pinned(args.registration, args.registration_sha256))
