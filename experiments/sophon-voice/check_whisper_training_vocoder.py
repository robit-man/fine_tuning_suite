"""Compare whole-utterance CPU HiFT and native stock on fitted-speech mels."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import numpy as np
import torch

from audit_opening_breath import digest, read_pinned, write_json
from compare_expanded_whisper_spectrum import smooth_spectral_weights
from compare_native_vocoder_energy import load_model
from compare_whisper_guard_history import load_bank
from fit_native_whisper_spectrum import SpectralStreamState, WhisperVoicingGuard, apply_adapter, input_file
from probe_native_whisper_excitation import active_voicing, read_audio, render_original


def compare(args):
    registry = read_pinned(args.registration, args.registration_sha256)
    replay = read_pinned(args.replay, args.replay_sha256)
    spectral = input_file(replay["spectral_plan"])
    audit = input_file(spectral["native_audit"])
    vocoder = input_file(spectral["vocoder"])
    fitted = input_file(replay["voicing_guard"])
    guard = WhisperVoicingGuard(fitted)
    previous = input_file(replay["expanded_fit"])
    assets = Path(replay["expanded_fit"]["path"]).with_name("spectral-residual.npz")
    if digest(assets) != previous["weights_sha256"] or previous["plan_sha256"] != replay["spectral_plan"]["sha256"]:
        raise ValueError("Use the registered trained residual and original spectral plan")
    with np.load(assets, allow_pickle=False) as matrices:
        weights = smooth_spectral_weights(dict(matrices), spectral["smoothing_mel_bins"])
    torch.set_num_threads(2)
    model, source = load_model(Path(vocoder["upstream"]), audit, Path(vocoder["weights"]), vocoder["phase_seed"])
    strengths = sorted(set(replay["strengths"].values()))
    if len(strengths) != 3 or strengths[0] != 0:
        raise ValueError("Use the same neutral and two directed levels")
    reference, measurements = None, []
    for bank in registry["conditioning_banks"]:
        name = bank["name"]
        expected = {"voice_sha256": bank["voice_sha256"], "stock_sha256": bank["stock"]["sha256"],
                    "mels_sha256": bank["mels"]["sha256"]}
        if fitted["conditioning_voices"].get(name) != expected:
            raise ValueError("The proxy must use the exact fitting banks of the registered history guard")
        reference, stock, mels, recordings = load_bank(bank, registry, reference)
        # Use the two first transcript digests in the registration's sorted order.
        chosen = set(sorted(reference, key=lambda row: row[2])[:2])
        for script, (take, mel) in zip(reference, recordings, strict=True):
            if script not in chosen:
                continue
            path = mels.parent / mel["file"]
            if (digest(path) != mel["sha256"] or mel["id"] != take["id"]
                    or mel["waveform_sha256"] != take["waveform_sha256"]):
                raise ValueError(f"Mismatched native frames for {name}/{take['id']}")
            matrix = torch.from_numpy(np.load(path, allow_pickle=False))
            stock_pcm = read_audio(stock.parent / f"{take['id']}.wav", take["waveform_sha256"])
            estimates = []
            with torch.inference_mode():
                for strength in strengths:
                    adjusted = apply_adapter(matrix, weights, spectral["max_log_mel_delta"],
                                             spectral["inactive_log_mel_margin"], strength=strength,
                                             causal_floor=spectral["activity_floor_log_mel"],
                                             state=SpectralStreamState(), guard=guard)
                    generated = render_original(model, source, adjusted, vocoder["phase_seed"]).numpy()
                    if generated.shape != stock_pcm.shape:
                        raise ValueError("CPU and native recordings do not have the same sample clock")
                    estimates.append(active_voicing(generated))
            archived = active_voicing(stock_pcm)
            difference = estimates[0]["active_fraction_voiced"] - archived["active_fraction_voiced"]
            voiced = [item["active_fraction_voiced"] for item in estimates]
            ordered = voiced[0] > voiced[1] > voiced[2]
            measurements.append({"voice": name, "id": take["id"], "text_sha256": script[2],
                                 "stock_waveform_sha256": take["waveform_sha256"], "mel_sha256": mel["sha256"],
                                 "samples": len(stock_pcm), "scheduled_stock": archived, "proxy": estimates,
                                 "proxy_minus_stock_voicing": difference, "proxy_strength_ordered": ordered})
            print(f"Completed {len(measurements)} original CPU vocoder proxy cases", flush=True)
    if len(measurements) != 2 * len(registry["conditioning_banks"]):
        raise ValueError("The preflight must cover both fitting scripts in every registered voice")
    write_json(args.out, {
        "scope": "Original whole-utterance HiFT on CPU using archived fitting mels. Native scheduled WAVs measure the stock comparison.",
        "registration_sha256": args.registration_sha256, "replay_sha256": args.replay_sha256, "strengths": strengths,
        "median_absolute_stock_voicing_error": median(abs(row["proxy_minus_stock_voicing"]) for row in measurements),
        "ordered_proxy_cases": sum(row["proxy_strength_ordered"] for row in measurements),
        "cases": measurements,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("registration", "replay", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration", "replay"):
        cli.add_argument(f"--{name}-sha256", required=True)
    compare(cli.parse_args())
