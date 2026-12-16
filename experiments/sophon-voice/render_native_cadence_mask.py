"""Apply the learned duration ratio on the original Talker mel packet clock."""

from argparse import ArgumentParser
from math import isfinite
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_fixed_effort_mels import load_fit
from fit_native_cadence_mask import classify
from native_delivery_pitch import load_engine
from search_native_effort import read_asset
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


HOP = 480
ARMS = ("stock", "zero", "50", "100", "150", "matched-uniform")


def warp(mel, weights, ratio, final, transitions=None):
    if (mel.ndim != 3 or mel.shape[0] != 1 or not mel.shape[-1] or weights.shape != (mel.shape[-1],)
            or not np.isfinite(weights).all() or np.any((weights < 0.) | (weights > 1.))
            or not isfinite(ratio) or not .65 <= ratio <= 1.5):
        raise ValueError("Expected a bounded compression or stretch of the native mono mel clock")
    widths = 1. + (ratio - 1.) * weights
    edges = np.r_[0., np.cumsum(widths)]
    if ratio == 1. or not weights.any():
        return mel, edges
    centers = (edges[:-1] + edges[1:]) * .5
    available = round(edges[-1]) if final else int(np.floor(centers[-1] + .5))
    positions = np.arange(available) + .5
    right = np.clip(np.searchsorted(centers, positions, side="left"), 0, len(centers) - 1)
    left = np.maximum(0, right - 1)
    difference = centers[right] - centers[left]
    weight = np.divide(positions - centers[left], difference, out=np.zeros_like(positions), where=difference > 0.)
    if transitions is not None:
        if transitions.shape != weights.shape or transitions.dtype != np.bool_ or transitions[0]:
            raise ValueError("Voicing transitions must label adjacent original mel frames")
        crossing = (left < right) & transitions[right]
        weight[crossing] = weight[crossing] >= .5
    locate = lambda index: torch.as_tensor(index, device=mel.device, dtype=torch.long)
    fraction = torch.as_tensor(weight.clip(0., 1.), device=mel.device, dtype=mel.dtype)
    transformed = torch.lerp(mel.index_select(-1, locate(left)), mel.index_select(-1, locate(right)), fraction)
    return transformed, edges


def transition_taper(weights, boundaries, recovery_frames):
    """Keep voicing transitions at native speed and recover without a timing step."""
    if not 1 <= recovery_frames <= 8 or weights.shape != boundaries.shape or boundaries.dtype != np.bool_:
        raise ValueError("Expected one causal voicing decision per frame and a bounded recovery")
    index = np.arange(len(weights))
    previous = np.maximum.accumulate(np.where(boundaries, index, -recovery_frames))
    phase = np.minimum((index - previous) / recovery_frames, 1.)
    return weights * (phase**2 * (3. - 2. * phase))


def timing_renderer(engine, profile, ratio, transition_profile=None, *, recovery_frames=0):
    """Use original E2 packets and account for overlap on the retimed output clock."""
    if recovery_frames and transition_profile is None:
        raise ValueError("Continuous transition recovery requires a voicing boundary profile")
    if ratio == 1.:
        return engine
    if transition_profile is not None:
        from fit_native_cadence_transitions import transition_mask

    class TimedRender(engine.Render):
        def __init__(self, *args):
            super().__init__(*args)
            self.source_mels = None

        def after_mel(self, mel, final):
            self.mel_cum = self.source_mels
            offset, final = super().after_mel(mel, final)
            self.source_mels = self.mel_cum
            source = None
            if profile is not None or transition_profile is not None:
                source = self.source_mels[0].detach().float().cpu().numpy().astype(np.float64)
            weights = np.ones(self.source_mels.shape[-1]) if profile is None else classify(source, profile)
            boundaries = transition_mask(source, transition_profile) if transition_profile is not None else None
            if recovery_frames:
                weights = transition_taper(weights, boundaries, recovery_frames)
                boundaries = None
            self.mel_cum, edges = warp(self.source_mels, weights, ratio, final, transitions=boundaries)
            mapped_offset = round(edges[offset])
            if ratio < 1.:
                previous_end = self.source_mels.shape[-1] - mel.shape[-1]
                # Retain the original HiFT context length in output-time frames.
                mapped_offset = min(mapped_offset, max(0, round(edges[previous_end]) - 40))
            return mapped_offset, final

    return SimpleNamespace(Render=TimedRender, EN=engine.EN, ad_batch=engine.ad_batch, e2b_all=engine.e2b_all)


def render(args):
    fitted = read_pinned(args.fit, args.fit_sha256)
    timing = read_pinned(args.timing, fitted["timing_sha256"])
    anchors = read_pinned(args.anchors / "mels/summary.json", fitted["mel_sha256"])
    plan, source, takes, _ = load_fit(args.parent, args.anchors / "fit-evidence.json", fitted["source_evidence_sha256"])
    if (not fitted["passed"] or not all(fold["passed"] for fold in fitted["folds"].values())
            or anchors["voice_sha256"] != source["voice_sha256"] or timing["registration_sha256"] != fitted["registration_sha256"]):
        raise ValueError("The native timing control needs protected fitting folds and their original mel clock")
    transition_profile = None
    if args.transition_fit is not None:
        transitions = read_pinned(args.transition_fit, args.transition_fit_sha256)
        if (transitions["passed"] is not True or transitions["mask_fit_sha256"] != args.fit_sha256
                or transitions["timing_fit_sha256"] != fitted["timing_sha256"] or transitions["voice_sha256"] != source["voice_sha256"]
                or transitions["cases"] != len(fitted["cases"])):
            raise ValueError("Use the passing transition fit on the same original voice and timings")
        transition_profile = transitions["profile"]
    audit = read_asset(plan["inputs"]["audit"])
    if (source["voice_sha256"] != audit["conditioning"]["sha256"]
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("Native timing replay requires the original Talker sources and conditioning voice")
    verify_speech_assets(args.model, audit)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or not args.gpu.startswith("GPU-") or torch.cuda.device_count() != 1:
        raise ValueError("Use exactly the brokered native timing GPU")
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("The native timing renderer needs a scoped memory cap")
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.set_num_threads(2)
    torch.manual_seed(source["seed"])
    os.environ.update(S220_EVTOK="1", S220_EVCAP_AT="20", S220_EVCAP_NEXT="20", S220_EVCAP_END="10",
                      S_SPGAIN="3", E2V2_OUT_GAIN="0.5")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)
    args.out.mkdir(mode=0o700)
    grouped = {row["id"]: row for row in anchors["rows"]}
    native_cases = {row["id"]: row for row in plan["cases"]}
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    rows = []
    for number, pair in enumerate(fitted["cases"], 1):
        case = native_cases[pair["id"]]
        key = pair["anchor"]
        take, mel_record = takes[key], grouped[key]
        path = args.parent / "plan/render" / f"{key}.safetensors"
        waveform = path.with_suffix(".wav")
        mel_path = args.anchors / "mels" / mel_record["mel"]
        if (case["stock"] != key or case["style"] != pair["style"] or case["actor"] != pair["actor"]
                or case["script_sha256"] != pair["script_sha256"] or take["latent_sha256"] != digest(path)
                or take["waveform_sha256"] != digest(waveform) or mel_record["waveform_sha256"] != take["waveform_sha256"]
                or mel_record["mel_sha256"] != digest(mel_path)):
            raise ValueError(f"A fixed-frame timing source changed for {pair['id']}")
        frames = load_file(path, device="cuda")["frames"]
        if list(frames.shape) != take["latent_shape"]:
            raise ValueError("Native frame shape changed")
        mel = np.load(mel_path, allow_pickle=False).astype(np.float64)
        weights = classify(mel, fitted["profile"])
        grades = timing["styles"][pair["style"]]["graded_duration_ratios"]
        matched_ratio = round(len(weights) + (grades["100"] - 1.) * weights.sum()) / len(weights)
        arms = {}
        for arm in ARMS:
            profile = None if arm == "matched-uniform" else fitted["profile"]
            ratio = matched_ratio if arm == "matched-uniform" else grades.get(arm, 1.)
            expected_frames = round(len(weights) * ratio if profile is None else len(weights) + (ratio - 1.) * weights.sum())
            name = args.out / f"{pair['id']}-{arm}.wav"
            if arm == "stock":
                os.link(waveform, name)
            else:
                native = timing_renderer(engine, profile, ratio, transition_profile)
                outputs = []
                for _ in range(2):
                    torch.manual_seed(plan["seeds"][key])
                    outputs.append(replay_latents(core, native, take["language"], frames, take["native_adapter_plans"],
                                                  take["native_decoder_batches"]))
                pcm, repeat = outputs
                if not pcm or pcm != repeat or len(pcm) != expected_frames * HOP * 2:
                    raise RuntimeError(f"Native cadence replay changed the expected sample clock or repeat bytes for {pair['id']}/{arm}")
                _wav(name, pcm)
            pin = digest(name)
            if arm in ("stock", "zero") and pin != take["waveform_sha256"]:
                raise RuntimeError(f"Zero strength changed original PCM on {pair['id']}")
            arms[arm] = {"file": name.name, "sha256": pin, "samples": expected_frames * HOP}
        if arms["100"]["samples"] != arms["matched-uniform"]["samples"]:
            raise RuntimeError("The nonlocal control must have the same output duration")
        rows.append({**pair, "text": take["tagged_text"], "language": take["language"],
                     "speech_mask_frames": int(np.count_nonzero(weights)), "arms": arms})
        print(f"Native cadence replay {number}/{len(fitted['cases'])} {pair['id']}", flush=True)
    write_json(args.out / "summary.json", {"scope": "Original packet-scheduled decoder on fitting speech",
                                           "mask_fit_sha256": args.fit_sha256, "timing_fit_sha256": fitted["timing_sha256"],
                                           **({"transition_fit_sha256": args.transition_fit_sha256} if transition_profile is not None else {}),
                                           "voice_sha256": source["voice_sha256"], "audit_sha256": source["audit_sha256"],
                                           "cases": len(rows), "rows": rows})


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("parent", "anchors", "fit", "timing", "out", "model", "upstream"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fit-sha256", required=True)
    parser.add_argument("--transition-fit", type=Path)
    parser.add_argument("--transition-fit-sha256")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    args = parser.parse_args()
    if bool(args.transition_fit) != bool(args.transition_fit_sha256):
        parser.error("The voicing transition fit and its SHA-256 must be supplied together")
    render(args)


if __name__ == "__main__":
    main()
