"""Probe a frozen human lexical-onset readout on the original Talker's generated speech."""

import argparse
from collections import Counter
from pathlib import Path
import os
import wave

import numpy as np
from safetensors.torch import load_file
import torch
from torchaudio.functional import resample

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_causal_opening_alignment import FRAME_S, OnsetReadout, scores


def read_audio(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (24000, 1, 2):
            raise ValueError(f"expected 24 kHz PCM16 native Talker output: {path}")
        data = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32)
    return torch.from_numpy(data).cuda()[None] / 32768


@torch.inference_mode()
def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("generated-audio evaluation requires the exact leased device")
    total = torch.cuda.get_device_properties(0).total_memory
    if not 0 < args.memory_mib * 1024 ** 2 <= total:
        raise ValueError("the CUDA budget must fit the leased device")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024 ** 2 / total)
    from vllm_omni.model_executor.models.cosyvoice3.utils import mel_spectrogram
    import inspect

    if digest(Path(inspect.getsourcefile(mel_spectrogram))) != args.mel_sha256:
        raise ValueError("the native E2 mel source changed")
    fit = read_pinned(args.fit, args.fit_sha256)
    info = fit["results"]["full-mels"]
    weights = args.fit.parent / "full-mels.safetensors"
    if digest(weights) != info["weight_sha256"] or info["threshold"] is None:
        raise ValueError("expected a sealed development-calibrated full-mel readout")
    state = load_file(weights, device="cuda")
    center, scale = state.pop("mel_center"), state.pop("mel_scale")
    model = OnsetReadout(80).cuda().eval()
    model.load_state_dict(state)
    manifest = read_pinned(args.audio / "manifest.json", args.audio_sha256)
    whisper = read_pinned(args.whisper, args.whisper_sha256)
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    if whisper["catalog_sha256"] != digest(args.audio / "whisper-catalog.json") or (
            ctc["input_sha256"] != digest(args.audio / "ctc-catalog.json")):
        raise ValueError("the lexical scores do not match the waveform register")
    w = {row["id"]: row for row in whisper["rows"]}
    c = {row["parent"]: row for row in ctc["rows"]}
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    rows = []
    for item in manifest["rows"]:
        case = item["id"]
        wrow, crow = w[f"{case}-stock"], c[f"{case}-stock"]
        path = args.audio / item["arms"]["stock"]["file"]
        if not digest(path) == wrow["input_sha256"] == crow["hash"] == item["arms"]["stock"]["sha256"]:
            raise ValueError(f"generated audio differs from both recognizer receipts for {case}")
        raw = resample(resample(read_audio(path), 24000, 16000), 16000, 24000)
        mel = mel_spectrogram(raw, n_fft=1920, num_mels=80, sampling_rate=24000, hop_size=480,
                              win_size=1920, fmin=0, fmax=None, center=False).transpose(1, 2)
        posterior = model((mel - center) / scale).sigmoid()[0]
        hits = torch.nonzero(posterior >= info["threshold"])
        estimate = (int(hits[0]) + .5) * FRAME_S if hits.numel() else None
        prefix = words(item["reference"])[:2]
        wtext, ctext = words(wrow["transcript"]), words(crow["decoded"])
        wstart, cstart = None, None
        if wtext[:len(prefix)] == prefix and wrow["words"]:
            wstart = wrow["words"][0]["start_s"]
        if (ctext[:len(prefix)] == prefix and crow["word_spans"]
                and crow["word_spans"][0]["posterior_mean"] >= .7):
            cstart = crow["word_spans"][0]["start_s"]
        clocks_agree = wstart is not None and cstart is not None and abs(wstart - cstart) <= .12
        reference = (wstart + cstart) / 2 if clocks_agree else None
        rows.append({"case": case, "role": item["role"], "reference": item["reference"],
                     "first_trigger_s": estimate, "whisper_prefix_s": wstart, "ctc_prefix_s": cstart,
                     "agreed_recognizer_center_s": reference,
                     "first_word_unrecovered_by_both": prefix[0] not in wtext and prefix[0] not in ctext,
                     "error_s": estimate - reference if estimate is not None and reference is not None else None})
    reports = {}
    for cohort in ("all", "breath", "plain"):
        subset = [row for row in rows if cohort == "all" or row["role"] == cohort]
        missing = [row for row in subset if row["first_word_unrecovered_by_both"]]
        reports[cohort] = {"clips": len(subset), "triggers": sum(row["first_trigger_s"] is not None for row in subset),
                           "missing_word_clips": len(missing),
                           "triggers_on_missing_word_clips": sum(row["first_trigger_s"] is not None for row in missing),
                           "dual_recognizer_agreement": scores([row["error_s"] for row in subset
                                                                if row["agreed_recognizer_center_s"] is not None])}
    write_json(args.out / "transfer.json", {
        "scope": "Frozen onset readout on generated stock Talker outputs. Timing references use recognizer agreement.",
        "weights_sha256": info["weight_sha256"], "mel_sha256": args.mel_sha256,
        "frozen_threshold": info["threshold"], "counts_by_role": Counter(row["role"] for row in rows),
        "cohorts": reports, "rows": rows,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "audio", "whisper", "ctc", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("fit-sha256", "audio-sha256", "whisper-sha256", "ctc-sha256", "mel-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
