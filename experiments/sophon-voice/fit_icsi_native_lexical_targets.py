"""Compare uniform and first-word-weighted native latent fits on paired ICSI speech."""

import argparse
import importlib
import os
from pathlib import Path
import shutil
import sys

from safetensors.torch import load_file, save
import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from fit_shared_talker import verify_capture_model
from fit_talker_code_targets import emit, fit
from prepare_talker_codec_alignment import minimum_talker_frames
from replay_saved_talker_frames import prime_renderer, render
from training_suite.training.sophon_voice.analysis_encoder import _atomic, native_scale
from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.decoder_alignment import _load_adapter
from training_suite.training.sophon_voice.latent_targets import _wav


FIT_ARMS = ("duration-seed", "uniform", "first-word-weighted")


def codec_metrics(adapter, frames, labels, first_word):
    with torch.no_grad():
        logits = emit(adapter, frames, len(labels))[0]
        nll = F.cross_entropy(logits, labels, reduction="none")
        exact = logits.argmax(dim=-1) == labels
        return {"codes": len(labels), "code_exact": int(exact.sum()),
                "first_word_codes": int(first_word.sum()), "first_word_code_exact": int(exact[first_word].sum()),
                "mean_nll": float(nll.mean()), "first_word_nll": float(nll[first_word].mean())}


def load_selection(args):
    selection = read_pinned(args.selection, args.selection_sha256)
    source = read_pinned(args.native / "source.json", args.native_source_sha256)
    capture = read_pinned(args.native / "summary.json", args.native_summary_sha256)
    if (source["audit_sha256"] != args.audit_sha256 or source["panel_sha256"] != selection["panel_sha256"]
            or source["voice_sha256"] != args.audit_data["conditioning"]["sha256"]
            or not capture["planned"] == capture["completed"] == capture["replay_exact"] == len(selection["cases"])):
        raise ValueError("the paired native archive does not match the registered human panel")
    if [row["id"] for row in capture["rows"]] != [row["id"] for row in selection["cases"]]:
        raise ValueError("registered and captured excerpts have different order")
    if any(row["tagged_text"] != case["native_text"] or row["language"] != "en"
           for row, case in zip(capture["rows"], selection["cases"], strict=True)):
        raise ValueError("the frozen Talker did not receive the words and cue from the registered target")
    return selection["cases"], capture["rows"]


def fit_target(args, cases, native_rows):
    audit = args.audit_data
    _, scale = native_scale(args.model / "talker220/model.safetensors", audit)
    scale = scale.cuda()
    adapter = _load_adapter(args.upstream, args.model / "e2/config.json",
                            args.model / "e2/model.safetensors", audit, torch.device("cuda"))
    output = args.out
    output.mkdir(exist_ok=args.resume, mode=0o700)
    contract = {"selection_sha256": args.selection_sha256, "native_summary_sha256": args.native_summary_sha256,
                "native_source_sha256": args.native_source_sha256, "audit_sha256": args.audit_sha256,
                "optimizer_sha256": digest(Path(__file__).with_name("fit_talker_code_targets.py")),
                "script_sha256": digest(Path(__file__)), "steps": args.steps, "rate": args.rate,
                "first_word_weight": args.first_word_weight}
    pinned = output / "contract.json"
    if args.resume:
        if read_pinned(pinned, digest(pinned)) != contract:
            raise ValueError("target fit resume requires the original immutable inputs and settings")
    else:
        write_json(pinned, contract)
    (output / "ready").touch()
    rows = []
    for case, captured in zip(cases, native_rows, strict=True):
        key = case["id"]
        receipt = output / f"{key}.json"
        if receipt.is_file():
            previous = read_pinned(receipt, digest(receipt))
            if any(digest(output / row["file"]) != row["sha256"] for row in previous["arms"].values()):
                raise ValueError(f"completed training target changed for {key}")
            rows.append(previous)
            continue
        path = args.native / f"{key}.safetensors"
        human = args.codec / case["codec_file"]
        if digest(path) != captured["latent_sha256"] or digest(human) != case["codec_file_sha256"]:
            raise ValueError(f"native or human targets changed for {key}")
        original = load_file(path, device="cuda")["frames"].float()
        labels = load_file(human, device="cuda")["speech_token"].flatten().long()
        size = minimum_talker_frames(len(labels))
        anchor = F.interpolate(original.T[None], size=size, mode="linear", align_corners=True)[0].T.contiguous()
        first_word = torch.zeros_like(labels, dtype=torch.bool)
        first_word[case["first_word_code_indices"]] = True
        if not first_word.any() or labels.min() < 0 or labels.max() >= adapter.emb.num_embeddings:
            raise ValueError(f"missing first-word or invalid native codec targets for {key}")
        weights = torch.ones_like(labels, dtype=torch.float32)
        weights[first_word] = args.first_word_weight
        comparisons = {}
        for arm in FIT_ARMS:
            target = anchor if arm == "duration-seed" else fit(
                adapter, anchor, scale, labels, None, args.steps, args.rate, 0.,
                code_weights=weights if arm == "first-word-weighted" else None,
            )
            file = output / f"{key}-{arm}.safetensors"
            stats = codec_metrics(adapter, target, labels, first_word)
            _atomic(file, lambda stream: stream.write(save({"frames": target.cpu().contiguous()})))
            comparisons[arm] = {"file": file.name, "sha256": digest(file), "frames": len(target), **stats}
        result = {"id": key, "split": case["split"], "role": case["role"], "arms": comparisons}
        write_json(receipt, result)
        rows.append(result)
        print(key, {name: (arm["first_word_code_exact"], arm["code_exact"])
                    for name, arm in comparisons.items()}, flush=True)
    write_json(output / "summary.json", {
        **contract, "scope": "Per-clip inverse target fitting with known human codes and the original frozen adapter.",
        "rows": rows,
    })


def render_target(args, cases, native_rows):
    targets = read_pinned(args.fit / "summary.json", args.fit_summary_sha256)
    if targets["selection_sha256"] != args.selection_sha256 or targets["native_summary_sha256"] != args.native_summary_sha256:
        raise ValueError("the original target fit uses another paired capture")
    os.environ.update(SOPHON_MODEL_DIR=str(args.model.resolve()), S220_SLOTS="1", S220_NT="2", S220_AHEAD="0",
                      S220_KVC_WARM="0", S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0",
                      S220_HIFT_FOLD="1", S220_E2B_ALL="1", S220_RENDER_EVERY="2", E2V2_OUT_GAIN="0.5",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    torch.manual_seed(args.seed)
    args.out.mkdir(mode=0o700)
    core = prime_renderer(engine)
    (args.out / "ready").touch()
    rows = []
    try:
        for index, (case, native, target) in enumerate(zip(cases, native_rows, targets["rows"], strict=True)):
            key = case["id"]
            if key != target["id"]:
                raise ValueError("fit receipt order differs from its output panel")
            baseline = args.native / f"{key}.wav"
            original = args.out / f"{key}-stock.wav"
            if digest(baseline) != native["waveform_sha256"]:
                raise ValueError(f"original Talker waveform changed for {key}")
            shutil.copyfile(baseline, original)
            comparisons = {"stock": {"file": original.name, "sha256": digest(original),
                                     "samples": native["replay_samples"]}}
            for arm, item in target["arms"].items():
                source = args.fit / item["file"]
                if digest(source) != item["sha256"]:
                    raise ValueError(f"fitted target bytes changed in {key}/{arm}")
                frames = load_file(source, device="cuda")["frames"]
                if len(frames) != item["frames"]:
                    raise ValueError(f"fitted target clock changed in {key}/{arm}")
                pcm, adapter, decoder = render(engine, core, {"id": key, "language": "en"}, frames, index,
                                                args.seed + index)
                wav = args.out / f"{key}-{arm}.wav"
                _wav(wav, pcm)
                comparisons[arm] = {"file": wav.name, "sha256": digest(wav), "samples": len(pcm) // 2,
                                    "adapter_plans": adapter, "decoder_batches": decoder}
            knobs = [(row["adapter_plans"], row["decoder_batches"], row["samples"])
                     for name, row in comparisons.items() if name != "stock"]
            if any(entry != knobs[0] for entry in knobs[1:]):
                raise ValueError(f"acoustic schedule changed between equal-frame fits for {key}")
            rows.append({"id": key, "split": case["split"], "reference": case["reference"], "role": case["role"],
                         "arms": comparisons})
            print(key, "rendered", flush=True)
    finally:
        with core.cv:
            core.stop = True
            core.cv.notify_all()
        core.th.join(timeout=3)
    write_json(args.out / "manifest.json", {"rows": rows, "fit_summary_sha256": args.fit_summary_sha256})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "render"))
    for name in ("selection", "audit", "model", "upstream", "native", "codec", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("selection", "audit", "native-summary", "native-source"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--fit-summary-sha256")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--rate", type=float, default=.055)
    parser.add_argument("--first-word-weight", type=float, default=4.)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.phase == "render" and (args.fit is None or not args.fit_summary_sha256 or args.resume):
        parser.error("render requires a sealed inverse fit and fresh output")
    if args.steps < 1 or not 0 < args.rate <= .2 or not 1 < args.first_word_weight <= 16:
        parser.error("invalid inverse-fit objective")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("the experiment requires exactly its broker-scoped device")
    if not 0 < args.memory_mib * 1024 ** 2 <= torch.cuda.get_device_properties(0).total_memory:
        raise ValueError("the CUDA memory limit must fit the leased device")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024 ** 2 / torch.cuda.get_device_properties(0).total_memory)
    args.audit_data = read_pinned(args.audit, args.audit_sha256)
    if _verified_sources(args.upstream, args.audit_data["source_revision"]) != args.audit_data["upstream_sources"]:
        raise ValueError("native source does not match its published audit")
    verify_capture_model(args.model, args.audit_data, None)
    cases, native_rows = load_selection(args)
    if args.phase == "fit":
        fit_target(args, cases, native_rows)
    else:
        render_target(args, cases, native_rows)


if __name__ == "__main__":
    main()
