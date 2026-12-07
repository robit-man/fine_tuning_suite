"""Test whether aligned native speech targets survive the breath-to-word handoff."""

import argparse
import importlib
import os
from pathlib import Path
import sys

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_shared_talker import verify_capture_model
from replay_saved_talker_frames import prime_renderer, render
from stream_talker_lexical_handoff import LEXICAL_TOKENS
from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.latent_targets import _wav


def matched_frames(plain, cue, plain_clock, cue_clock, event_token):
    """Resample shared lexical cursor groups while keeping the event and tail frames."""
    ids = plain_clock["token_ids"]
    if cue_clock["token_ids"] != [event_token, *ids]:
        return None
    plain_cursor = torch.tensor(plain_clock["pre_step_cursors"], device=plain.device)
    cue_cursor = torch.tensor(cue_clock["pre_step_cursors"], device=cue.device)
    if len(plain_cursor) != len(plain) or len(cue_cursor) != len(cue):
        raise ValueError("stored lexical clock length differs from its captured frames")
    if not ((plain_cursor == 0).any() and (cue_cursor == 1).any()):
        return None
    mask = torch.zeros_like(cue_cursor, dtype=torch.bool)
    target = cue.clone()
    for token in range(min(len(ids) - 1, LEXICAL_TOKENS)):
        source = plain[plain_cursor == token]
        position = cue_cursor == token + 1
        count = int(position.sum())
        if not len(source) or not count:
            continue
        target[position] = F.interpolate(source.T[None], size=count, mode="linear", align_corners=False)[0].T
        mask |= position
    return (target, mask) if mask.any() else None


def registered_rows(args):
    panel = read_pinned(args.source / "pair-registration.json", args.registration_sha256)
    frozen = read_pinned(args.source / "capture/source.json", args.capture_source_sha256)
    archive = read_pinned(args.source / "capture/summary.json", args.capture_sha256)
    whisper = read_pinned(args.source / "whisper.json", args.whisper_sha256)
    ctc = read_pinned(args.source / "ctc/summary.json", args.ctc_sha256)
    expected = {row[key] for row in panel["rows"] for key in ("plain", "breath")}
    if (len(expected) != archive["planned"] or archive["replay_exact"] != len(expected)
            or frozen["panel_sha256"] != digest(args.source / "panel.json")
            or not frozen.get("text_memory")
            or frozen["audit_sha256"] != args.audit_sha256
            or whisper["catalog_sha256"] != digest(args.source / "whisper-catalog.json")
            or ctc["input_sha256"] != digest(args.source / "ctc-catalog.json")):
        raise ValueError("the matched native captures require their original clocks and recognizer inputs")
    by_capture = {row["id"]: row for row in archive["rows"]}
    by_whisper = {row["id"]: row for row in whisper["rows"]}
    by_ctc = {row["parent"]: row for row in ctc["rows"]}
    if not by_capture.keys() == by_whisper.keys() == by_ctc.keys() == expected:
        raise ValueError("the plain and cued recordings must all have independent recognizer receipts")
    positions = {}
    tick = 0
    for index, row in enumerate(archive["rows"]):
        key = row["id"]
        positions[key] = (tick, index)
        tick += row["latent_shape"][0] + 1
        if (not row["native_replay_exact"] or row["waveform_sha256"] != by_whisper[key]["input_sha256"]
                or row["waveform_sha256"] != by_ctc[key]["hash"]):
            raise ValueError(f"incorrect waveform or recognizer association for {key}")
    pairs = []
    for item in panel["rows"]:
        plain = by_capture[item["plain"]]
        cue = by_capture[item["breath"]]
        text = item["reference"]
        if plain["tagged_text"] != text or cue["tagged_text"] != "[breath] " + text:
            raise ValueError("parallel controls must differ only by the native opening cue")
        reference = words(text)
        wrow, crow = by_whisper[item["plain"]], by_ctc[item["plain"]]
        if words(wrow["reference"]) != reference or crow["expected_prefix"] != reference[:2]:
            raise ValueError("the ground truth differs from the recognizer catalogs")
        prefix = reference[:2]
        qualified = bool(prefix) and all(words(spoken)[:len(prefix)] == prefix
                                         for spoken in (wrow["transcript"], crow["decoded"]))
        pairs.append((item, plain, cue, qualified, positions[item["breath"]]))
    return pairs, frozen["seed"]


def read_frames(root, row):
    path = root / "capture" / f"{row['id']}.safetensors"
    if digest(path) != row["latent_sha256"]:
        raise ValueError(f"changed latent file for {row['id']}")
    values = load_file(path, device="cuda")["frames"].float()
    if list(values.shape) != row["latent_shape"] or not torch.isfinite(values).all():
        raise ValueError(f"invalid native frames for {row['id']}")
    return values


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("the lexical handoff replay requires one broker-scoped GPU")
    capacity = torch.cuda.get_device_properties(0).total_memory
    if not 0 < args.memory_mib * 1024**2 <= capacity:
        raise ValueError("invalid acoustic replay allocator cap")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / capacity)
    audit = read_pinned(args.audit, args.audit_sha256)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("the speech worker differs from its pinned source")
    verify_capture_model(args.model, audit, None)
    pairs, seed = registered_rows(args)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model.resolve()), S220_SLOTS="1", S220_NT="2", S220_AHEAD="0",
                      S220_KVC_WARM="0", S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0",
                      S220_HIFT_FOLD="1", S220_E2B_ALL="1", S220_RENDER_EVERY="2", E2V2_OUT_GAIN="0.5",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    args.out.mkdir(mode=0o700)
    with safe_open(args.model / "talker220/model.safetensors", framework="pt", device="cpu") as weights:
        flow = weights.get_slice("fm.U")
        if flow.get_shape() != [engine.S.D_V, engine.S.D_V]:
            raise ValueError("unexpected native flow basis shape")
        tail = flow[:, engine.S.FM_K:].cuda().float()
    torch.manual_seed(seed)
    core = prime_renderer(engine)
    (args.out / "ready").touch()
    rows = []
    try:
        for item, plain, cue, qualified, (tick, index) in pairs:
            key = item["id"]
            cue_frames = read_frames(args.source, cue)
            targets = None
            if qualified:
                targets = matched_frames(read_frames(args.source, plain), cue_frames, plain["text_alignment"],
                                         cue["text_alignment"], engine.S.P_ID)
            variants = {"stock": cue_frames}
            if targets is not None:
                teacher, mask = targets
                tail_delta = (teacher[mask] - cue_frames[mask]) @ tail @ tail.T
                reachable = cue_frames.clone()
                reachable[mask] += tail_delta
                variants.update({"plain-clock": teacher, "output-head-clock": reachable})
                target_path = args.out / f"{key}-targets.safetensors"
                save_file({"mask": mask.cpu(), "full": teacher.cpu(), "output_head": reachable.cpu()}, target_path)
            outputs = {}
            for arm, frames in variants.items():
                audio, windows, batches = render(engine, core, {"id": key, "language": "en"}, frames, tick, seed + index)
                path = args.out / f"{key}-{arm}.wav"
                _wav(path, audio)
                outputs[arm] = {"file": path.name, "sha256": digest(path), "samples": len(audio) // 2,
                                "adapter_plans": windows, "decoder_batches": batches}
            stock = outputs["stock"]
            if (stock["sha256"] != cue["waveform_sha256"] or stock["adapter_plans"] != cue["native_adapter_plans"]
                    or stock["decoder_batches"] != cue["native_decoder_batches"]):
                raise RuntimeError(f"unchanged native frames and schedule did not reproduce archived speech for {key}")
            row = {**item, "plain_prefix_verified": qualified, "mapped": targets is not None, "arms": outputs}
            if targets is not None:
                row.update(edited_frames=int(mask.sum()), target_file=target_path.name, target_sha256=digest(target_path))
            rows.append(row)
            print(key, item["split"], qualified, list(outputs), flush=True)
    finally:
        with core.cv:
            core.stop = True
            core.cv.notify_all()
        core.th.join(timeout=3)
    write_json(args.out / "manifest.json", {"scope": "Native matched text and frozen baked voice with two local frame targets.",
                                           "capture_sha256": args.capture_sha256,
                                           "registration_sha256": args.registration_sha256,
                                           "whisper_sha256": args.whisper_sha256, "ctc_sha256": args.ctc_sha256,
                                           "lexical_tokens": LEXICAL_TOKENS, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "audit", "upstream", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audit", "registration", "capture", "capture-source", "whisper", "ctc"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
