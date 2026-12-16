"""Vary E2 and HiFT scheduling independently on the same native fitting speech."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json


E2_PACKET_FRAMES = 16
E2_SHIFT_FRAMES = 8
HIFT_SHIFT_FRAMES = 4


def defer_hift(schedule, total, frames=HIFT_SHIFT_FRAMES):
    """Delay non-final prefixes without changing the available left context or final length."""
    if not 0 < frames < E2_PACKET_FRAMES:
        raise ValueError("Use a positive subpacket HiFT delay")
    result = []
    previous = 0
    for batch in schedule:
        prefix = batch[0]["prefix_frames"]
        if not previous < prefix <= total or any(window["prefix_frames"] != prefix for window in batch):
            raise ValueError("The native HiFT schedule must have increasing shared prefixes")
        delay = min(frames, total - prefix)
        result.append([{
            **window,
            "prefix_frames": prefix + delay,
            "start_frame": window["start_frame"] + delay if window["start_frame"] else 0,
        } for window in batch])
        previous = prefix
    if previous != total or not result[-1][-1]["final"]:
        raise ValueError("Require the original finalizing HiFT window")
    return result


def replay(args):
    import torch
    from safetensors.torch import load_file

    from capture_native_word_mels import load_audited_engine
    from fit_word_laugh_spectrum import HOP
    from native_hift_excitation import render
    from render_e2_packet_lookahead import low_band_residual
    from replay_e2_packet_edges import blend_packet_edges
    from training_suite.training.sophon_voice.latent_targets import _wav

    origins = read_pinned(args.origin / "context/summary.json", args.origin_sha256)
    targets = read_pinned(args.archive / "context/summary.json", origins["target_sha256"])
    panel = read_pinned(args.archive / "panel.json", origins["panel_sha256"])
    identity = read_pinned(args.archive / "render/source.json", origins["source_sha256"])
    original = read_pinned(args.archive / "render/summary.json", origins["capture_sha256"])
    if origins["origins"] != [0, E2_SHIFT_FRAMES] or origins["packet_frames"] != E2_PACKET_FRAMES:
        raise ValueError("Use the paired E2 solves with the registered two absolute origins")
    if targets["split"] != "fit" or original["replay_exact"] != original["completed"]:
        raise ValueError("Use only the frozen fitting archive with exact original PCM")
    cohort = {row["id"]: row for row in panel if row["split"] == "fit" and row["partition"] == "optimize"}
    if not cohort or cohort.keys() != {row["id"] for row in origins["rows"]}:
        raise ValueError("The phase intervention must cover the entire optimizer cohort")
    stocks = {row["id"]: row for row in targets["rows"]}
    voices = {row["id"]: row for row in original["rows"]}
    archived = {}
    strengths = {}
    if args.blend_strengths:
        if args.reference is None or args.reference_sha256 is None:
            raise ValueError("A blend sweep requires the exact prior phase replay")
        prior = read_pinned(args.reference / "summary.json", args.reference_sha256)
        if prior["origin_sha256"] != args.origin_sha256 or prior["panel_sha256"] != origins["panel_sha256"]:
            raise ValueError("Reuse stock from the matching phase replay")
        archived = {row["id"]: row["takes"]["stock"] for row in prior["rows"]}
        if archived.keys() != cohort.keys():
            raise ValueError("Retain every original fitting case in the strength sweep")
        strengths = {f"e2-edge-blend-{round(value * 100)}": value for value in args.blend_strengths}
        if not all(0. < value < 1. for value in strengths.values()) or len(strengths) != len(args.blend_strengths):
            raise ValueError("Use distinct interior strengths on the original blend")
    engine, core = load_audited_engine(args, identity)
    args.out.mkdir(mode=0o700)
    audio = args.out / "audio"
    audio.mkdir()
    write_json(args.out / "ready.json", {"cases": len(cohort), "gpu": args.gpu})
    rows = []
    for trace in origins["rows"]:
        key = trace["id"]
        row = stocks[key]
        registered = cohort[key]
        waveform = args.archive / "render" / f"{key}.wav"
        if (digest(waveform) != row["waveform_sha256"] or row["waveform_sha256"] != trace["waveform_sha256"]
                or registered["tagged"] != voices[key]["tagged_text"] or Path(key).name != key):
            raise ValueError(f"Unmatched stock audio or prompt for {key}")
        anchor_path = args.archive / "context" / row["file"]
        origins_path = args.origin / "context" / trace["file"]
        if digest(anchor_path) != row["sha256"] or digest(origins_path) != trace["sha256"]:
            raise ValueError(f"An original decoder feature archive changed for {key}")
        stock = load_file(anchor_path, device=engine.dev)["stock"][None]
        data = load_file(origins_path, device=engine.dev)
        if data["mel_8"].shape != stock[0].shape or data["mel_0"].shape != stock[0].shape:
            raise ValueError(f"E2 changed the number of output mel frames for {key}")
        shifted = stock + (data["mel_8"] - data["mel_0"])[None]
        corrected = low_band_residual(stock, blend_packet_edges(stock, shifted, 4), 8)
        if not torch.equal(stock[:, 8:], corrected[:, 8:]):
            raise ValueError("The E2 edge correction changed protected upper mel bands")
        steps = row["schedule"]
        control = np.zeros((stock.shape[-1], 2))
        takes = {}
        if archived:
            reference = archived[key]
            source = args.reference / reference["file"]
            if reference["sha256"] != row["waveform_sha256"] or digest(source) != reference["sha256"]:
                raise ValueError(f"Phase sweep changed the verified stock recording for {key}")
            (args.out / reference["file"]).hardlink_to(source)
            takes["stock"] = reference
            arms = {name: (torch.lerp(stock, corrected, value), steps, 0) for name, value in strengths.items()}
        else:
            delayed = defer_hift(steps, stock.shape[-1])
            arms = {
                "stock": (stock, steps, 0),
                "e2-shifted": (shifted, steps, E2_SHIFT_FRAMES),
                "hift-delayed": (stock, delayed, 0),
                "both-shifted": (shifted, delayed, E2_SHIFT_FRAMES),
                "e2-edge-blend": (corrected, steps, 0),
            }
        for arm, (mel, schedule, origin) in arms.items():
            pcm, joins = render(engine, core.hift, mel, schedule, control, strength=0.)
            if (pcm, joins) != render(engine, core.hift, mel, schedule, control, strength=0.):
                raise ValueError(f"The native phase intervention did not repeat for {key}-{arm}")
            if len(pcm) != 2 * HOP * stock.shape[-1]:
                raise ValueError(f"The E2 or HiFT change altered the PCM duration for {key}-{arm}")
            path = audio / f"{key}-{arm}.wav"
            _wav(path, pcm)
            checksum = digest(path)
            if arm == "stock" and checksum != row["waveform_sha256"]:
                raise ValueError(f"The stock arm did not reproduce archived PCM for {key}")
            takes[arm] = {"file": str(path.relative_to(args.out)), "sha256": checksum,
                          "e2_origin_samples": origin * HOP, "hift_joins": joins}
        fixed_clock = strengths.keys() if strengths else ("e2-shifted", "e2-edge-blend")
        if (any(takes["stock"]["hift_joins"] != takes[arm]["hift_joins"] for arm in fixed_clock)
                or (not strengths and takes["hift-delayed"]["hift_joins"] != takes["both-shifted"]["hift_joins"])):
            raise ValueError("The E2-origin intervention changed the HiFT emit clock")
        rows.append({"id": key, "cue": registered["cue"], "text": registered["text"],
                     "samples": stock.shape[-1] * HOP, "takes": takes})
        print(f"replay {len(rows)}/{len(cohort)} {key}", flush=True)
    write_json(args.out / "summary.json", {
        "scope": "Original fitting PCM in a paired E2-origin and HiFT-prefix intervention",
        "e2_packet_frames": E2_PACKET_FRAMES, "e2_shift_frames": E2_SHIFT_FRAMES,
        "hift_delay_frames": HIFT_SHIFT_FRAMES, "origin_sha256": args.origin_sha256,
        "panel_sha256": origins["panel_sha256"], "capture_sha256": origins["capture_sha256"],
        "blend_strengths": strengths, "reference_sha256": args.reference_sha256, "rows": rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("archive", "origin", "model", "audit", "upstream", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("gpu", "origin-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--blend-strengths", nargs="+", type=float)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reference-sha256")
    replay(parser.parse_args())
