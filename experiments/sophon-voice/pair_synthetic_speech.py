"""Pair original Talker audio with synthetic training texts while preserving separate clocks."""

import importlib
import sys
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json

from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import capture_targets, read_panel


def register(root, rows):
    panel = {}
    seen = set()
    for row in rows:
        key = "train-" + row["script_family"]
        if row["id"] in seen or row["language"] != "en" or row["split"] != "train" or row["synthetic"] is not True:
            raise ValueError("Expected unique synthetic English training captures")
        seen.add(row["id"])
        path = (root / row["file"]).resolve(strict=True)
        if not path.is_relative_to(root.resolve()) or len(pcm16(path, row["sha256"])) != row["samples"]:
            raise ValueError("Missing original training audio")
        item = panel.setdefault(key, {"id": key, "language": "en", "text": row["text"], "takes": []})
        if row["text"] != item["text"]:
            raise ValueError("Each registered family must share one exact prompt")
        item["takes"].append(row["id"])
    if not panel or len({tuple(words(r["text"])) for r in panel.values()}) != len(panel):
        raise ValueError("Require disjoint spoken texts between families")
    return list(panel.values())


def prepare(args):
    source = read_pinned(args.labels, args.labels_sha256)
    rows = register(args.labels.parent, source["rows"])
    panel = args.root / "panel.json"
    write_json(panel, [[r["id"], r["language"], r["text"]] for r in rows])
    pin = digest(panel)
    read_panel(panel, pin)
    write_json(
        args.root / "registration.json",
        {
            "labels_sha256": args.labels_sha256,
            "panel_sha256": pin,
            "rows": rows,
            "scope": "One original, plain default-voice recording per text. Training only. Requested provider delivery varies by take.",
        },
    )


def repetition_plan(original, first_seed, repeats):
    if not original or repeats < 1:
        raise ValueError("Expected a positive number of additional panels")
    n = len(original)
    return [
        {
            **r,
            "id": r["id"] + f"-take-{take}",
            "base_id": r["id"],
            "take": take,
            "seed": first_seed + (take - 1) * n + i,
        }
        for take in range(2, repeats + 2)
        for i, r in enumerate(original)
    ]


def repeat(args):
    original = read_pinned(args.original / "registration.json", args.original_registration_sha256)
    source = read_pinned(args.original / "capture/source.json", args.original_source_sha256)
    capture = read_pinned(args.original / "capture/summary.json", args.original_capture_sha256)
    if (
        source["registration_sha256"] != args.original_registration_sha256
        or source.get("flow_temperature", 0) != 0
        or [r["id"] for r in capture["rows"]] != [r["id"] for r in original["rows"]]
        or capture["replay_exact"] != len(original["rows"])
    ):
        raise ValueError("Expected verified initial controls for every training text")
    rows = repetition_plan(original["rows"], source["seed"], args.repeats)
    panel = args.root / "panel.json"
    write_json(panel, [[r["id"], r["language"], r["text"]] for r in rows])
    pin = digest(panel)
    read_panel(panel, pin)
    if not 0 <= args.temperature <= 1:
        raise ValueError("Expected a flow temperature between zero and one")
    write_json(
        args.root / "registration.json",
        {
            "scope": "Training only. Additional seeds on the same prompts with one registered flow temperature.",
            "seed": rows[0]["seed"],
            "panel_sha256": pin,
            "original_registration_sha256": args.original_registration_sha256,
            "original_capture_sha256": args.original_capture_sha256,
            "original_source_sha256": args.original_source_sha256,
            "labels_sha256": original["labels_sha256"],
            "flow_temperature": args.temperature,
            "rows": rows,
        },
    )


@contextmanager
def flow_sampling(head, temperature):
    """Change the literal zero used by this isolated collector while building the CUDA graph."""
    if not 0 < temperature <= 1:
        raise ValueError("Expected a positive flow temperature no greater than one")
    original = head.sample
    observed = False

    def sample(instance, y, temp, zrest):
        nonlocal observed
        if temp != 0:
            raise ValueError("Native flow temperature already changed")
        observed = True
        return original(instance, y, temperature, zrest)

    head.sample = sample
    try:
        yield
        if not observed:
            raise RuntimeError("Native sampler never called")
    finally:
        head.sample = original


@contextmanager
def collector_sampling(upstream, temperature):
    if temperature == 0:
        yield
        return
    root = upstream / "sophon_expressive"
    sys.path.insert(0, str(root))
    try:
        module = importlib.import_module("talker220_model")
    finally:
        sys.path.pop(0)
    if Path(module.__file__).resolve() != (root / "talker220_model.py").resolve():
        raise RuntimeError("Unexpected Talker module")
    with flow_sampling(module.FMHead, temperature):
        yield


def capture(args):
    audit = read_pinned(args.audit, args.audit_sha256)
    reg = read_pinned(args.root / "registration.json", args.registration_sha256)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("Unexpected Sophon runtime")
    verify_speech_assets(args.model, audit)
    panel = read_panel(args.root / "panel.json", reg["panel_sha256"])
    identity = {
        "arm": "stock",
        "model": audit["model"],
        "voice_sha256": audit["conditioning"]["sha256"],
        "upstream_commit": audit["source_revision"],
        "panel_sha256": reg["panel_sha256"],
        "registration_sha256": args.registration_sha256,
    }
    temperature = reg.get("flow_temperature", 0.0)
    if temperature:
        identity.update(
            arm="training-sampling", flow_temperature=temperature, collector_sha256=digest(Path(__file__))
        )
    with collector_sampling(args.upstream, temperature):
        result = capture_targets(
            upstream=args.upstream,
            model_dir=args.model,
            output=args.root / "capture",
            panel=panel,
            seed=reg.get("seed", 20261215),
            lease_gpu=args.gpu,
            memory_mib=args.memory_mib,
            identity=identity,
            max_audio_hours=1.0,
            track_cursors=True,
            track_advance=True,
            independent_render_phase=True,
            resume=args.resume,
        )
    if not len(panel) == result["completed"] == result["replay_exact"]:
        raise ValueError("Native speech capture or exact replay incomplete")


def stage(args):
    reg = read_pinned(args.root / "registration.json", args.registration_sha256)
    root = args.root / "capture"
    origin = read_pinned(root / "source.json", args.source_sha256)
    if origin["registration_sha256"] != args.registration_sha256 or origin["panel_sha256"] != reg["panel_sha256"]:
        raise ValueError("Unexpected original Talker capture")
    result = read_pinned(root / "summary.json", args.summary_sha256)
    clips = []
    for row, take in zip(reg["rows"], result["rows"], strict=True):
        path = root / f"{row['id']}.wav"
        if (
            take["id"] != row["id"]
            or take["language"] != row["language"]
            or row["text"] != take["tagged_text"]
            or not take["native_replay_exact"]
            or take["waveform_sha256"] != take["replay_sha256"]
            or len(pcm16(path, take["waveform_sha256"])) != take["replay_samples"]
        ):
            raise ValueError("Inexact or mispaired native waveform")
        clips.append(
            {
                "id": row["id"],
                "language": row["language"],
                "text": row["text"],
                "samples": take["replay_samples"],
                "file": "capture/" + path.name,
                "waveform_sha256": take["waveform_sha256"],
                "max_arrival_gap_ms": None,
            }
        )
    pins = {
        "registration_sha256": args.registration_sha256,
        "source_sha256": args.source_sha256,
        "summary_sha256": args.summary_sha256,
    }
    write_json(args.root / "whisper-input.json", {**pins, "cases": clips})
    write_json(
        args.root / "ctc-input.json",
        {
            **pins,
            "review": [
                {
                    "parent": r["id"],
                    "speaker": "default-clone",
                    "review_stratum": "native-training",
                    "annotation": r["text"],
                    "playback": {"file": r["file"], "sha256": r["waveform_sha256"]},
                }
                for r in clips
            ],
        },
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(dest="job", required=True)
    prep = jobs.add_parser("prepare")
    more = jobs.add_parser("repeat")
    more.add_argument("--original", type=Path, required=True)
    for item in ("registration", "capture", "source"):
        more.add_argument(f"--original-{item}-sha256", required=True)
    more.add_argument("--repeats", type=int, required=True)
    more.add_argument("--temperature", type=float, required=True)
    render = jobs.add_parser("capture")
    annotate = jobs.add_parser("stage")
    for job in (prep, more, render, annotate):
        job.add_argument("--root", type=Path, required=True)
    prep.add_argument("--labels", type=Path, required=True)
    prep.add_argument("--labels-sha256", required=True)
    for job in (render, annotate):
        job.add_argument("--registration-sha256", required=True)
    for key in ("model", "upstream", "audit"):
        render.add_argument("--" + key, type=Path, required=True)
    render.add_argument("--gpu", required=True)
    render.add_argument("--memory-mib", type=int, required=True)
    render.add_argument("--audit-sha256", required=True)
    render.add_argument("--resume", action="store_true")
    annotate.add_argument("--source-sha256", required=True)
    annotate.add_argument("--summary-sha256", required=True)
    args = parser.parse_args()
    {"repeat": repeat, "prepare": prepare, "capture": capture, "stage": stage}[args.job](args)
