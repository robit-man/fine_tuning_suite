"""Build codec inputs for new fitting pairs with exact human and native words."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import subprocess

from audit_opening_breath import digest, read_pinned, write_json
from prepare_expanded_esd_effort_targets import read_source, sealed
from training_suite.training.sophon_voice.data import inspect_model_audio, validate_manifest


def prepare(source, anchors, out, holdouts, terms, terms_pin, source_seal, anchor_seal, targets_seal):
    screen, cases, takes = read_source(source, source_seal)
    target_pins = sealed(source, "calibrated-fitting-pairs.sha256", targets_seal)
    targets_path = source / "calibrated-fitting-pairs.json"
    targets = read_pinned(targets_path, target_pins[targets_path])
    anchor_pins = sealed(anchors, "anchor-evidence.sha256", anchor_seal)
    render_pins = sealed(anchors, "render-evidence.sha256", anchor_pins[anchors / "render-evidence.sha256"])
    plan_pins = sealed(anchors, "execution-plan.sha256", render_pins[anchors / "execution-plan.sha256"])
    admission_path = anchors / "anchor-admission.json"
    admission = read_pinned(admission_path, anchor_pins[admission_path])
    binding = read_pinned(anchors / "anchor-binding.json", plan_pins[anchors / "anchor-binding.json"])
    if (targets["source_screen_evidence_sha256"] != source_seal or targets["held_audio_accessed"] is not False
            or binding["held_audio_accessed"] is not False
            or binding["fitting_registration_sha256"] != screen["registration_sha256"]
            or binding["optimizer_registration_sha256"] != targets["optimizer_registration_sha256"]
            or admission["capture_sha256"] != render_pins[anchors / "render/summary.json"]):
        raise ValueError("The native anchors and measured targets must use the same fitting and optimizer panels")
    references = {row["id"]: row for row in admission["rows"]}
    if set(references) != set(cases) or len(references) != len(admission["rows"]):
        raise ValueError("The native clock must account for every new fitting script")
    measured = {row["case"]: row for row in targets["rows"] if row["native_reference"] in cases}
    expected = {f'{row["case"]}-{row["direction"]}' for row in screen["rows"] if row["admitted_twin_clock"]}
    if set(measured) != expected or len(expected) != screen["summary"]["admitted_pairs"]:
        raise ValueError("The waveform targets must cover every word-admitted directed fitting pair")

    out.mkdir(mode=0o700)
    for folder in ("original", "pcm"):
        (out / folder).mkdir()
    if digest(terms) != terms_pin:
        raise ValueError("The source terms changed")
    (out / "source-readme.md").write_bytes(terms.read_bytes())
    selected, rejected, audio = [], [], set()
    for identity, row in measured.items():
        name, direction = row["native_reference"], row["style"]
        case = cases[name]
        if (row["split"] != "train" or row["actor"] != case["speaker"]
                or row["script_sha256"] != binding["scripts"][name]
                or row["script_sha256"] != case["script_sha256"]
                or any(row["source"][style]["sha256"] != takes[name, style]["sha256"]
                       for style in ("neutral", direction))):
            raise ValueError(f"Changed fitting identity or audio for {identity}")
        if references[name]["exact_both"] is not True:
            rejected.append({"id": identity, "reason": "stock_word_gate", "edits": references[name]["edits"]})
            continue
        selected.append(row)
        audio.update(((name, "neutral"), (name, direction)))
    if not selected:
        raise ValueError("No new source pairs have an exact native anchor")

    samples, artifacts = [], []
    for name, style in sorted(audio):
        row, case = takes[name, style], cases[name]
        identity = f"{name}-{style}"
        original = f"original/{identity}.wav"
        pcm = f"pcm/{identity}.wav"
        for relative, pin in ((original, row["source_sha256"]), (pcm, row["sha256"])):
            path = source / relative
            if digest(path) != pin:
                raise ValueError(f"Changed source audio {relative}")
            os.link(path, out / relative)
        frames, pcm_pin = inspect_model_audio(out / pcm)
        if frames != row["frames"]:
            raise ValueError(f"Changed sample count for {identity}")
        artifacts.append({"path": original, "sha256": row["source_sha256"]})
        samples.append({"id": identity, "speaker_id": case["speaker"], "session_id": f'esd-{case["speaker"]}',
                        "style": style, "source": "esd", "language": "en", "split": "train",
                        "text_verbatim": case["text"], "transform": "model-rate",
                        "origin": {"artifact": original, "recording_key": identity},
                        "audio": {"path": pcm, "sha256": row["sha256"], "pcm_sha256": pcm_pin, "frames": frames}})
    registration = read_pinned(source / "registration.json", screen["registration_sha256"])
    write_json(out / "manifest.json", {
        "schema": "robit.sophon-voice-corpus.v1", "lane": "research-only", "voice_mode": "multi-speaker",
        "sources": {"esd": {"dataset_family": "HLTSingapore/ESD", "revision": registration["revision"],
                            "license": {"id": "ESD dataset research terms", "lane": "research-only",
                                        "evaluation_only": False,
                                        "terms": {"path": "source-readme.md", "sha256": terms_pin}},
                            "artifacts": artifacts}},
        "transforms": {"model-rate": {
            "version": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
            "method": "Decode source to 24 kHz mono PCM16 at original level",
        }},
        "samples": samples,
    })
    verified = validate_manifest(out / "manifest.json", lane="research-only", held_out=holdouts)
    write_json(out / "admission.json", {
        "manifest_sha256": digest(out / "manifest.json"), "targets_sha256": target_pins[targets_path],
        "anchors_sha256": anchor_pins[admission_path], "optimizer_registration_sha256": targets["optimizer_registration_sha256"],
        "held_audio_accessed": False, "verified_corpus": verified, "fitting_audio": len(samples),
        "by_style": dict(Counter(row["style"] for row in selected)), "pairs": selected, "rejections": rejected,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("source", "anchors", "out", "holdouts", "terms"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("terms-pin", "source-seal", "anchor-seal", "targets-seal"):
        parser.add_argument(f"--{key}", required=True)
    prepare(**vars(parser.parse_args()))
