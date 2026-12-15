"""Align the admitted ESD directions to their captured neutral Talker cursor."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from safetensors import safe_open

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_expanded_esd_effort_targets import sealed
from prepare_talker_codec_alignment import duration_aligned_cursors, minimum_talker_frames, read_feature_index
from prepare_talker_word_alignment import SECONDS_PER_CODE, compare_clock


def align(source, anchors, codec, out, source_seal, anchor_seal, codec_seal):
    human_pins = sealed(source, "evidence.sha256", source_seal)
    native_pins = sealed(anchors, "anchor-evidence.sha256", anchor_seal)
    render_pins = sealed(anchors, "render-evidence.sha256", native_pins[anchors / "render-evidence.sha256"])
    codec_pins = sealed(codec, "codec-evidence.sha256", codec_seal)
    admission_path = codec / "input/admission.json"
    admission = read_pinned(admission_path, codec_pins[admission_path])
    manifest = read_pinned(codec / "input/manifest.json", admission["manifest_sha256"])
    frontend = codec / "frontend"
    contract_path = frontend / "contract.json"
    contract = read_pinned(contract_path, codec_pins[contract_path])
    if (contract["admission"]["manifest_sha256"] != admission["manifest_sha256"]
            or contract["seconds_per_code"] != SECONDS_PER_CODE or admission["held_audio_accessed"] is not False
            or admission["anchors_sha256"] != native_pins[anchors / "anchor-admission.json"]):
        raise ValueError("The acoustic alignment must use the admitted fixed code clock and native capture")
    human_path, native_path, render_path = (source / "ctc/summary.json", anchors / "ctc/summary.json",
                                            anchors / "render/summary.json")
    human = read_pinned(human_path, human_pins[human_path])
    native = read_pinned(native_path, native_pins[native_path])
    if (human["input_sha256"] != digest(source / "ctc-input.json")
            or native["input_sha256"] != native_pins[anchors / "ctc-input.json"]
            or human["aligner_sha256"] != native["aligner_sha256"]):
        raise ValueError("Both timings must come from the pinned common recognizer")
    human_by_id = {row["parent"]: row for row in human["rows"]}
    native_by_id = {row["parent"]: row for row in native["rows"]}
    capture = read_pinned(render_path, render_pins[render_path])
    by_id = {row["id"]: row for row in capture["rows"]}
    human_samples = {row["id"]: row for row in manifest["samples"]}
    features = read_feature_index(frontend, "train")
    pairs, timings, omitted = [], [], []
    for row in admission["pairs"]:
        identity, reference, style = (row[key] for key in ("case", "native_reference", "style"))
        expected = human_samples[identity]
        feature = features.get(identity)
        if feature is None or "rejected" in feature:
            omitted.append({"id": identity, "status": "frontend_excluded"})
            continue
        anchor = by_id[reference]
        human_words, native_words = human_by_id[identity], native_by_id[reference]
        reference_words = words(expected["text_verbatim"])
        wav = row["source"][style]["sha256"]
        if (row["actor"] != feature["speaker_id"] or expected["speaker_id"] != row["actor"]
                or feature["wav_sha256"] != wav or expected["audio"]["sha256"] != wav
                or human_words["hash"] != wav or native_words["hash"] != anchor["waveform_sha256"]
                or words(anchor["tagged_text"]) != reference_words or anchor["native_replay_exact"] is not True):
            raise ValueError(f"Changed word, recording, or speaker provenance on {identity}")
        feature_file = (frontend / feature["feature_file"]).resolve(strict=True)
        latent_file = anchors / "render" / f"{reference}.safetensors"
        if (not feature_file.is_relative_to(frontend) or digest(feature_file) != feature["feature_sha256"]
                or digest(latent_file) != anchor["latent_sha256"]):
            raise ValueError(f"Changed original target tensors on {identity}")
        with safe_open(latent_file, framework="np") as data:
            if (data.get_slice("frames").get_shape() != anchor["latent_shape"]
                    or data.get_slice("text_memory").get_shape()[0] != len(anchor["text_alignment"]["token_ids"])):
                raise ValueError(f"Changed native frame or cursor shape on {identity}")
        frames = anchor["latent_shape"][0]
        target_frames = minimum_talker_frames(feature["codes"])
        pair = {"id": identity, "speaker": row["actor"], "human_recording": identity,
                "human_features": str(feature_file), "human_features_sha256": feature["feature_sha256"],
                "target_codes": feature["codes"], "target_frames": target_frames, "native_frames": frames,
                "native_latent_file": str(latent_file), "native_latent_sha256": anchor["latent_sha256"],
                "compiled_text_file": str(latent_file), "compiled_text_sha256": anchor["latent_sha256"],
                "text_alignment": duration_aligned_cursors(anchor["text_alignment"], frames, target_frames)}
        timing = compare_clock(reference_words, human_words, native_words, pair)
        timing.update(id=identity, speaker=row["actor"], style=style, script_sha256=row["script_sha256"])
        if timing["status"] == "screened":
            pairs.append(pair)
            timings.append(timing)
        else:
            omitted.append(timing)
    out.mkdir(mode=0o700)
    write_json(out / "pairs.json", pairs)
    write_json(out / "word-clock.json", {"pairs_sha256": digest(out / "pairs.json"), "rows": timings})
    write_json(out / "summary.json", {
        "attempted_pairs": len(admission["pairs"]), "retained_pairs": len(pairs), "omitted": omitted,
        "by_style": dict(Counter(row["style"] for row in timings)),
        "by_reader": dict(Counter(row["speaker"] for row in timings)),
        "held_source_usage": 0, "codec_evidence_sha256": codec_seal,
        "source_ctc_sha256": human_pins[human_path], "native_ctc_sha256": native_pins[native_path],
        "word_clock_sha256": digest(out / "word-clock.json"),
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("source", "anchors", "codec", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("source-seal", "anchor-seal", "codec-seal"):
        parser.add_argument(f"--{key}", required=True)
    align(**vars(parser.parse_args()))
