"""Register and qualify stock Talker anchors for expanded fitting speech."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from confirm_four_affect_strength import clock_transcripts
from training_suite.evals.transcription import word_error_counts
from training_suite.training.sophon_voice.data import transcript_digest


def freeze(fitting, fitting_pin, held, held_pin, root):
    fit = read_pinned(fitting, fitting_pin)
    hold = read_pinned(held, held_pin)
    cases = {row["id"]: row for row in fit["cases"]}
    protected = {row["script_sha256"] for row in hold["cases"]}
    if (len(cases) != len(fit["cases"]) or not cases
            or hold["held_audio_accessed"] is not False or hold["training_takes"] != 0
            or set(fit["readers"]) & set(hold["readers"])
            or any(row["split"] != "train" or row["script_sha256"] in protected
                   or row["script_sha256"] != transcript_digest(row["text"]) for row in cases.values())):
        raise ValueError("Native anchors must use unique fitting scripts outside the optimizer reservation")
    panel = [[key, "en", row["text"]] for key, row in cases.items()]
    write_json(root / "panel.json", panel)
    write_json(root / "anchor-binding.json", {
        "scope": "Fitting-only neutral Talker references", "panel_sha256": digest(root / "panel.json"),
        "fitting_registration_sha256": fitting_pin, "optimizer_registration_sha256": held_pin,
        "scripts": {key: row["script_sha256"] for key, row in cases.items()}, "held_audio_accessed": False,
    })


def clocks(root, binding_pin, render_pin, source_pin, audit_pin, voice_pin):
    binding = read_pinned(root / "anchor-binding.json", binding_pin)
    panel = read_pinned(root / "panel.json", binding["panel_sha256"])
    rendered = read_pinned(root / "render/summary.json", render_pin)
    source = read_pinned(root / "render/source.json", source_pin)
    captures = {row["id"]: row for row in rendered["rows"]}
    if (source["audit_sha256"] != audit_pin or source["voice_sha256"] != voice_pin
            or source["panel_sha256"] != binding["panel_sha256"] or source["arm"] != "stock"
            or source["sample_rate_hz"] != 24_000 or binding["held_audio_accessed"] is not False
            or not rendered["planned"] == rendered["completed"] == rendered["replay_exact"] == len(captures)
            or set(captures) != set(binding["scripts"]) or len(captures) != len(panel)):
        raise ValueError("Stock capture must replay the complete pinned fitting panel with the audited voice")
    whisper, ctc = [], []
    for key, language, text in panel:
        row = captures[key]
        file = f"render/{key}.wav"
        wav_pin = row["waveform_sha256"]
        if (row["tagged_text"] != text or row["language"] != language
                or row["native_replay_exact"] is not True or row["replay_sha256"] != wav_pin
                or wav_pin != digest(root / file) or wav_pin != digest(root / "render" / f"{key}-replay.wav")
                or row["latent_sha256"] != digest(root / "render" / f"{key}.safetensors")):
            raise ValueError(f"Native anchor audio, latent frames, or text changed for {key}")
        whisper.append({"id": key, "text": text, "language": language, "file": file, "waveform_sha256": wav_pin,
                        "samples": row["replay_samples"], "sample_rate_hz": 24_000, "max_arrival_gap_ms": None})
        ctc.append({"parent": key, "annotation": text, "speaker": "phosphor-default",
                    "review_stratum": "fitting-only", "playback": {"file": file, "sha256": wav_pin}})
    write_json(root / "ctc-input.json", {"review": ctc})
    write_json(root / "whisper-input.json", {"cases": whisper})


def admit(root, render_pin, ctc_pin, whisper_pin, aligner_pin, asr_pin):
    rendered = read_pinned(root / "render/summary.json", render_pin)
    ctc = read_pinned(root / "ctc/summary.json", ctc_pin)
    whisper = read_pinned(root / "whisper.json", whisper_pin)
    if (ctc["input_sha256"] != digest(root / "ctc-input.json") or ctc["aligner_sha256"] != aligner_pin
            or whisper["catalog_sha256"] != digest(root / "whisper-input.json") or whisper["asr_model_sha256"] != asr_pin
            or ctc["device"] != whisper["device"] or ctc["device"] != "cpu" or whisper["temperature_fallback"]):
        raise ValueError("Native references require both registered CPU word clocks")
    clips = {row["id"]: row for row in read_pinned(root / "whisper-input.json", whisper["catalog_sha256"])["cases"]}
    captures = {row["id"]: row for row in rendered["rows"]}
    if set(clips) != set(captures) or any(row["waveform_sha256"] != captures[key]["waveform_sha256"] for key, row in clips.items()):
        raise ValueError("The word clocks must score the complete stock capture")
    transcripts = {name: clock_transcripts(receipt, clips, name)
                   for name, receipt in (("ctc", ctc), ("whisper", whisper))}
    rows = []
    for key, clip in clips.items():
        edits = {name: word_error_counts(clip["text"], decoded[key])[0] for name, decoded in transcripts.items()}
        rows.append({"id": key, "exact_both": not any(edits.values()), "edits": edits,
                     "waveform_sha256": clip["waveform_sha256"], "latent_sha256": captures[key]["latent_sha256"]})
    write_json(root / "anchor-admission.json", {
        "captured": len(clips), "admitted": sum(row["exact_both"] for row in rows), "rows": rows,
        "capture_sha256": render_pin, "ctc_sha256": ctc_pin, "whisper_sha256": whisper_pin,
        "scope": "Original neutral fitting references only. Does not admit the human directed pairs.",
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action, function, parameters in (
        ("freeze", freeze, (("fitting", Path), ("fitting_pin", str), ("held", Path), ("held_pin", str))),
        ("clocks", clocks, tuple((key, str) for key in ("binding_pin", "render_pin", "source_pin", "audit_pin", "voice_pin"))),
        ("admit", admit, tuple((key, str) for key in ("render_pin", "ctc_pin", "whisper_pin", "aligner_pin", "asr_pin"))),
    ):
        command = actions.add_parser(action)
        command.add_argument("--root", type=Path, required=True)
        for name, kind in parameters:
            command.add_argument(f"--{name.replace('_', '-')}", type=kind, required=True)
        command.set_defaults(function=function)
    options = vars(parser.parse_args())
    function = options.pop("function")
    options.pop("action")
    function(**options)
