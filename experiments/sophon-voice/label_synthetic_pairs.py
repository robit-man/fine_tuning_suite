"""Align matched native and synthetic training words without copying timestamps between speakers."""

import json
from argparse import ArgumentParser
from pathlib import Path

from admit_whisper_word_pairs import supported_words
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_word_onset_texture import local_band_power, measure
from confirm_four_affect_strength import clock_transcripts
from package_synthetic_speech import data, verified_archive
from pair_synthetic_speech import repetition_plan

from training_suite.evals.transcription import word_error_counts


def paired_words(row, anchors, exact):
    targets = {w["word_index"]: w for w in row["onset_labels"]}
    tokens = words(row["text"])
    if len(tokens) != len(row["words"]) or len(anchors) != len(tokens):
        raise ValueError("Incomplete reference word series")
    result = []
    for i, token in enumerate(tokens):
        original = row["words"][i]
        native = anchors[i]
        if not (token == original["word"] == native["word"] and i == original["index"] == native["index"]):
            raise ValueError("Different spoken text in matched prompts")
        paired = original["alignment"] is not None and native["alignment"] is not None
        target = targets.get(i)
        active = paired and exact and row["lexical_exact_both"]
        result.append(
            {
                "index": i,
                "word": token,
                "provider_span": original["alignment"],
                "native_span": native["alignment"],
                "timed_both": paired,
                "lexical_eligible": active,
                "target": target is not None,
                "onset_eligible": bool(active and target and target["acoustic"] and native["acoustic"]),
                "provider_attack": target["acoustic"] if target else None,
                "native_attack": native["acoustic"] if target else None,
            }
        )
    return result


def stability(rows):
    groups = {}
    by_take = {}
    for row in rows:
        if row["text"] != row["provider"]["text"]:
            raise ValueError("Provider prompt drift")
        family = groups.setdefault(row["family"], {})
        native = row["native"]
        if family.setdefault(native["seed"], native) != native:
            raise ValueError("Conflicting native recordings for one seed")
        by_take.setdefault(native["take"], {})[row["family"]] = (native, row["text"])
    hashes = {n["sha256"] for family in groups.values() for n in family.values()}
    if len(hashes) != sum(len(family) for family in groups.values()):
        raise ValueError("Duplicate native audio across seeds belongs in the repetition audit only")
    panels = {}
    for index, panel in by_take.items():
        temps = {take["flow_temperature"] for take, _ in panel.values()}
        if len(temps) != 1 or panel.keys() != groups.keys():
            raise ValueError("Need the same complete prompt panel at each temperature")
        counts = {
            clock: [word_error_counts(text, take["transcripts"][clock]) for take, text in panel.values()]
            for clock in ("ctc", "whisper")
        }
        panels[index] = {
            "flow_temperature": temps.pop(),
            "takes": len(panel),
            "lexical_exact_both": sum(t["lexical_exact_both"] for t, _ in panel.values()),
            "reference_words": sum(n for _, n in counts["ctc"]),
            "edits": {clock: sum(n for n, _ in entries) for clock, entries in counts.items()},
        }
    successes = {
        name: sum(take["lexical_exact_both"] for take in family.values()) for name, family in groups.items()
    }
    return {
        "families": len(groups),
        "exact_native_by_family": successes,
        "native_exact": sum(successes.values()),
        "families_ever_exact": sum(n > 0 for n in successes.values()),
        "families_always_exact": sum(n == len(groups[key]) for key, n in successes.items()),
        "unique_native_hashes": len(hashes),
        "native_panels": panels,
    }


def run(args):
    root = args.root
    reg = read_pinned(root / "registration.json", args.registration_sha256)
    provider, summary = data(args.provider, reg["labels_sha256"])
    takes = {r["id"]: r for r in provider}
    a = read_pinned(root / "ctc/summary.json", args.ctc_sha256)
    b = read_pinned(root / "whisper.json", args.whisper_sha256)
    if (
        a["device"] != "cpu"
        or b["device"] != "cpu"
        or b["temperature_fallback"]
        or b["compute_type"] != "int8"
        or a["aligner_sha256"] != summary["aligner_sha256"]
        or b["asr_model_sha256"] != summary["asr_sha256"]
    ):
        raise ValueError("Frozen independent CPU settings changed")
    left = read_pinned(root / "ctc-input.json", a["input_sha256"])
    right = read_pinned(root / "whisper-input.json", b["catalog_sha256"])
    if not left["registration_sha256"] == right["registration_sha256"] == args.registration_sha256 or any(
        left[k] != right[k] for k in ("source_sha256", "summary_sha256")
    ):
        raise ValueError("Different panel on native recognition")
    captured = read_pinned(root / "capture/summary.json", right["summary_sha256"])
    origin = read_pinned(root / "capture/source.json", right["source_sha256"])
    if origin["registration_sha256"] != args.registration_sha256 or origin.get("flow_temperature", 0) != reg.get(
        "flow_temperature", 0
    ):
        raise ValueError("Unregistered native source")
    clips = {r["id"]: r for r in right["cases"]}
    clocks = {name: clock_transcripts(x, clips, name) for name, x in (("ctc", a), ("whisper", b))}
    ctc = {r["parent"]: r for r in a["rows"]}
    whisper = {r["id"]: r for r in b["rows"]}
    bundle = root / "paired"
    bundle.mkdir(mode=0o700)
    audio = {}
    for folder in ("native", "provider"):
        (bundle / folder).mkdir()

    def link(folder, path, pin):
        filename = folder + "/" + path.name
        if digest(path) != pin or filename in audio:
            raise ValueError("Missing or repeated matched recording")
        (bundle / filename).hardlink_to(path)
        audio[filename] = pin
        return filename

    rows = []
    extra_files = {}
    original_count = 0
    original_seconds = 0.0
    if origin.get("waveform_seed") != "run_seed_plus_zero_based_panel_index":
        raise ValueError("Unexpected waveform seed schedule")
    if args.original:
        first = args.original
        initial = read_pinned(first / "registration.json", reg["original_registration_sha256"])
        first_capture = read_pinned(first / "capture/summary.json", reg["original_capture_sha256"])
        source = read_pinned(first / "capture/source.json", args.original_source_sha256)
        if (
            source["registration_sha256"] != reg["original_registration_sha256"]
            or reg["original_source_sha256"] != args.original_source_sha256
            or source.get("flow_temperature", 0)
        ):
            raise ValueError("Different initial capture or source")
        if any(
            origin[k] != source[k]
            for k in ("voice_sha256", "decoder_steps", "model", "upstream_commit", "waveform_seed")
        ):
            raise ValueError("Changed training voice or decoder between repetitions")
        original_count = len(initial["rows"])
        original_seconds = first_capture["audio_seconds"]
        expected = repetition_plan(initial["rows"], source["seed"], len(reg["rows"]) // original_count)
        if reg["rows"] != expected or origin["seed"] != source["seed"] + original_count:
            raise ValueError("Missing prompts or changed seeds in repeat plan")
        first_labels = first / "paired/paired.jsonl"
        if digest(first_labels) != args.original_labels_sha256 or initial["labels_sha256"] != reg["labels_sha256"]:
            raise ValueError("Changed first-round labels")
        seeds = {r["id"]: source["seed"] + i for i, r in enumerate(initial["rows"])}
        originals = {r["id"]: r for r in first_capture["rows"]}
        for line in first_labels.read_text().splitlines():
            item = json.loads(line)
            native = item["native"]
            original = originals[native["id"]]
            provider_take = takes[item["id"]]
            if (
                native["sha256"] != original["waveform_sha256"]
                or not original["native_replay_exact"]
                or item["text"] != original["tagged_text"]
                or item["family"] != provider_take["script_family"]
                or item["provider"] != {**provider_take, "file": "provider/" + Path(provider_take["file"]).name}
            ):
                raise ValueError("Mismatched first-round recording")
            native["seed"] = seeds[native["id"]]
            native["take"] = 1
            native["flow_temperature"] = 0.0
            file = native["file"]
            if file != "native/" + native["id"] + ".wav":
                raise ValueError("Changed initial take filename")
            if file not in audio:
                link("native", first / "paired" / file, native["sha256"])
            rows.append(item)
        if {r["id"] for r in rows} != takes.keys() or len(rows) != len(takes):
            raise ValueError("Incomplete first panel")
        extra_files["first-registration.json"] = (first / "registration.json").read_bytes()
    elif "original_registration_sha256" in reg:
        raise ValueError("Missing initial evidence for repeated recordings")
    for take in provider:
        take["file"] = link("provider", args.provider / take["file"], take["sha256"])
    seen = set()
    for i, (prompt, source) in enumerate(zip(reg["rows"], captured["rows"], strict=True)):
        key = prompt["id"]
        clip = clips[key]
        if (
            key != source["id"]
            or source["waveform_sha256"] != clip["waveform_sha256"]
            or clip["text"] != prompt["text"]
            or clip["text"] != source["tagged_text"]
            or not source["native_replay_exact"]
            or clip["file"] != f"capture/{key}.wav"
        ):
            raise ValueError("Wrong native audio or transcript")
        aligned = supported_words(clip["text"], ctc[key], whisper[key])
        transcripts = {k: s[key] for k, s in clocks.items()}
        native_exact = all(word_error_counts(clip["text"], s)[0] == 0 for s in transcripts.values())
        path = root / clip["file"]
        native_file = link("native", path, clip["waveform_sha256"])
        pcm = pcm16(path, clip["waveform_sha256"])
        times, high, low = local_band_power(pcm)
        anchors = []
        for index, word in enumerate(words(clip["text"])):
            span = aligned.get(index)
            info = measure(pcm, span["ctc"]["start_s"], span["whisper"][1], times, high, low) if span else None
            anchors.append({"index": index, "word": word, "alignment": span, "acoustic": info})
        for identifier in prompt["takes"]:
            take = takes[identifier]
            which = prompt.get("take", 1)
            if (identifier, which) in seen:
                raise ValueError("Duplicate provider/native take")
            seen.add((identifier, which))
            if take["text"] != clip["text"] or "train-" + take["script_family"] != prompt.get("base_id", key):
                raise ValueError("Different provider family or prompt")
            file = take["file"]
            rows.append(
                {
                    "id": identifier if which == 1 else f"{identifier}-take-{which}",
                    "family": take["script_family"],
                    "split": "train",
                    "text": clip["text"],
                    "native": {
                        "id": key,
                        "seed": origin["seed"] + i,
                        "flow_temperature": origin.get("flow_temperature", 0.0),
                        "take": which,
                        "file": native_file,
                        "sha256": clip["waveform_sha256"],
                        "lexical_exact_both": native_exact,
                        "samples": len(pcm),
                        "transcripts": transcripts,
                        "delivery": "plain",
                    },
                    "provider": {**take, "file": file},
                    "words": paired_words(take, anchors, native_exact),
                }
            )
    if (
        not rows
        or any({key for key, i in seen if i == which} != takes.keys() for which in {i for _, i in seen})
        or len(clips) != len(reg["rows"])
        or len({r["id"] for r in rows}) != len(rows)
    ):
        raise ValueError("Require every registered provider take")
    labels = [w for row in rows for w in row["words"]]
    result = {
        "scope": "Same-text training pairs. Native delivery is plain. Provider styles are requested and unreviewed.",
        "registration_sha256": args.registration_sha256,
        "ctc_sha256": args.ctc_sha256,
        "whisper_sha256": args.whisper_sha256,
        "voice_sha256": origin["voice_sha256"],
        "source_sha256": right["source_sha256"],
        "capture_sha256": right["summary_sha256"],
        "native_takes": len(clips) + original_count,
        "provider_takes": len(takes),
        "provider_model": summary["model"],
        "aligner_sha256": summary["aligner_sha256"],
        "asr_sha256": summary["asr_sha256"],
        "first_labels_sha256": args.original_labels_sha256,
        "first_source_sha256": args.original_source_sha256,
        **stability(rows),
        "pairs": len(rows),
        "complete_pairs": sum(
            r["native"]["lexical_exact_both"] and r["provider"]["lexical_exact_both"] for r in rows
        ),
        "reference_words": len(labels),
        "timed_both": sum(w["timed_both"] for w in labels),
        "lexical_eligible": sum(w["lexical_eligible"] for w in labels),
        "targets": sum(w["target"] for w in labels),
        "onset_eligible": sum(w["onset_eligible"] for w in labels),
        "native_seconds": captured["audio_seconds"] + original_seconds,
        "provider_seconds": summary["seconds"],
    }
    if result["unique_native_hashes"] != result["native_takes"] or len(set(audio.values())) != len(audio):
        raise ValueError("Training bundle must contain distinct source audio for every take")
    write_json(bundle / "summary.json", result)
    with (bundle / "paired.jsonl").open("x") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)
    guide = """# Paired synthetic training speech

Use paired.jsonl with the original 24 kHz mono PCM16 files. Each row binds one ElevenLabs take to a plain original Sophon Talker take of the same prompt. Variants of the same text reuse native audio. Sample or split by family. Keep this corpus out of independent evaluations.

The native take number, seed and flow temperature describe the isolated training collector. A provider recording may be shared across native repetitions. Use the audio hashes to weight distinct recordings and the family to group repeated texts. Temperature changes the flow sampler and does not specify an emotion.

CTC and Whisper timestamp each voice separately. Each word keeps both intervals, their overlap and original CTC confidence for each speaker when available. A missing alignment stays null. Only lexical_eligible words have supported intervals and exact whole-prompt transcripts for both speakers. Only onset_eligible words also have both measured attacks. The provider labels describe requested delivery. No listener ratings or voice similarity are inferred. Native speech can contain defects. Use it as the starting point for a correction.

The native and provider waveforms have different lengths. Avoid samplewise subtraction or borrowing timestamps across speakers. Select the matching word and measure each at its own interval.
"""
    verified_archive(
        bundle,
        args.out,
        audio,
        {
            **extra_files,
            "README.md": guide.encode(),
            "summary.json": (bundle / "summary.json").read_bytes(),
            "paired.jsonl": (bundle / "paired.jsonl").read_bytes(),
            "registration.json": (root / "registration.json").read_bytes(),
        },
    )
    print(json.dumps(result))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "provider", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("registration", "ctc", "whisper"):
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--original-source-sha256")
    parser.add_argument("--original-labels-sha256")
    args = parser.parse_args()
    if len({bool(args.original), bool(args.original_source_sha256), bool(args.original_labels_sha256)}) > 1:
        parser.error("Supply the initial directory, source digest and paired label digest together")
    run(args)
