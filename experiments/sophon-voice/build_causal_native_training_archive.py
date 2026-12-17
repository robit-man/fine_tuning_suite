"""Materialize qualified causal native audio and word clocks for later training."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import read_clocks, verified_word_clocks, word_catalog


def load(path):
    return read_pinned(path, digest(path))


def verified_link(source, target, expected):
    if digest(source) != expected:
        raise ValueError(f"Changed archive file: {source}")
    target.hardlink_to(source)


def build(args):
    factorial = load(args.factorial / "capture/summary.json")
    scheduler = load(args.scheduler / "capture/summary.json")
    register = load(args.repeat / "registration.json")
    plan = load(args.factorial / "lexical/plan.json")
    if (scheduler["factorial_sha256"] != digest(args.factorial / "capture/summary.json")
            or plan["render_sha256"] != digest(args.factorial / "capture/summary.json")):
        raise ValueError("Qualification and original archive refer to different captures")
    stats = scheduler["summary"]
    if not (stats["phase_identical"] == stats["scripts"] and stats["captures"] == stats["exact_causal_reference"]
            == stats["same_adapter_schedule"] == stats["all_batches_causal"]):
        raise ValueError("The actual native scheduler did not qualify all causal replays")
    compared = {row["id"]: row for row in scheduler["rows"]}
    clocks, settings = {}, {}
    for key, item in plan["archives"].items():
        root = Path(item["root"])
        if digest(root / "clock-evidence.sha256") != item["pin"]:
            raise ValueError("Changed archived independent word evidence")
        catalog = word_catalog(root)
        verified_word_clocks(root, catalog)
        clocks[key] = (root, catalog, *read_clocks(root, catalog))
    if plan["new_unique_wavs"]:
        root = args.factorial / "lexical"
        catalog = word_catalog(root)
        verified_word_clocks(root, catalog)
        clocks["new"] = (root, catalog, *read_clocks(root, catalog))
    for root, _, _, _ in clocks.values():
        for kind, relative in (("ctc", "ctc/summary.json"), ("whisper", "whisper.json")):
            receipt = load(root / relative)
            fields = {k: v for k, v in receipt.items() if k not in ("rows", "scope", "input_sha256", "catalog_sha256")}
            if settings.setdefault(kind, fields) != fields:
                raise ValueError("Independent recognizer settings changed between archives")
    decisions = {row["id"]: row for row in plan["members"] if row["arm"] == "causal-both" and row["variant"] == "original"}
    originals = {row["id"]: row for row in factorial["rows"] if row["variant"] == "original"}
    if decisions.keys() != originals.keys() or compared.keys() != originals.keys():
        raise ValueError("The archive must include every original source and causal decision")
    report = []
    for key, item in register["archives"].items():
        original = Path(item["root"])
        target = args.out / f"archive-{key}"
        capture, clock = target / "capture", target / "clock"
        capture.mkdir(parents=True, mode=0o700)
        (clock / "audio").mkdir(parents=True, mode=0o700)
        (clock / "ctc").mkdir(mode=0o700)
        source = load(original / "capture/source.json")
        previous = read_pinned(original / "capture/summary.json", item["capture_sha256"])
        verified_link(original / "registration.json", target / "registration.json", digest(original / "registration.json"))
        catalogs, review, ctc_rows, whisper_rows, output, provenance = [], [], [], [], [], []
        for row in previous["rows"]:
            name = row["id"]
            identifier = f"{key}-{name}"
            case, scheduled, decision = originals[identifier], compared[identifier], decisions[identifier]
            take = scheduled["takes"][0]
            if take["sha256"] != case["takes"]["causal-both"]["sha256"] or take["samples"] != row["replay_samples"]:
                raise ValueError("Qualified causal waveform changed or duration differs")
            pcm = args.scheduler / "capture" / take["file"]
            pin = take["sha256"]
            ref = decision["target"]
            clock_root, catalog, ctc, whisper = clocks[ref["archive"]]
            prior = catalog[ref["name"]]
            if prior["waveform_sha256"] != pin or prior["text"] != row["tagged_text"]:
                raise ValueError("Reused ASR must cover exactly the causal waveform and script")
            filename = f"{name}.wav"
            relative = f"audio/{filename}"
            verified_link(pcm, capture / filename, pin)
            verified_link(pcm, capture / f"{name}-replay.wav", pin)
            verified_link(pcm, clock / relative, pin)
            verified_link(original / "capture" / f"{name}.safetensors", capture / f"{name}.safetensors", row["latent_sha256"])
            updated = {**row, "native_decoder_batches": take["decoder_batches"], "waveform_sha256": pin,
                       "replay_sha256": pin, "causal_drain": True, "original_waveform_sha256": row["waveform_sha256"],
                       "native_stats_provenance": "Archived original Talker generation; causal PCM replay was measured separately.",
                       "causal_scheduler_elapsed_s": take["elapsed_s"]}
            write_json(capture / f"{name}.json", updated)
            output.append(updated)
            catalogs.append({**prior, "id": name, "file": relative})
            review.append({"parent": name, "speaker": "default-clone", "review_stratum": case["partition"],
                           "annotation": row["tagged_text"], "playback": {"file": relative, "sha256": pin}})
            ctc_rows.append({**ctc[ref["name"]], "parent": name, "file": relative, "label": case["partition"], "speaker": "default-clone"})
            whisper_rows.append({**whisper[ref["name"]], "id": name})
            provenance.append({"id": name, "partition": case["partition"], "family": case["family"],
                               "original_pcm_sha256": row["waveform_sha256"], "causal_pcm_sha256": pin,
                               "clock_root": str(clock_root), "clock_id": ref["name"],
                               "clock_evidence_sha256": digest(clock_root / "clock-evidence.sha256"),
                               "actual_scheduler_capture": take["file"]})
        write_json(capture / "source.json", {**source, "causal_drain": True,
                   "scope": "Original native Talker frame archive replayed through the qualified production causal terminal-drain fence.",
                   "original_capture_source_sha256": digest(original / "capture/source.json"),
                   "original_capture_summary_sha256": item["capture_sha256"],
                   "scheduler_summary_sha256": digest(args.scheduler / "capture/summary.json")})
        write_json(capture / "summary.json", {**previous, "rows": output, "scope": "Qualified causal scheduler replays of original captured Talker frames."})
        write_json(clock / "ctc-input.json", {"review": review})
        write_json(clock / "whisper-input.json", {"cases": catalogs})
        write_json(clock / "ctc/summary.json", {**settings["ctc"], "scope": "Reused verified identical PCM and annotation from pinned independent CTC clocks.",
                   "input_sha256": digest(clock / "ctc-input.json"), "rows": ctc_rows})
        write_json(clock / "whisper.json", {**settings["whisper"], "scope": "Reused verified identical PCM and annotation from pinned independent Whisper clocks.",
                   "catalog_sha256": digest(clock / "whisper-input.json"), "rows": whisper_rows})
        evidence = [clock / item for item in ("ctc-input.json", "whisper-input.json", "ctc/summary.json", "whisper.json")]
        (clock / "clock-evidence.sha256").write_text("".join(f"{digest(path)}  {path}\n" for path in evidence))
        verified_word_clocks(clock, word_catalog(clock))
        write_json(target / "provenance.json", {"rows": provenance, "scheduler_summary_sha256": digest(args.scheduler / "capture/summary.json"),
                   "clock_plan_sha256": digest(args.factorial / "lexical/plan.json"), "clock_evidence_sha256": digest(clock / "clock-evidence.sha256")})
        report.append({"archive": key, "root": str(target), "scripts": len(output),
                       "changed_pcm": sum(row["waveform_sha256"] != row["original_waveform_sha256"] for row in output),
                       "capture_sha256": digest(capture / "summary.json"), "provenance_sha256": digest(target / "provenance.json")})
    write_json(args.out / "summary.json", {"scope": "Native training and held archive rebase on the verified deterministic production causal scheduler. Original source frames, scripts and partitions preserved. Exact acoustic and word evidence reused without new recognition.", "archives": report})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("repeat", "factorial", "scheduler", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    build(parser.parse_args())
