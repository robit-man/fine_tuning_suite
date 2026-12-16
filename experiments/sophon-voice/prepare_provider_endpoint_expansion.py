"""Admit measured strong endpoints on unused, verified provider fitting scripts."""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from math import log2
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from audit_voiced_grain import inventory
from compare_native_expression import verified_word_clocks, word_catalog
from package_expression_returns import word_voice
from training_suite.training.sophon_voice.data import transcript_digest


def duration_ms(spans):
    return [1000. * (spans["ctc"]["end_s"] - spans["ctc"]["start_s"]),
            1000. * (spans["whisper"][1] - spans["whisper"][0])]


def prepare(args):
    native = args.provider / "native-training-anchors"
    joined_path = native / "joined-training-alignment.json"
    joined = read_pinned(joined_path, args.joined_sha256)
    capture = read_pinned(native / "capture/summary.json", joined["native_capture_sha256"])
    observed = read_pinned(native / "mels/summary.json", args.mels_sha256)
    if observed["capture_summary_sha256"] != joined["native_capture_sha256"]:
        raise ValueError("The optional endpoints must use the existing verified stock mel captures")
    stock = {row["id"]: row for row in capture["rows"]}
    mels = {row["id"]: row for row in observed["rows"]}
    registry = read_pinned(args.active_fit, args.active_fit_sha256)
    original = read_pinned(args.original, registry["original_registration_sha256"])
    extra = read_pinned(args.supplement, registry["additional_registration_sha256"])
    existing = {transcript_digest(row["text"]) for plan in (original, extra) for row in plan["rows"]}
    provider_benchmark = read_pinned(args.benchmark, args.benchmark_sha256)
    reserved = {transcript_digest(row["text"]) for row in provider_benchmark["cases"].values()}
    allowed = set(registry["styles"])
    pools = ("train-premade", "train-supplemental", "train-breadth", "train-boundary")
    clocks, evidence = {}, {}
    for pool in pools:
        directory = args.provider / pool
        catalog = word_catalog(directory)
        if catalog.keys() & clocks.keys():
            raise ValueError("Each source recording must belong to a unique clock catalog")
        clocks.update(verified_word_clocks(directory, catalog))
        evidence[pool] = digest(directory / "clock-evidence.sha256")
    native_clocks = verified_word_clocks(native / "clock", word_catalog(native / "clock"))

    @lru_cache(maxsize=None)
    def acoustic(relative, checksum):
        path = (args.provider / relative).resolve(strict=True)
        if not path.is_relative_to(args.provider.resolve()):
            raise ValueError("Keep the original PCM inside its provider receipt")
        return inventory(path, checksum)

    eligible, omitted, output, timing = Counter(), Counter(), [], []
    for pair in joined["joined"]:
        text = pair["text"]
        key = transcript_digest(text)
        style = pair["requested_style"]
        if key in existing or key in reserved or pair["requested_strength"] not in ("high", "extreme") or style not in allowed:
            continue
        eligible[style] += 1
        identifier = pair["native_id"]
        captured = stock[identifier]
        if (not captured["native_replay_exact"] or captured["tagged_text"] != text
                or captured["latent_sha256"] != pair["native_latent_sha256"]
                or captured["waveform_sha256"] != pair["native_waveform_sha256"]
                or mels[identifier]["waveform_sha256"] != captured["waveform_sha256"]):
            raise ValueError("A teacher endpoint refers to different original Talker speech")
        neutral, directed = (clocks[pair[arm]] for arm in ("neutral", "directed"))
        native_words = native_clocks[identifier]
        if any(any(item[0]) for item in (neutral, directed, native_words)):
            raise ValueError("Both registered clocks must agree with the full strong endpoint transcript inputs")
        neutral_pcm, directed_pcm = (acoustic(pair[f"{arm}_file"], pair[f"{arm}_sha256"]) for arm in ("neutral", "directed"))
        marks, durations = [], []
        for index in sorted(neutral[1].keys() & directed[1].keys() & native_words[1].keys()):
            a, b = neutral[1][index], directed[1][index]
            if args.timing_out is not None:
                durations.append({"index": index, "native": native_words[1][index],
                                  "duration_change_ms": [after - before for before, after in
                                                         zip(duration_ms(a), duration_ms(b), strict=True)]})
            original, high = word_voice(neutral_pcm, a), word_voice(directed_pcm, b)
            if original is None or high is None:
                omitted["unvoiced_words"] += 1
                continue
            marks.append({"index": index, "native": native_words[1][index],
                          "pitch_st": 12 * log2(high["median_f0_hz"] / original["median_f0_hz"]),
                          "periodicity_db": high["hnr_median_db"] - original["hnr_median_db"]})
        source = {"text": text, "text_sha256": key, "style": style, "native_id": identifier,
                  "native_sha256": captured["waveform_sha256"], "mel_sha256": mels[identifier]["mel_sha256"],
                  "speaker": pair["speaker"], "native_latent_sha256": captured["latent_sha256"],
                  "neutral_sha256": pair["neutral_sha256"], "directed_sha256": pair["directed_sha256"],
                  "requested_grade": pair["requested_strength"]}
        if durations:
            timing.append(dict(source, targets=durations))
        if marks:
            output.append(dict(source, targets=marks))
        else:
            omitted["pairs_without_joint_voicing"] += 1
    if not output:
        raise ValueError("No independently supported strong endpoints on unused fitting text")
    pins = {"joined_sha256": args.joined_sha256, "mels_sha256": args.mels_sha256,
            "active_fit_sha256": args.active_fit_sha256, "benchmark_sha256": args.benchmark_sha256,
            "clock_evidence_sha256": evidence}
    write_json(args.out, {"scope": "Fitting-only strong endpoints, with no implied light target",
                          **pins, "eligible_by_style": eligible, "omitted": omitted,
                          "summary": {"pairs": len(output), "words": sum(len(row["targets"]) for row in output),
                                      "new_texts": len({row["text_sha256"] for row in output}),
                                      "styles": dict(Counter(row["style"] for row in output))}, "rows": output})
    if args.timing_out is not None:
        if not timing:
            raise ValueError("No independently timed words remain after split and transcript checks")
        write_json(args.timing_out, {"scope": "Fitting-only strong endpoints from two independent duration clocks",
                                     **pins, "clocks": ["ctc", "whisper"],
                                     "summary": {"pairs": len(timing), "words": sum(len(row["targets"]) for row in timing),
                                                 "new_texts": len({row["text_sha256"] for row in timing}),
                                                 "styles": dict(Counter(row["style"] for row in timing))}, "rows": timing})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("provider", "active-fit", "original", "supplement", "benchmark", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--timing-out", type=Path)
    for name in ("active-fit-sha256", "benchmark-sha256", "joined-sha256", "mels-sha256"):
        parser.add_argument(f"--{name}", required=True)
    prepare(parser.parse_args())
