"""Measure same-reader directed speech targets on independently aligned words."""

from argparse import ArgumentParser
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from math import log2
from pathlib import Path

from scipy.signal import resample_poly
import soundfile

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_voiced_grain import inventory
from compare_native_expression import read_clocks
from package_expression_returns import word_voice
from training_suite.evals.transcription import word_error_counts
from training_suite.training.sophon_voice.data import transcript_digest


def local_words(reference, hypotheses, spans):
    """Keep only an unambiguous, uninterrupted three-word match on both clocks."""
    triples = list(zip(reference, reference[1:], reference[2:]))
    candidates = {
        index for index in range(1, len(reference) - 1)
        if {index - 1, index, index + 1} <= spans.keys()
        and triples.count(triples[index - 1]) == 1
    }
    for tokens in hypotheses:
        observed = list(zip(tokens, tokens[1:], tokens[2:]))
        blocks = SequenceMatcher(None, reference, tokens, autojunk=False).get_matching_blocks()
        candidates &= {index for block in blocks for index in range(block.a + 1, block.a + block.size - 1)
                       if observed.count(triples[index - 1]) == 1}
    return candidates


def clocks(root, catalog):
    ctc, whisper = read_clocks(root, catalog)
    output = {}
    for name, take in catalog.items():
        a, b = ctc[name], whisper[name]
        text = take["text"]
        if not take["waveform_sha256"] == a["hash"] == b["input_sha256"] == digest(root / take["file"]):
            raise ValueError(f"Both independent clocks must use the original waveform for {name}")
        transcripts = a["decoded"], b["transcript"]
        edits = tuple(word_error_counts(text, transcript)[0] for transcript in transcripts)
        spans = supported_words(text, a, b)
        timed_ctc = [span["word"] for span in a["word_spans"]]
        timed_whisper = [token for span in b["words"] for token in words(span["word"])]
        hypotheses = [words(transcript) for transcript in transcripts] + [timed_ctc, timed_whisper]
        output[name] = edits, spans, local_words(words(text), hypotheses, spans)
    return output


def catalog(root):
    path = root / "whisper-input.json"
    rows = read_pinned(path, digest(path))["cases"]
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("A word clock catalog contains duplicate take IDs")
    return result


def span_seconds(span):
    return span["start_s"], span["end_s"]


def measure(root, out, *, matching_word_neighborhoods=False, analysis_audio=None):
    source = root / "source"
    native = root / "human-native"
    reg_path = source / "registration.json"
    source_data = read_pinned(reg_path, digest(reg_path))
    plan_path = native / "registration.json"
    plan = read_pinned(plan_path, digest(plan_path))
    if plan["source_sha256"] != digest(reg_path):
        raise ValueError("The stock transcripts came from a different listener-admitted source")
    native_rows = {row["text_sha256"]: row for row in plan["rows"]}
    waveforms = catalog(source)
    native_catalog = catalog(native / "clock")
    summary_path = native / "capture/summary.json"
    summary = read_pinned(summary_path, digest(summary_path))
    frames = {row["id"]: row for row in summary["rows"]}
    if not frames.keys() == native_catalog.keys() == {row["id"] for row in plan["rows"]}:
        raise ValueError("The native capture and both recognizers must account for all registered stock texts")
    human_clocks = clocks(source, waveforms)
    native_clocks = clocks(native / "clock", native_catalog)
    mapped = analysis_audio if analysis_audio is not None else root / "mapped-human"
    mapped.mkdir(mode=0o700)

    @lru_cache(maxsize=None)
    def load_human(key):
        take = waveforms[key]
        signal, rate = soundfile.read(source / take["file"], dtype="float64")
        if rate != 16000 or signal.ndim != 1:
            raise ValueError("Expected original 16 kHz mono CREMA-D audio")
        path = mapped / f"{key}.wav"
        soundfile.write(path, resample_poly(signal, 3, 2), 24000, subtype="PCM_16")
        checksum = digest(path)
        return inventory(path, checksum), checksum

    observations, omitted = [], []
    for pair in source_data["selected"]:
        text = pair["text"]
        pin = pair["text_sha256"]
        neutral, directed = (pair[k]["id"] for k in ("neutral", "directed"))
        stock = native_rows[pin]["id"]
        expected_words = words(text)
        if transcript_digest(text) != pin or any(row["text"] != text for row in
                                                (waveforms[neutral], waveforms[directed], native_catalog[stock])):
            raise ValueError("Paired readings and native anchor must share the exact script")
        if (not frames[stock]["native_replay_exact"] or frames[stock]["replay_sha256"] != frames[stock]["waveform_sha256"]
                or frames[stock]["waveform_sha256"] != native_catalog[stock]["waveform_sha256"]
                or frames[stock]["tagged_text"] != text):
            raise ValueError("Stock feature targets require an exact native replay of the registered words")
        clocks_for_pair = [human_clocks[neutral], human_clocks[directed], native_clocks[stock]]
        edits = [clock[0] for clock in clocks_for_pair]
        line_has_edits = any(any(losses) for losses in edits)
        item = {"actor": pair["actor"], "direction": pair["direction"], "script": pair["script"]}
        if line_has_edits and not matching_word_neighborhoods:
            omitted.append({**item, "reason": "whole_line_word_edit", "ctc_and_whisper_edits": edits})
            continue
        neutral_spans, directed_spans = (human_clocks[key][1] for key in (neutral, directed))
        timing = native_clocks[stock][1]
        shared = neutral_spans.keys() & directed_spans.keys() & timing.keys()
        if line_has_edits:
            shared &= set.intersection(*(clock[2] for clock in clocks_for_pair))
        shared = sorted(index for index in shared if 0 < index < len(expected_words) - 1)
        if not shared:
            reason = "no_exact_word_neighborhood" if line_has_edits else "no_shared_interior_word"
            omitted.append({**item, "reason": reason, **({"ctc_and_whisper_edits": edits} if line_has_edits else {})})
            continue
        before, before_sha = load_human(neutral)
        after, after_sha = load_human(directed)
        start_count = len(observations)
        for index in shared:
            a, b = word_voice(before, neutral_spans[index]), word_voice(after, directed_spans[index])
            if a is None or b is None:
                continue
            ns, ds = span_seconds(neutral_spans[index]), span_seconds(directed_spans[index])
            observations.append({
                **item, "text": text, "text_sha256": pin, "index": index, "word": expected_words[index],
                "neighborhood": expected_words[index - 1:index + 2],
                **({"ctc_and_whisper_line_edits": edits} if line_has_edits else {}),
                "native": {"id": stock, "latent_sha256": frames[stock]["latent_sha256"],
                           "waveform_sha256": frames[stock]["waveform_sha256"], "window_s": span_seconds(timing[index])},
                "neutral": {"id": neutral, "pcm_sha256": before_sha, "original_sha256": waveforms[neutral]["waveform_sha256"],
                            "window_s": ns},
                "directed": {"id": directed, "pcm_sha256": after_sha, "original_sha256": waveforms[directed]["waveform_sha256"],
                             "window_s": ds},
                "endpoint": {"pitch_st": 12 * log2(b["median_f0_hz"] / a["median_f0_hz"]),
                             "periodicity_db": b["hnr_median_db"] - a["hnr_median_db"],
                             "duration_change_in_agreed_word_span_ms": 1000 * ((ds[1] - ds[0]) - (ns[1] - ns[0]))},
            })
        if len(observations) == start_count:
            omitted.append({**item, "reason": "no_shared_voiced_word"})
    if not observations:
        raise ValueError("No same-reader human endpoint passed both sources and word clocks")
    write_json(out, {
        "scope": "Fitting-only human neutral-to-directed endpoints. Listener votes establish the directed selection. Intermediate strength is not labeled.",
        "reader_aggregation": "median_per_script_direction_word", "source_registration_sha256": digest(reg_path),
        "synthetic_training_registration_sha256": source_data["synthetic_training_registration_sha256"],
        "provider_protection_sha256": source_data["provider_protection_sha256"],
        "human_clock_evidence_sha256": digest(source / "clock-evidence.sha256"),
        "native_clock_evidence_sha256": digest(native / "clock/clock-evidence.sha256"),
        "native_capture_sha256": digest(summary_path), "human_analysis_wav": "Mono PCM16, scipy resample_poly 3:2. Timing is from original 16 kHz input.",
        "selected_pairs": len(source_data["selected"]), "admitted_pairs": len(source_data["selected"]) - len(omitted),
        **({"matching_word_neighborhoods": True} if matching_word_neighborhoods else {}),
        "directions": Counter(row["direction"] for row in observations),
        "actors": len({row["actor"] for row in observations}), "scripts": len({row["script"] for row in observations}),
        "omissions": omitted, "rows": observations,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--analysis-audio", type=Path)
    parser.add_argument("--matching-word-neighborhoods", action="store_true")
    args = parser.parse_args()
    measure(args.root, args.out, matching_word_neighborhoods=args.matching_word_neighborhoods,
            analysis_audio=args.analysis_audio)
