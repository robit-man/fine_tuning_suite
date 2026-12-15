"""Package separate pronunciation and attack sampling distributions for the matched corpus."""

import json
import math
from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations, groupby
from pathlib import Path

import numpy as np
import soundfile

from audit_opening_breath import digest, read_pinned, words
from package_synthetic_speech import verified_archive

from training_suite.evals.transcription import word_error_counts


def distribution(records, task):
    """Uniform over scripts, then word positions, then the eligible paired variants."""
    groups = defaultdict(lambda: defaultdict(list))
    registered = set()
    for record in records:
        key = (record["family"], record["index"], record["provider"], record["native"])
        if key in registered:
            raise ValueError("Repeated word pairing")
        registered.add(key)
        if record[task + "_eligible"]:
            groups[key[0]][key[1]].append(record)
        record[task + "_weight"] = 0.0
    if not groups:
        raise ValueError("No eligible paired words")
    for positions in groups.values():
        for variants in positions.values():
            for item in variants:
                item[task + "_weight"] = 1 / (len(groups) * len(positions) * len(variants))
    active = [item for item in records if item[task + "_weight"]]
    if not math.isclose(math.fsum(r[task + "_weight"] for r in active), 1.0):
        raise ValueError("Invalid sampling weights")
    return {
        "comparisons": len(active),
        "families": len(groups),
        "word_positions": sum(map(len, groups.values())),
        "provider_positions": len({(r["provider"], r["index"]) for r in active}),
        "native_positions": len({(r["native"], r["index"]) for r in active}),
        "requested_styles": sorted({r["requested_style"] for r in active}),
        "provider_speakers": sorted({r["speaker"] for r in active}),
    }


def index(rows):
    records = []
    for pair in rows:
        provider = pair["provider"]
        native = pair["native"]
        text = pair["text"]
        if (
            pair["split"] != "train"
            or provider["split"] != "train"
            or not provider["synthetic"]
            or pair["family"] != provider["script_family"]
            or text != provider["text"]
        ):
            raise ValueError("Expected matched training prompts")
        agreed = True
        for source, transcripts in (
            (provider, provider["word_clock_transcripts"]),
            (native, native["transcripts"]),
        ):
            exact = all(word_error_counts(text, transcripts[k])[0] == 0 for k in ("whisper", "ctc"))
            if exact != source["lexical_exact_both"]:
                raise ValueError("Incorrect transcript eligibility")
            agreed &= exact
        for i, (token, item) in enumerate(zip(words(text), pair["words"], strict=True)):
            timed = item["provider_span"] is not None and item["native_span"] is not None
            lexical = timed and agreed
            onset = lexical and item["target"] and bool(item["provider_attack"] and item["native_attack"])
            if (
                item["word"] != token
                or item["index"] != i
                or item["timed_both"] != timed
                or item["lexical_eligible"] != lexical
                or item["onset_eligible"] != onset
            ):
                raise ValueError("Paired word index or eligibility changed")
            records.append(
                {
                    "pair_id": pair["id"],
                    "family": pair["family"],
                    "index": i,
                    "word": token,
                    "provider": provider["sha256"],
                    "native": native["sha256"],
                    "requested_style": provider["requested_style"],
                    "speaker": provider["speaker"],
                    "lexical_eligible": lexical,
                    "onset_eligible": onset,
                }
            )
    return records


def openings(root, rows):
    """Compare fixed PCM windows within one speaker and sampling setting across distinct scripts."""
    tracks = {}
    groups = defaultdict(list)
    for row in rows:
        for source in ("native", "provider"):
            take = row[source]
            key = take["sha256"]
            if key in tracks:
                continue
            path = root / take["file"]
            if not path.resolve().is_relative_to(root.resolve()) or digest(path) != key:
                raise ValueError("Unverified opening waveform")
            samples, rate = soundfile.read(path, frames=11520)
            if rate != 24000 or samples.ndim != 1:
                raise ValueError("Expected original mono 24 kHz PCM")
            group = source + "-" + str(take.get("flow_temperature", take.get("speaker")))
            tracks[key] = {"sha256": key, "group": group, "windows": []}
            groups[group].append((row["family"], key, samples))
    report = {}
    for group, clips in groups.items():
        report[group] = []
        for width in (20, 40, 80):
            for start in (0, 400):
                timing = {"start_ms": start, "width_ms": width}
                segments = []
                levels = []
                for family, key, pcm in clips:
                    segment = pcm[start * 24 : (start + width) * 24]
                    level = None
                    if len(segment) == width * 24:
                        level = float(20 * np.log10(max(1e-9, np.sqrt(np.mean(segment**2)))))
                        levels.append(level)
                        if segment.std() > 1e-5:
                            segments.append((family, segment))
                    tracks[key]["windows"].append({**timing, "rms_dbfs": level})
                comparisons = [np.corrcoef(x, z)[0, 1] for (a, x), (b, z) in combinations(segments, 2) if a != b]
                report[group].append(
                    {
                        **timing,
                        "takes": len(levels),
                        "different_text_pairs": len(comparisons),
                        "median_dbfs": float(np.median(levels)) if levels else None,
                        "median_correlation": float(np.median(comparisons)) if comparisons else None,
                    }
                )
    return list(tracks.values()), report


def endings(root, rows):
    from evaluate_native_cue_contract import post_word_audio

    results = {}
    for row in rows:
        for kind in ("native", "provider"):
            take = row[kind]
            key = take["sha256"]
            if key in results:
                continue
            intervals = {w["index"]: w[kind + "_span"] for w in row["words"]}
            tail = post_word_audio(root / take["file"], row["text"], intervals)
            results[key] = {
                "sha256": key,
                "file": take["file"],
                "source": kind,
                "family": row["family"],
                "flow_temperature": take.get("flow_temperature"),
                "lexical_exact_both": take["lexical_exact_both"],
                "post_word": tail,
            }
    groups = {}
    for item in results.values():
        name = item["source"]
        if name == "native":
            name += f"-{item['flow_temperature']:g}"
        group = groups.setdefault(name, {"takes": 0, "measured": 0, "active_200ms": 0, "max_active_s": None})
        group["takes"] += 1
        if item["post_word"] is not None:
            duration = item["post_word"]["active_s"]
            group["measured"] += 1
            group["active_200ms"] += int(duration >= 0.2)
            group["max_active_s"] = max(group["max_active_s"] or 0.0, duration)
    return list(results.values()), groups


def cursor_labels(take):
    """Preserve observed emission counts for each text token, including skipped positions."""
    alignment = take["text_alignment"]
    tokens = alignment["token_ids"]
    positions = alignment["pre_step_cursors"]
    if (
        not positions
        or not tokens
        or len(positions) != take["latent_shape"][0]
        or positions != sorted(positions)
        or min(positions) < 0
        or max(positions) >= len(tokens)
    ):
        raise ValueError("Inconsistent token and emitted frame clocks")
    dwell = [0] * len(tokens)
    for cursor, frames in groupby(positions):
        dwell[cursor] = len(list(frames))
    return {
        "token_ids": tokens,
        "emitted_frames_per_token": dwell,
        "max_dwell": max(dwell),
        "latent_sha256": take["latent_sha256"],
    }


def add_cursors(root, captures, tails, summary):
    expected = [summary["capture_sha256"]]
    if summary.get("first_labels_sha256"):
        expected.append(
            read_pinned(root / "registration.json", summary["registration_sha256"])["original_capture_sha256"]
        )
    if sorted(digest(path) for path in captures) != sorted(expected):
        raise ValueError("Require the exact registered native capture summaries")
    native = {r["sha256"]: r for r in tails if r["source"] == "native"}
    seen = set()
    for path in captures:
        for take in read_pinned(path, digest(path))["rows"]:
            key = take["waveform_sha256"]
            if (
                key not in native
                or key in seen
                or native[key]["file"] != f"native/{take['id']}.wav"
                or not take["native_replay_exact"]
                or take["replay_sha256"] != key
            ):
                raise ValueError("Wrong or repeated native token trace")
            native[key]["cursor"] = cursor_labels(take)
            seen.add(key)
    if seen != native.keys():
        raise ValueError("Missing native token traces")


def package(root, pin, labels_pin, out, captures):
    summary = read_pinned(root / "summary.json", pin)
    labels = root / "paired.jsonl"
    if digest(labels) != labels_pin:
        raise ValueError("Paired labels changed")
    rows = list(map(json.loads, labels.read_text().splitlines()))
    if len(rows) != summary["pairs"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Require all pairs once")
    records = index(rows)
    measurements = {t: distribution(records, t) for t in ("lexical", "onset")}
    if len(records) != summary["reference_words"] or any(
        info["comparisons"] != summary[task + "_eligible"] for task, info in measurements.items()
    ):
        raise ValueError("Changed word counts")
    audio = {}
    for row in rows:
        for name in ("provider", "native"):
            clip = row[name]
            path = clip["file"]
            if (
                Path(path).parent != Path(name)
                or Path(path).suffix != ".wav"
                or audio.setdefault(path, clip["sha256"]) != clip["sha256"]
            ):
                raise ValueError("Unexpected paired recording")
    if len(set(audio.values())) != len(audio) or len(audio) != summary["native_takes"] + summary["provider_takes"]:
        raise ValueError("Required distinct paired audio")
    metadata = {"paired.jsonl": labels.read_bytes(), "summary.json": (root / "summary.json").read_bytes()}
    registrations = {"registration.json": summary["registration_sha256"]}
    if summary.get("first_labels_sha256"):
        registrations["first-registration.json"] = read_pinned(
            root / "registration.json", summary["registration_sha256"]
        )["original_registration_sha256"]
    for name, expected in registrations.items():
        read_pinned(root / name, expected)
        metadata[name] = (root / name).read_bytes()
    starts, opening_summary = openings(root, rows)
    metadata["openings.jsonl"] = "".join(json.dumps(t, allow_nan=False) + "\n" for t in starts).encode()
    tails, groups = endings(root, rows)
    add_cursors(root, captures, tails, summary)
    metadata["endings.jsonl"] = "".join(json.dumps(t, allow_nan=False) + "\n" for t in tails).encode()
    info = {
        "openings": opening_summary,
        "post_word": groups,
        "summary_sha256": pin,
        "paired_sha256": labels_pin,
        "word_comparisons": len(records),
        **measurements,
    }
    metadata["coverage.json"] = (json.dumps(info, indent=2) + "\n").encode()
    metadata["sampling.jsonl"] = "".join(json.dumps(item, allow_nan=False) + "\n" for item in records).encode()
    metadata["README.md"] = b"""# Speech training corpus

All waveforms are original 24 kHz mono PCM16. Keep the entire training corpus out of independent evaluation. Each paired.jsonl row binds one ElevenLabs recording to one native Sophon take by spoken text. Multiple native and provider recordings share texts. Group by family. Requested affect describes generation intent. Perceived affect awaits listening. Native takes can contain artifacts. Flow temperature applies only to the isolated training collector.

Choose lexical_weight for pronunciation or onset_weight for attack comparisons in sampling.jsonl. Each column sums to one. Each eligible script has equal weight, subdivided equally among eligible word positions, then paired variants. Join pair_id to id in paired.jsonl and look up the zero-based index in words. Select each recording at its own aligned interval. The waveforms need separate clocks. Never subtract them sample by sample.

Zero weight retains a miss or a word outside the selected task. Pronunciation requires exact transcripts by both recognizers for both voices, with a supported interval on each. Attack comparisons additionally require a registered target and two measured onsets. An acoustic peak can be a natural consonant. Check coverage.json before fitting. The requested styles shown there only cover eligible material.

The file openings.jsonl retains fixed-window RMS in dBFS with a -180 dB floor. Compare the first 20, 40 and 80 ms with the same widths starting 400 ms later. Coverage gives median sample correlation by speaker or native temperature, excluding shared texts and windows with standard deviation at or below 0.00001. Null means insufficient data. This measures a shared opening pattern. It does not classify speech or justify trimming.

Review endings.jsonl by recording hash. After a 250 ms guard beyond the later final-word alignment, active_s counts 20 ms frames within 25 dB of speech power. An active_200ms count flags examples for review. A null post_word means either endpoint lacked support. Residual activity may include intended expression. Neither a word match nor a low activity count certifies an artifact-free recording.

For native takes, cursor lists the original text token IDs and the number of emitted Talker frames at each reading position. Zero indicates a skipped position. The maximum count describes observed dwell, including long holds when alignment fails. These are generation steps, separate from the PCM word intervals. Use delayed exits as diagnostic examples. Never treat them as intended rhythm or cut audio solely from this label.

Verify the original audio and all metadata with sha256sum -c CONTENTS.sha256 before use.
"""
    verified_archive(root, out, audio, metadata)
    return info


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--summary-sha256", required=True)
    parser.add_argument("--labels-sha256", required=True)
    parser.add_argument("--capture-summary", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            package(args.root, args.summary_sha256, args.labels_sha256, args.out, args.capture_summary), indent=2
        )
    )
