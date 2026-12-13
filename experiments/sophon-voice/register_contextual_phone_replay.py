"""Register matched human codec edits on independently located native vowels."""

from argparse import ArgumentParser
from itertools import pairwise
from math import ceil
from pathlib import Path

from audit_opening_breath import digest, write_json
from score_contextual_shared_eval import pinned

CLOCKS = ("ctc", "whisper")
CODE_SECONDS = .04


def phone_centers(observation, metadata, phones):
    beginning = observation["interval_s"][0]
    rate, stride, field = (metadata[key] for key in ("rate", "stride", "field"))
    offset = (field - 1) / 2
    first = ceil((beginning * rate - offset) / stride)
    centers = [((first + (left + right) / 2) * stride + offset) / rate for left, right in phones["phone_frames"]]
    if len(centers) != len(phones["phones"]) or any(a >= b for a, b in pairwise(centers)):
        raise ValueError("The phone lattice must locate a strictly ordered pronunciation")
    return centers


def variant(group, sequence):
    matches = [phones for phones in group if [phone.rstrip("012") for phone in phones] == sequence]
    if len(matches) != 1:
        raise ValueError("The recorded phone sequence does not select a unique dictionary stress variant")
    return matches[0]


def vowel_intervals(observation, metadata, hypothesis, voiced_indices):
    centers = phone_centers(observation, metadata, hypothesis)
    low, high = observation["interval_s"]
    boundaries = [low, *((a + b) / 2 for a, b in pairwise(centers)), high]
    return [(boundaries[index], boundaries[index + 1]) for index in voiced_indices]


def intersect(intervals):
    start = max(interval[0] for interval in intervals)
    stop = min(interval[1] for interval in intervals)
    return (start, stop) if start < stop else None


def code_slots(interval, count):
    start, stop = interval
    return [slot for slot in range(count) if start <= (slot + .5) * CODE_SECONDS < stop]


def transfer(position, original, human, available):
    center = (position + .5) * CODE_SECONDS
    first, last = original
    ratio = (center - first) / (last - first)
    low, high = human
    expected = low + ratio * (high - low)
    return min(available, key=lambda slot: (abs((slot + .5) * CODE_SECONDS - expected), slot))


def plan_row(native, human, clip, capture, codec, clocks, *, preserve_supported=False):
    row = {"id": native["case"], "human_case": human["case"], "focus": native["focus"], "role": native["role"],
           "source_pcm_sha256": native["audio_sha256"], "human_codec_sha256": codec["feature_sha256"],
           "human_codec_file": codec["feature_file"], "edits": []}
    if human["consensus"] != "target" or native["consensus"] not in ("target", "other"):
        return {**row, "status": "unverified_phone_consensus"}
    supported = native["consensus"] == "target"
    if supported and not preserve_supported:
        return {**row, "status": "original_already_supported"}

    variants = clip["dictionary_candidates_by_primary_position"]
    target_role = int(human["role"] == "verb")
    realized, wanted, alternatives, source_windows, target_windows = [], [], [], [], []
    native_hypothesis = "target" if supported else "other"
    native_role = target_role if supported else 1 - target_role
    for clock in CLOCKS:
        old, new = native["clocks"][clock], human["clocks"][clock]
        old_phone, new_phone = old["hypotheses"][native_hypothesis], new["hypotheses"]["target"]
        realized.append(variant(variants[native_role], old_phone["phones"]))
        wanted.append(variant(variants[target_role], new_phone["phones"]))
        alternatives.append(variant(variants[1 - target_role], old["hypotheses"]["other"]["phones"])
                            if supported else realized[-1])
        source_windows.append(old["interval_s"])
        target_windows.append(new["interval_s"])
    if (realized[0] != realized[1] or wanted[0] != wanted[1] or alternatives[0] != alternatives[1]
            or len(alternatives[0]) != len(wanted[0]) or (supported and realized[0] != wanted[0])):
        return {**row, "status": "incompatible_phone_sequences"}
    original, target = realized[0], wanted[0]
    alternative = alternatives[0]
    # A correct native reading uses the intended vowel clock at the same contrast position.
    positions = [index for index, (a, b) in enumerate(zip(alternative, target, strict=True)) if a != b]
    if not positions or any(alternative[i][-1] not in "012" or target[i][-1] not in "012" for i in positions):
        return {**row, "status": "not_a_vowel_only_contrast"}

    native_word, human_word = intersect(source_windows), intersect(target_windows)
    if native_word is None or human_word is None:
        return {**row, "status": "no_common_word_window"}
    native_vowels, human_vowels = [], []
    for clock in CLOCKS:
        old, new = native["clocks"][clock], human["clocks"][clock]
        native_vowels.append(vowel_intervals(old, clocks["stock"], old["hypotheses"][native_hypothesis], positions))
        human_vowels.append(vowel_intervals(new, clocks["human"], new["hypotheses"]["target"], positions))
    count, remainder = divmod(capture["replay_samples"], 960)
    if remainder:
        raise ValueError("Exact native PCM differs from the 40 ms speech-code grid")
    human_slots = codec["common_word_codes"]
    edits, excluded = [], []
    for index, native_bounds, human_bounds in zip(positions, zip(*native_vowels), zip(*human_vowels), strict=True):
        native_vowel, human_vowel = intersect(native_bounds), intersect(human_bounds)
        if native_vowel is None or human_vowel is None:
            excluded.append({"phone_index": index, "reason": "no_common_vowel_window"})
            continue
        stock = code_slots(native_vowel, count)
        allowed = sorted(set(code_slots(human_vowel, codec["codes"])) & set(human_slots))
        if not stock or not allowed:
            excluded.append({"phone_index": index, "reason": "no_common_vowel_code"})
            continue
        aligned = {"phone_index": index, "stock_phone": original[index], "human_phone": target[index],
                   "native_interval_s": native_vowel, "human_interval_s": human_vowel, "native_codes": stock,
                   "phone_aligned_codes": [transfer(pos, native_vowel, human_vowel, allowed) for pos in stock],
                   "word_aligned_codes": [transfer(pos, native_word, human_word, human_slots) for pos in stock]}
        if supported:
            aligned["alternative_phone"] = alternative[index]
        edits.append(aligned)
    admitted = "preservation_registered" if supported else "registered"
    return {**row, "status": admitted if edits else "no_admitted_vowels", "edits": edits, "excluded_vowels": excluded}


def register(args):
    work = args.work.resolve()
    native_root = work / "native-clocks"
    native = pinned(native_root / "acoustic-results.json", native_root / "measurement.sha256")
    human = pinned(work / "acoustic-results.json", work / "acoustic-results.sha256")
    raw = pinned(work / "native/summary.json", work / "native-capture.sha256")
    codecs = pinned(work / "codec-targets/summary.json", work / "codec-results.sha256")
    catalog = pinned(work / "registration.json", work / "acoustic-capture.sha256")
    captured = {row["id"]: row for row in raw["rows"]}
    heard = {row["case"]: row for row in human["observations"]}
    clips = {row["case"]: row for row in catalog["cases"]}
    new_clocks = pinned(native_root / "phones/lattices.json", native_root / "acoustic-capture.sha256")
    human_clocks = pinned(work / "phones/lattices.json", work / "acoustic-capture.sha256")
    keys = {row["case"].replace("_", "-"): row["case"] for row in codecs["rows"].values()}
    if (set(captured) != set(keys) or {row["case"] for row in native["observations"]} != set(keys)
            or raw["completed"] != len(keys) or raw["replay_exact"] != len(keys)):
        raise ValueError("The replay plan requires every admitted training recording in both clocks")
    clocks = {"stock": new_clocks, "human": human_clocks}
    rows = []
    for row in native["observations"]:
        key, source = row["case"], keys[row["case"]]
        source_audio = clips[source]["sha256"]
        if (row["audio_sha256"] != captured[key]["waveform_sha256"] or heard[source]["audio_sha256"] != source_audio
                or codecs["rows"][source]["source_audio_sha256"] != source_audio
                or any(row[field] != heard[source][field] for field in ("focus", "role", "reader"))):
            raise ValueError(f"Original, acoustic and human codec target receipts disagree for {key}")
        rows.append(plan_row(row, heard[source], clips[source], captured[key], codecs["rows"][source], clocks,
                             preserve_supported=args.preserve_supported))
    output = {"scope": "Training-only vowel-code comparison on the original native emission clock",
              "native_summary_sha256": digest(work / "native/summary.json"),
              "human_acoustics_sha256": digest(work / "acoustic-results.json"),
              "native_acoustics_sha256": digest(native_root / "acoustic-results.json"), "rows": rows}
    if args.preserve_supported:
        output["preserve_supported"] = True
    write_json(args.out, output)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--preserve-supported", action="store_true",
                     help="Also register independently aligned vowels for correct original readings")
    register(cli.parse_args())
