"""Compare word-linear and phone-aligned supervision on the same native mel frames."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from admit_whisper_word_pairs import supported_words
from align_native_pause_phones import ALIASES, best_phone_path, pronunciation_dictionary
from audit_opening_breath import digest, read_pinned, write_json
from fit_paired_whisper_mel import HOP_SECONDS, Pair, batch, fit, mel_error, verified_file
from join_icsi_breath_codec_targets import full_frames


MIN_PHONE_PEAK = .35
MIN_CHARACTER_PEAK = .50
MIN_CASE_FRACTION = .85
MIN_FRAME_FRACTION = .45


def read_manifest(path, checksums):
    for entry in checksums.read_text().splitlines():
        expected, original = entry.split(maxsplit=1)
        if Path(original).resolve() == path.resolve():
            return read_pinned(path, expected)
    raise ValueError(f"Missing pinned evidence for {path}")


def phone_centers(posterior, times, span, phones, symbols, blank):
    """Find confidently observed same-phone anchors inside an independently located word."""
    start, stop = span
    portion = posterior[np.searchsorted(times, start):np.searchsorted(times, stop)]
    minimum = len(phones) + sum(a == b for a, b in zip(phones[:-1], phones[1:], strict=True))
    if len(portion) < minimum:
        return None
    signal = np.column_stack([portion[:, symbols[phone]].sum(-1) for phone in phones])
    best = best_phone_path(portion[:, blank], signal, phones)
    if best is None:
        return None
    centers = []
    first = np.searchsorted(times, start)
    for i in range(len(phones)):
        chosen = np.flatnonzero(best == 2 * i + 1)
        weights = signal[chosen, i]
        if not len(chosen) or weights.max() < MIN_PHONE_PEAK:
            return None
        centers.append(float(np.average(times[first + chosen], weights=weights)))
    if any(left >= right for left, right in zip((start, *centers), (*centers, stop), strict=True)):
        return None
    return np.asarray([start, *centers, stop])


def interpolate(mel, positions):
    frames = (torch.from_numpy(positions) / HOP_SECONDS - .5).clamp(0, mel.shape[-1] - 1)
    lower, upper = frames.floor().long(), frames.ceil().long()
    return torch.lerp(mel[:, lower], mel[:, upper], (frames - lower).float())


def character_centers(row, word, clocks):
    """Read the original CTC glyph sequence and retain times supported by both word clocks."""
    raw = clocks["ctc"]
    items = [glyph for glyph in row["character_spans"]
             if glyph["start_s"] >= raw["start_s"] and glyph["end_s"] <= raw["end_s"]]
    if "".join(item["character"].casefold() for item in items).replace("’", "'") != word:
        return {}
    low, high = clocks["start_s"], clocks["end_s"]
    centers = {}
    for index, glyph in enumerate(items):
        position = (glyph["start_s"] + glyph["end_s"]) / 2
        if low < position < high and glyph["posterior_peak"] >= MIN_CHARACTER_PEAK:
            centers[index] = position
    return centers


def original_character_rows(root, pairs, capture, stock, characters):
    sources = {}
    registration = read_pinned(root / "registration.json", capture["registration_sha256"])
    for bank in registration["sources"]:
        proof = bank["ctc"]
        source = read_pinned(Path(proof["path"]), proof["sha256"])
        if any(source[key] != characters[key] for key in ("aligner_sha256", "device", "compute_dtype")):
            raise ValueError("Character clocks must use the same recognizer and precision")
        sources[bank["bank"]] = {entry["parent"]: entry for entry in source["rows"]}
    if any(stock[key] != characters[key] for key in ("aligner_sha256", "device", "compute_dtype")):
        raise ValueError("Character clocks must reproduce the native stock recognizer")
    native = {entry["parent"]: entry for entry in stock["rows"]}
    enrolled = {item["id"]: item for item in registration["pairs"]}
    new = {entry["parent"]: entry for entry in characters["rows"]}
    if len(new) != len(characters["rows"]) or len(new) != 3 * len(pairs):
        raise ValueError("Character capture must cover exactly the three arms per fitting pair")
    for index in pairs:
        case = enrolled[index["id"]]
        original = {"stock": native[f'{index["id"]}-neutral-code_only'], **{
            key: sources[case["bank"]][case["takes"][key]["source_take"]]
            for key in ("neutral", "whisper")}}
        for key, expected in original.items():
            measured = new[f'{index["id"]}-{key}']
            if any(expected[field] != measured[field] for field in ("hash", "decoded", "word_spans", "seconds")):
                raise ValueError(f"Repeat CTC results differ for {measured['parent']}")
    return new


def center(values):
    return values - values.mean(dim=-2, keepdim=True)


def target(stock, neutral, directed):
    return center(stock) + center(directed - neutral)


def load_original_mels(root, paired):
    return load_file(verified_file(root, paired["mel"], paired["mel_sha256"]))["speech_feat"][0].T


def load_pairs(root, receipts, clock_path, clock, dictionary=None):
    corpus = read_manifest(root / "e2-learning/manifest.json", root / "e2-learning/evidence.sha256")
    capture = read_manifest(root / "rendered.json", root / "render-evidence.sha256")
    if corpus["render_sha256"] != digest(root / "rendered.json"):
        raise ValueError("Original mel, stock words and phone evidence must use the same capture")
    capture_rows = {row["id"]: row for row in capture["rows"]}
    ctc = read_manifest(root / "ctc/summary.json", receipts)
    ctc_rows = {row["parent"]: row for row in ctc["rows"]}
    whisper_rows = {}
    for shard in range(4):
        reference = read_manifest(root / f"whisper-{shard}-score.json", receipts)
        for item in reference["rows"]:
            if item["id"] in whisper_rows:
                raise ValueError(f"Repeated clock input {item['id']}")
            whisper_rows[item["id"]] = item
    expected_ids = {f"{pair['id']}-{arm}" for pair in corpus["pairs"] for arm in ("neutral", "whisper", "stock")}
    if ctc_rows.keys() != whisper_rows.keys():
        raise ValueError("Alignment must account for all paired fitting inputs")
    if dictionary is None:
        character_rows = original_character_rows(root, corpus["pairs"], capture, ctc, clock)
    else:
        phone_rows = {row["id"]: row for row in clock["rows"]}
        if (clock["capture_sha256"] != corpus["render_sha256"] or expected_ids != phone_rows.keys()
                or len(phone_rows) != len(clock["rows"])):
            raise ValueError("Phone captures must match the original native input hashes")
        symbols = {phone: tuple(clock["vocabulary"][alias] for alias in names.split()
                                if alias in clock["vocabulary"]) for phone, names in ALIASES.items()}
    pairs = []
    for sampled, pair in enumerate(corpus["pairs"], 1):
        key = pair["id"]
        stock_ctc = ctc_rows[f"{key}-neutral-code_only"]
        stock_whisper = whisper_rows[f"{key}-neutral-code_only"]
        stock_take = capture_rows[f"{key}-neutral"]["arms"]["code_only"]
        expected_hashes = {"stock": stock_take["sha256"], **{
            arm: pair["inputs"][arm]["source_sha256"] for arm in ("neutral", "whisper")}}
        if stock_ctc["hash"] != stock_whisper["input_sha256"] or stock_ctc["hash"] != expected_hashes["stock"]:
            raise ValueError(f"Word clocks used different stock audio for {key}")
        words = supported_words(capture_rows[f"{key}-neutral"]["text"], stock_ctc, stock_whisper)
        if dictionary is not None:
            posterior, times = {}, {}
            for arm in ("stock", "neutral", "whisper"):
                item = phone_rows[f"{key}-{arm}"]
                if item["audio_sha256"] != expected_hashes[arm]:
                    raise ValueError(f"Phone evidence used different source audio for {key}-{arm}")
                posterior[arm] = load_file(verified_file(clock_path.parent, item["file"], item["sha256"]))["posterior"].numpy()
                times[arm] = (np.arange(item["frames"]) * clock["stride"] + (clock["field"] - 1) / 2) / clock["rate"]
        source = pair["inputs"]["neutral"]
        stock_mel = load_file(verified_file(root, source["conditioning"], source["conditioning_sha256"]))["code_only_mel"][0]
        neutral, directed = (load_original_mels(root, pair["inputs"][arm]) for arm in ("neutral", "whisper"))
        frame_count = stock_mel.shape[-1]
        reference = center(stock_mel)
        desired = {name: reference.clone() for name in ("aligned", "word")}
        support = torch.zeros(frame_count, dtype=torch.bool)
        counts = Counter()
        for word in pair["word_anchors"]:
            index = word["word_index"]
            if index not in words:
                counts["native_word_unconfirmed"] += 1
                continue
            raw = {"stock": words[index], "neutral": word["neutral"], "whisper": word["directed"]}
            spans = {arm: tuple(bound[key] for key in ("start_s", "end_s")) for arm, bound in raw.items()}
            frames = np.flatnonzero(full_frames(spans["stock"], 0, frame_count, HOP_SECONDS))
            if not len(frames):
                counts["native_word_short"] += 1
                continue
            counts["word_linear_frames"] += len(frames)
            if dictionary is None:
                centers = {arm: character_centers(character_rows[f"{key}-{arm}"], word["word"], raw[arm])
                           for arm in spans}
                shared = sorted(set.intersection(*(set(locations) for locations in centers.values())))
                if not shared:
                    counts["character_alignment_unconfirmed"] += 1
                    continue
                counts["common_characters"] += len(shared)
                anchors = {arm: [spans[arm][0], *(centers[arm][i] for i in shared), spans[arm][1]] for arm in spans}
            else:
                phones = dictionary.get(word["word"])
                if phones is None or not all(symbols.get(phone) for phone in phones):
                    counts["pronunciation_unavailable"] += 1
                    continue
                anchors = {arm: phone_centers(posterior[arm], times[arm], spans[arm], phones, symbols, clock["blank"])
                           for arm in spans}
                if any(value is None for value in anchors.values()):
                    counts["phone_alignment_unconfirmed"] += 1
                    continue
            if support[frames].any():
                raise ValueError(f"Overlapping native word support in {key}")
            native_times = (frames + .5) * HOP_SECONDS
            for method in ("aligned", "word"):
                clocks = anchors if method == "aligned" else spans
                aligned_neutral = np.interp(native_times, clocks["stock"], clocks["neutral"])
                aligned_whisper = np.interp(native_times, clocks["stock"], clocks["whisper"])
                desired[method][:, frames] = target(stock_mel[:, frames], interpolate(neutral, aligned_neutral),
                                                   interpolate(directed, aligned_whisper))
            support[frames] = True
            counts["aligned_words"] += 1
            counts["aligned_frames"] += len(frames)
        paired = {method: Pair(key, pair["actor"], pair["script"], reference, values, reference, support)
                  for method, values in desired.items()}
        pairs.append((pair, paired, counts))
        print(f"Aligned target pairs {sampled}/{len(corpus['pairs'])}", flush=True)
    return pairs


@torch.no_grad()
def score(model, actual):
    stock, gold, support, _ = batch(actual)
    if model is None:
        return float(mel_error(stock, gold, support))
    guess = stock + center(model.residual(stock))
    for cut in (1, 5, stock.shape[-1] // 2):
        torch.testing.assert_close(stock[..., :cut] + center(model.residual(stock[..., :cut])),
                                   guess[..., :cut], atol=2e-6, rtol=1e-5)
    assert model(stock, 0.) is stock
    return float(mel_error(guess, gold, support))


def run(args):
    torch.set_num_threads(2)
    dictionary = None
    if args.characters:
        clock_path, clock_hash, kind = args.characters, args.characters_sha256, "character"
    else:
        clock_path, clock_hash, kind = args.lattices, args.lattices_sha256, "phone"
        dictionary_pin = read_pinned(args.dictionary_manifest, args.dictionary_manifest_sha256)
        if digest(args.dictionary) != dictionary_pin["sha256"]:
            raise ValueError("Pronunciation dictionary changed")
        dictionary = pronunciation_dictionary(args.dictionary)
    teacher = read_pinned(clock_path, clock_hash)
    pairs = load_pairs(args.root, args.root / "score-evidence.sha256", clock_path, teacher, dictionary)
    counts = sum((row[2] for row in pairs), Counter())
    available = [row for row in pairs if row[2]["aligned_frames"]]
    coverage = len(available) >= MIN_CASE_FRACTION * len(pairs) and (
        counts["aligned_frames"] >= MIN_FRAME_FRACTION * counts["word_linear_frames"])
    actors = sorted({row[0]["actor"] for row in pairs})
    args.out.mkdir(mode=0o700)
    folds = {}
    for actor in actors:
        training = [paired for pair, paired, _ in available if pair["actor"] != actor]
        held = [paired["aligned"] for pair, paired, _ in available if pair["actor"] == actor]
        if not training or not held:
            folds[actor] = {"training_pairs": len(training), "held_pairs": len(held), "passed": False}
            continue
        stock = score(None, held)
        errors = {method: score(fit([row[method] for row in training], args.seed, f"{actor}-{method}"), held)
                  for method in ("word", "aligned")}
        folds[actor] = {
            "training_pairs": len(training), "held_pairs": len(held), "stock_mae": stock,
            "word_mae": errors["word"], "aligned_mae": errors["aligned"],
            "passed": errors["aligned"] < min(errors["word"], stock),
        }
    passed = bool(coverage and all(fold["passed"] for fold in folds.values()))
    if passed:
        model = fit([paired["aligned"] for _, paired, _ in available], args.seed, "all fitting readers")
        save_file(model.state_dict(), args.out / "mel-fit.safetensors")
    write_json(args.out / "fit.json", {
        "scope": "Original native stock and dual-clock alignment. Fitting evidence only.",
        "alignment": kind, "clock_sha256": clock_hash,
        "dictionary_sha256": dictionary_pin["sha256"] if dictionary is not None else None,
        "pairs": len(pairs), "pairs_with_support": len(available), "coverage": dict(counts),
        "coverage_gate": coverage, "minimum_case_fraction": MIN_CASE_FRACTION,
        "minimum_frame_fraction": MIN_FRAME_FRACTION,
        "minimum_anchor_peak": MIN_PHONE_PEAK if dictionary is not None else MIN_CHARACTER_PEAK,
        "folds": folds, "passed": passed,
        "cases": [{"id": pair["id"], "actor": pair["actor"], "script": pair["script"], "coverage": hits}
                  for pair, _, hits in pairs],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    clocks = parser.add_mutually_exclusive_group(required=True)
    clocks.add_argument("--lattices", type=Path)
    clocks.add_argument("--characters", type=Path)
    for name in ("dictionary", "dictionary-manifest"):
        parser.add_argument(f"--{name}", type=Path)
    for name in ("lattices-sha256", "characters-sha256", "dictionary-manifest-sha256"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()
    if args.characters and not args.characters_sha256:
        parser.error("--characters requires --characters-sha256")
    if args.lattices and not all((args.lattices_sha256, args.dictionary, args.dictionary_manifest,
                                  args.dictionary_manifest_sha256)):
        parser.error("--lattices requires its checksum and the pinned pronunciation dictionary")
    run(args)
