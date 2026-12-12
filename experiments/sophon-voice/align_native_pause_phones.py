"""Derive transcript-aligned phone boundaries from a frozen CTC lattice."""

from collections import Counter
import re

import numpy as np

from audit_opening_breath import words


# Common American-English realizations in the fixed model's IPA inventory.
ALIASES = {
    "AA": "ɑ ɑː a", "AE": "æ a", "AH": "ə ʌ ɐ", "AO": "ɔ ɔː ɑ", "AW": "aʊ",
    "AY": "aɪ", "B": "b", "CH": "tʃ", "D": "d ɾ", "DH": "ð", "EH": "ɛ e",
    "ER": "ɚ ɝ ɜ ɜː", "EY": "eɪ e", "F": "f", "G": "ɡ g", "HH": "h", "IH": "ɪ ᵻ",
    "IY": "i iː", "JH": "dʒ", "K": "k", "L": "l ɫ ɭ", "M": "m", "N": "n", "NG": "ŋ",
    "OW": "oʊ o oː əʊ", "OY": "ɔɪ", "P": "p", "R": "ɹ r", "S": "s", "SH": "ʃ", "T": "t ɾ ʔ",
    "TH": "θ", "UH": "ʊ", "UW": "u uː", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}
BOUNDARY_FEATURES = ("aligned_word_inside", "distance_to_prior_word_end", "distance_to_next_word_start",
                     "word_confidence", "alignment_available")
HORIZON = .16


def pronunciation_dictionary(path):
    lookup = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            fields = line.split(" #", 1)[0].split()
            if len(fields) < 2 or fields[0].startswith((";", "#")):
                continue
            term, *phones = fields
            key = re.sub(r"\(\d+\)$", "", term)
            lookup.setdefault(key, tuple(phone.rstrip("012") for phone in phones))
    return lookup


def best_phone_path(blank, phonemes, sequence):
    """Align one known phone sequence with CTC stay, advance and repeat rules."""
    count = len(sequence)
    states = 2 * count + 1
    if len(blank) < count or not count:
        return None
    emission = np.repeat(blank[:, None], states, axis=1)
    emission[:, 1::2] = phonemes
    emission = np.log(np.clip(emission, 1e-12, 1.))
    allows_skip = np.zeros(states, dtype=bool)
    allows_skip[3::2] = [a != b for a, b in zip(sequence[:-1], sequence[1:], strict=True)]
    traceback = np.zeros((len(blank), states), dtype=np.int8)
    prior = np.full(states, -np.inf)
    prior[0] = 0
    columns = np.arange(states)
    for frame, posterior in enumerate(emission):
        advance = np.r_[-np.inf, prior[:-1]]
        skip = np.where(allows_skip, np.r_[-np.inf, -np.inf, prior[:-2]], -np.inf)
        choices = np.stack((prior, advance, skip))
        move = choices.argmax(axis=0)
        traceback[frame] = move
        prior = choices[move, columns] + posterior
    final_states = prior[-2:]
    state = states - 2 + int(final_states.argmax())
    if not np.isfinite(prior[state]):
        return None
    path = np.zeros(len(blank), dtype=int)
    for frame in range(len(blank) - 1, -1, -1):
        path[frame] = state
        state -= int(traceback[frame, state])
    return path


def word_boundaries(posterior, annotation, dictionary, vocabulary, blank_id, stride, field, rate):
    reference = words(annotation)
    phones_per_word = [dictionary.get(word) for word in reference]
    missing = [word for word, phones in zip(reference, phones_per_word, strict=True) if not phones]
    if missing or not reference:
        return [], {"missing": missing, "status": "unmapped"}
    sequence = sum(phones_per_word, ())
    phone_ids = {symbol: tuple(int(index) for index, item in vocabulary.items()
                               if item in ALIASES.get(symbol, "").split()) for symbol in set(sequence)}
    if any(not group for group in phone_ids.values()):
        return [], {"status": "incompatible_inventory", "missing_phones": sorted(
            symbol for symbol, group in phone_ids.items() if not group
        )}
    lattice = np.column_stack([posterior[:, phone_ids[symbol]].sum(axis=1) for symbol in sequence])
    path = best_phone_path(posterior[:, blank_id], lattice, sequence)
    if path is None:
        return [], {"status": "unreachable"}
    times = (np.arange(len(posterior)) * stride + (field - 1) / 2) / rate
    words_found, confidence, consumed = [], [], 0
    for word, phonemes in zip(reference, phones_per_word, strict=True):
        waves = [np.flatnonzero(path == 2 * column + 1) for column in range(consumed, consumed + len(phonemes))]
        if any(not len(wave) for wave in waves):
            return [], {"status": "incomplete"}
        peaks = [float(np.max(lattice[wave, consumed + j])) for j, wave in enumerate(waves)]
        confidence.extend(peaks)
        start = float(times[waves[0][0]] - stride / (2 * rate))
        end = float(times[waves[-1][-1]] + stride / (2 * rate))
        words_found.append((word, start, end, min(peaks)))
        consumed += len(phonemes)
    return words_found, {"status": "aligned", "words": len(words_found), "phones": len(sequence),
                         "median_phone_posterior": float(np.median(confidence))}


def boundary_statistics(spans, positions):
    output = np.zeros((len(positions), len(BOUNDARY_FEATURES)))
    if not spans:
        return output
    for i, point in enumerate(positions):
        covering = [row[3] for row in spans if row[1] <= point <= row[2]]
        before = [row[2] for row in spans if row[2] < point]
        after = [row[1] for row in spans if row[1] > point]
        prev_gap = min(HORIZON, point - max(before)) if before else HORIZON
        next_gap = min(HORIZON, min(after) - point) if after else HORIZON
        output[i] = [float(bool(covering)), prev_gap / HORIZON, next_gap / HORIZON, max(covering, default=0.), 1.]
    return output
