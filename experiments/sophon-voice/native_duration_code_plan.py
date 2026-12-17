"""Construct monotone native-code time targets with protected word boundaries."""
from collections import Counter
from math import ceil, floor

import numpy as np

from prepare_talker_codec_alignment import emitted_codes, minimum_talker_frames


CODE_SECONDS = .04


def interior_codes(interval, count):
    """Only edit complete code cells strictly inside an independently supported word."""
    if interval is None:
        return []
    left, right = interval
    start = max(1, ceil(left / CODE_SECONDS) + 1)
    stop = min(count - 1, floor(right / CODE_SECONDS) - 1)
    return list(range(start, stop))


def nonadjacent_minimum(indices, costs, count):
    """Select the minimum-cost exact number of nonadjacent removals."""
    # State is (count, last selected position) -> (cost, selected positions).
    states = {(0, False): (0., ())}
    previous = None
    for i in indices:
        following = {}
        for (used, selected), value in states.items():
            possibilities = [((used, False), value)]
            if used < count and (not selected or previous + 1 != i):
                possibilities.append(((used + 1, True), (value[0] + costs[i], (*value[1], i))))
            for key, candidate in possibilities:
                if key not in following or candidate < following[key]:
                    following[key] = candidate
        states = following
        previous = i
    valid = [value for (used, _), value in states.items() if used == count]
    return min(valid)[1] if valid else None


def allocate(words, actual_count):
    """Find an exactly representable native-frame length and signed word edits.

    Keep all unsupported word and gap cells untouched. The integer objective is
    measured time error, with a separate term for total word-duration error.
    """
    states = {0: (0., ())}
    desired_total = sum(word['target_codes'] for word in words)
    for word in words:
        desired = word['target_codes']
        eligible = word['eligible']
        limit = min(len(eligible) if desired >= 0 else (len(eligible) + 1) // 2, ceil(abs(desired)) + 1)
        if not desired:
            limit = 0
        changes = range(0, limit + 1) if desired >= 0 else range(-limit, 1)
        next_states = {}
        for total, (error, edits) in states.items():
            for delta in changes:
                key = total + delta
                candidate = (error + (delta - desired)**2, (*edits, delta))
                if key not in next_states or candidate < next_states[key]:
                    next_states[key] = candidate
        states = next_states
    feasible = []
    for delta, (error, edits) in states.items():
        count = actual_count + delta
        if count > 0 and emitted_codes(minimum_talker_frames(count)) == count:
            feasible.append((error + (delta - desired_total)**2, abs(delta), edits, count))
    if not feasible:
        raise ValueError('The original native code length must remain representable')
    _, _, edits, count = min(feasible)
    return count, edits


def spectral_cost(conditioning, residual):
    """Prefer stable acoustic interiors for code insertion or removal."""
    if conditioning.shape != residual.shape or conditioning.ndim != 2 or conditioning.shape[0] % 2:
        raise ValueError('Expected matching original 20 ms conditioning and residual rows')
    frames = np.column_stack((conditioning, residual))
    features = frames.reshape(len(frames)//2, 2, -1).mean(axis=1)
    features = (features-features.mean(axis=0))/features.std(axis=0).clip(.1)
    distance = ((features[1:]-features[:-1])**2).mean(axis=1)
    cost = np.r_[np.inf, distance[:-1]+distance[1:], np.inf]
    return cost


def plan(observations, original_frames, conditioning, residual):
    count = emitted_codes(original_frames)
    if len(conditioning) != count*2:
        raise ValueError('Original native code and 20 ms clocks disagree')
    # Remove overlapping ownership rather than giving either adjacent word a
    # clock cell that is ambiguously aligned by independent recognizers.
    words = []
    ownership = Counter()
    for item in observations:
        eligible = interior_codes(item['native_overlap_s'], count) if item['consensus_ms'] is not None else []
        ownership.update(eligible)
        desired = (item['consensus_ms'] or 0.)/(1000.*CODE_SECONDS) if item['native_overlap_s'] is not None else 0.
        words.append({**item, 'eligible': eligible, 'target_codes': desired})
    for word in words:
        word['eligible'] = [i for i in word['eligible'] if ownership[i] == 1]
    # Each word span is contiguous except where ambiguous alignment is excluded.
    # Calculate actual nonadjacent deletion capacity for any remaining pieces.
    for word in words:
        if word['target_codes'] < 0:
            eligible = word['eligible']
            maximum = 0
            last = -2
            for i in eligible:
                if i > last + 1:
                    maximum += 1
                    last = i
            # Non-adjacent capacity is at least ceil(n/2), so the optimizer's
            # conservative bound remains feasible even for disjoint intervals.
            if maximum < (len(eligible)+1)//2:
                raise ValueError('Unexpected native code interval topology')
    target_count, changes = allocate(words, count)
    scores = spectral_cost(conditioning, residual)
    repetitions = np.ones(count, dtype=np.int64)
    for word, delta in zip(words, changes, strict=True):
        if delta > 0:
            chosen = tuple(sorted(word['eligible'], key=lambda i: (scores[i], i))[:delta])
        elif delta < 0:
            chosen = nonadjacent_minimum(word['eligible'], scores, -delta)
            if chosen is None:
                raise ValueError('Allocated deletion has no feasible protected code path')
        else:
            chosen = ()
        for i in chosen:
            repetitions[i] += 1 if delta > 0 else -1
        word.update(allocated_codes=delta, allocated_ms=delta*CODE_SECONDS*1000., edited_codes=list(chosen))
    code_map = np.repeat(np.arange(count), repetitions)
    target_frames = minimum_talker_frames(target_count)
    if len(code_map) != target_count or code_map[0] != 0 or code_map[-1] != count-1 or not np.all(np.diff(code_map) >= 0):
        raise ValueError('Retimed code map violates the emitted native clock')
    if target_count == count and np.array_equal(code_map, np.arange(count)):
        frame_map = np.arange(original_frames, dtype=float)
    else:
        source_slots = np.flatnonzero(np.arange(original_frames*4)%26 != 25)
        target_slots = np.flatnonzero(np.arange(target_frames*4)%26 != 25)
        source_frames = source_slots[code_map]//4
        frame_map = np.asarray([source_frames[target_slots//4==i].mean() for i in range(target_frames)])
    return {'code_map':code_map.tolist(), 'frame_map':frame_map.tolist(), 'target_codes':target_count,
            'target_frames':target_frames, 'source_codes':count, 'source_frames':original_frames,
            'requested_supported_word_delta_ms':sum(word['target_codes'] for word in words)*CODE_SECONDS*1000.,
            'represented_delta_ms':(target_count-count)*CODE_SECONDS*1000., 'words':words,
            'edited_cells':int(np.abs(repetitions-1).sum())}
