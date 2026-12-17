"""Measure actual provider-code teacher fidelity, preserving every registered pair."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_voiced_grain import inventory
from compare_native_expression import verified_word_clocks, word_catalog
from package_expression_returns import word_voice
from score_native_audibility import evaluate


AXES = ('pitch_st', 'hnr_db', 'ctc_log_duration', 'whisper_log_duration')
# Physical minimum changes for reliable directional supervision (not release gates).
MEANINGFUL = np.array([.5, 1., .10, .10])


def load(path):
    return read_pinned(path, digest(path))


def provider_clocks(root):
    evidence = {}
    for line in (root / 'labeled-evidence.sha256').read_text().splitlines():
        checksum, path = line.split('  ', 1)
        path = Path(path)
        if not path.resolve().is_relative_to(root.resolve()) or digest(path) != checksum:
            raise ValueError('Changed original provider ASR source evidence')
        evidence[path] = checksum
    ctc_path, whisper_path = root / 'ctc/summary.json', root / 'whisper.json'
    a = read_pinned(ctc_path, evidence[ctc_path])
    b = read_pinned(whisper_path, evidence[whisper_path])
    if (a['input_sha256'] != evidence[root / 'ctc-input.json'] or b['catalog_sha256'] != evidence[root / 'whisper-input.json']
            or a['device'] != 'cpu' or b['device'] != 'cpu' or b['temperature_fallback']):
        raise ValueError('Provider clocks changed independent recognition configuration')
    return ({row['parent']: row for row in a['rows']}, {row['id']: row for row in b['rows']})


@lru_cache(maxsize=600)
def measures(path, checksum, packed_spans):
    import json

    anchors = json.loads(packed_spans)
    sound = inventory(Path(path), checksum)
    result = {}
    for index, anchor in anchors.items():
        acoustic = word_voice(sound, anchor)
        ctc = anchor['ctc']['end_s'] - anchor['ctc']['start_s']
        whisper = anchor['whisper'][1] - anchor['whisper'][0]
        result[int(index)] = [12 * np.log2(acoustic['median_f0_hz']) if acoustic else None,
                              acoustic['hnr_median_db'] if acoustic else None,
                              np.log(ctc) if ctc > 0 else None, np.log(whisper) if whisper > 0 else None]
    return result, sound['duration_s']


def acoustic_wav(path, checksum, spans):
    import json
    return measures(path, checksum, json.dumps(spans, sort_keys=True))


def evaluate_teachers(root):
    registration = load(root / 'registration.json')
    capture = read_pinned(root / 'capture/summary.json', digest(root / 'capture/summary.json'))
    if capture['registration_sha256'] != digest(root / 'registration.json'):
        raise ValueError('Provider teacher render and registration mismatch')
    plan = load(root / 'lexical/plan.json')
    words_evidence = load(root / 'lexical/decision.json')
    identity = load(root / 'speaker.json')
    variation = load(root / 'native-voice-variation.json')
    attribution = load(root / 'voice-attribution.json')
    if attribution['capture_sha256'] != digest(root / 'capture/summary.json'):
        raise ValueError('Provider voice attribution belongs to another capture')
    attribution_by_id = {row['id']: row for row in attribution['rows']}
    plan_pin = digest(root / 'lexical/plan.json')
    if words_evidence['plan_sha256'] != plan_pin or identity['plan_sha256'] != plan_pin:
        raise ValueError('Native provider teacher word and speaker evaluations mismatch')
    by_id = {row['id']: row for row in capture['rows']}
    target = {row['id']: row['target'] for row in plan['members']}
    speaker = {row['id']: row for row in identity['rows']}
    archives = {'new': root / 'lexical'} if plan['new_unique_wavs'] else {}
    for key, item in plan['archives'].items():
        path = Path(item['root'])
        if digest(path / 'clock-evidence.sha256') != item['pin']:
            raise ValueError('Native archive word evidence changed')
        archives[key] = path
    clocks = {key: verified_word_clocks(path, word_catalog(path)) for key, path in archives.items()}
    absolute = {key: {row['id']: row for row in evaluate(path)['rows']} for key, path in archives.items()}
    source_archive = {}
    source_measurements, teacher_measurements, teachers = {}, {}, {}
    # Identity is assessed relative to the measured native same-voice variability
    # (fitting-only original scripts), not a guessed cross-speaker threshold.
    thresholds = {axis: variation['variation'][axis]['p10'] - .01 for axis in ('cam', 'ecapa')}
    for name, row in by_id.items():
        source = Path(row['source'])
        parent = source.parent.parent
        if parent not in source_archive:
            source_archive[parent] = provider_clocks(parent)
        a, b = source_archive[parent]
        if digest(source) != row['sha256'] or row['sha256'] != a[name]['hash'] or row['sha256'] != b[name]['input_sha256']:
            raise ValueError(f'Changed provider source clocks: {name}')
        anchors = supported_words(row['text'], a[name], b[name])
        source_measurements[name] = acoustic_wav(str(source), row['sha256'], anchors)
        if row['status'] != 'captured':
            teachers[name] = {'id': name, 'partition': row['partition'], 'qualified': False, 'reason': row['reason']}
            continue
        entry = target[name]
        audio = absolute[entry['archive']][entry['name']]
        timing = clocks[entry['archive']][entry['name']][1]
        scores = speaker[name]
        if row['pcm_sha256'] != audio['sha256'] or scores['target_sha256'] != audio['sha256']:
            raise ValueError('Native-code teacher evidence mismatch')
        teacher_measurements[name] = acoustic_wav(row['file'], row['pcm_sha256'], timing)
        gates = {'both_exact': audio['both_transcripts_exact'], 'final_word': audio['final_word_supported'],
                 'peak': audio['full_scale_samples'] == 0 and audio['oversampled_peak_dbfs'] <= 0.,
                 'identity': all(scores[axis] >= thresholds[axis] for axis in thresholds),
                 'native_affinity': attribution_by_id[name]['pcm_sha256'] == row['pcm_sha256'] and attribution_by_id[name]['toward_native']}
        teachers[name] = {'id': name, 'partition': row['partition'], 'gates': gates, 'qualified': all(gates.values()),
                          'edits': audio['word_edits'], 'timed_words': len(timing), 'voice': {axis: scores[axis] for axis in thresholds},
                          'voice_attribution': attribution_by_id[name],
                          'pcm_sha256': row['pcm_sha256']}
    pairs = []
    for pair in registration['pairs']:
        neutral, directed = pair['neutral'], pair['directed']
        partition = by_id[directed]['partition']
        if by_id[neutral]['partition'] != partition:
            raise ValueError('Provider pair crosses partition')
        plain, plain_duration = source_measurements[neutral]
        expressive, expressive_duration = source_measurements[directed]
        native_plain, native_plain_duration = teacher_measurements.get(neutral, ({}, None))
        native_directed, native_directed_duration = teacher_measurements.get(directed, ({}, None))
        cells = []
        for index in sorted(plain.keys() & expressive.keys()):
            for axis, label in enumerate(AXES):
                a, b = plain[index][axis], expressive[index][axis]
                if a is None or b is None:
                    continue
                expected = float(b - a)
                actual = None
                if index in native_plain and index in native_directed:
                    c, d = native_plain[index][axis], native_directed[index][axis]
                    if c is not None and d is not None:
                        actual = float(d - c)
                cells.append({'word': index, 'axis': label, 'target': expected, 'actual': actual, 'meaningful': bool(abs(expected) >= MEANINGFUL[axis]),
                              'correct_direction': actual is not None and actual * expected > 0})
        meaningful = [cell for cell in cells if cell['meaningful']]
        available = [cell for cell in cells if cell['actual'] is not None]
        ordered = sum(cell['correct_direction'] for cell in meaningful)
        coverage = len(available) / max(1, len(cells))
        direction = ordered / max(1, len(meaningful))
        error = float(np.mean([abs((cell['actual'] if cell['actual'] is not None else 0.) - cell['target']) / MEANINGFUL[AXES.index(cell['axis'])]
                               for cell in cells])) if cells else None
        zero_error = float(np.mean([abs(cell['target']) / MEANINGFUL[AXES.index(cell['axis'])] for cell in cells])) if cells else None
        gates = {'neutral_teacher': teachers[neutral]['qualified'], 'directed_teacher': teachers[directed]['qualified'],
                 'coverage': bool(cells and coverage >= .75), 'direction': bool(meaningful and direction >= .75),
                 'endpoint': error is not None and error < zero_error}
        pairs.append({**pair, 'partition': partition, 'gates': gates, 'qualified': all(gates.values()),
                      'source_duration_ratio': expressive_duration / plain_duration,
                      'native_duration_ratio': native_directed_duration / native_plain_duration if native_directed_duration is not None and native_plain_duration is not None else None,
                      'coverage': coverage, 'direction': direction, 'normalized_error': error, 'zero_error': zero_error, 'cells': cells})
    groups = defaultdict(list)
    for row in pairs:
        groups[row['partition']].append(row)
    summary = {}
    for part, rows in groups.items():
        cells = [cell for row in rows for cell in row['cells']]
        by_axis = {}
        for label in AXES:
            selected = [cell for cell in cells if cell['axis'] == label and cell['meaningful']]
            by_axis[label] = {'meaningful': len(selected), 'available': sum(x['actual'] is not None for x in selected),
                              'correct_direction': sum(x['correct_direction'] for x in selected)}
        summary[part] = {'pairs': len(rows), 'admitted_pairs': sum(row['qualified'] for row in rows),
                         'teachers': sum(teacher['partition'] == part for teacher in teachers.values()),
                         'admitted_teachers': sum(teacher['qualified'] and teacher['partition'] == part for teacher in teachers.values()),
                         'axes': by_axis, 'gate_misses': dict(Counter(key for row in rows for key, success in row['gates'].items() if not success))}
    write_json(root / 'grade-decision.json', {'scope': 'Direct native code-only teacher qualification on full registered training reference pairs, with independent exact words, final spans, original peaks, measured original clone variability, and provider relative per-word F0, HNR and duration direction. Missing cells remain misses; no perceptual or release claim.',
               'registration_sha256': digest(root / 'registration.json'), 'capture_sha256': digest(root / 'capture/summary.json'),
               'word_sha256': digest(root / 'lexical/evidence.sha256'), 'identity_sha256': digest(root / 'speaker-evidence.sha256'),
               'identity_thresholds': thresholds, 'attribution_sha256': digest(root / 'attribution-evidence.sha256'), 'teachers': list(teachers.values()), 'pairs': pairs, 'summary': summary})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    evaluate_teachers(parser.parse_args().root)
