"""Qualify actual causal HNR controls and provider-code inverse targets using both word clocks."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, words, write_json
from compare_native_expression import verified_word_clocks, word_catalog
from qualify_provider_codec_teachers import acoustic_wav, load
from score_native_audibility import measures


def evidence(root):
    lex = root / 'lexical'
    plan = load(lex / 'plan.json')
    lexical = load(lex / 'decision.json')
    identity = load(root / 'speaker.json')
    pin = digest(lex / 'plan.json')
    if lexical['plan_sha256'] != pin or identity['plan_sha256'] != pin:
        raise ValueError('Word and voice evaluations do not match the emitted PCM plan')
    archives = {}
    for name, archive in plan['archives'].items():
        path = Path(archive['root'])
        if digest(path / 'clock-evidence.sha256') != archive['pin']:
            raise ValueError('Changed independent archived word clock')
        archives[name] = path
    if plan['new_unique_wavs']:
        archives['new'] = lex
    clocks = {name: verified_word_clocks(path, word_catalog(path)) for name, path in archives.items()}
    identities = {(row['id'], row['arm']): row for row in identity['rows']}
    records = {}
    for row in lexical['rows']:
        key = (row['id'], row['arm'])
        take = row['target']
        voice = identities[key]
        if voice['target_sha256'] != take['sha256']:
            raise ValueError('Voice comparison belongs to another waveform')
        target = clocks[take['archive']][take['name']][1]
        source = clocks[row['source']['archive']][row['source']['name']][1]
        source_measures, _ = acoustic_wav(row['source_path'], row['source']['sha256'], source)
        target_measures, _ = acoustic_wav(row['target_path'], take['sha256'], target)
        audio = pcm16(Path(row['target_path']), take['sha256'])
        quality = measures(audio, target, words(row['text']))
        records[key] = {
            'lexical': row, 'voice': voice, 'source_measures': source_measures,
            'target_measures': target_measures, 'waveform': quality,
            'guards': {'word_retained': row['word_retained'], 'final_word': row['final_word_supported'],
                       'peak': quality['full_scale_samples'] == 0 and quality['oversampled_peak_dbfs'] <= 0.,
                       'paired_identity': min(voice['cam'], voice['ecapa']) >= .98},
        }
    return records


def averages(rows, values):
    return float(np.mean([row[values] for row in rows])) if rows else None


def summarize_guards(records):
    groups = defaultdict(list)
    for (_, arm), record in records.items():
        groups[(record['lexical']['partition'], arm)].append(record)
    result = {}
    for (partition, arm), rows in sorted(groups.items()):
        result.setdefault(partition, {})[arm] = {
            'rendered': len(rows),
            'guards_passed': sum(all(row['guards'].values()) for row in rows),
            'guard_misses': {gate: sum(not row['guards'][gate] for row in rows) for gate in rows[0]['guards']},
            'both_exact': sum(row['lexical']['target_exact'] for row in rows),
            'median_cam': float(np.median([row['voice']['cam'] for row in rows])),
            'median_ecapa': float(np.median([row['voice']['ecapa'] for row in rows])),
        }
    return result


def harmonicity(root, registration):
    capture = load(root / 'summary.json')
    if capture['registration_sha256'] != digest(registration):
        raise ValueError('Learned HNR control did not use these registered targets')
    records = evidence(root)
    rows = []
    for case in load(registration)['rows']:
        for word in case['observations']:
            pair = [records.get((case['id'], f'hnr-{grade}')) for grade in ('light', 'strong')]
            desired = word['target_hnr_db']
            actual, pitch = [], []
            for record in pair:
                a = record['source_measures'].get(word['index'], [None] * 4) if record else [None] * 4
                b = record['target_measures'].get(word['index'], [None] * 4) if record else [None] * 4
                actual.append(float(b[1] - a[1]) if a[1] is not None and b[1] is not None else None)
                pitch.append(float(b[0] - a[0]) if a[0] is not None and b[0] is not None else None)
            ordered = bool(None not in actual and (actual[1] - actual[0]) * (desired[1] - desired[0]) > 0.)
            guards = all(record and all(record['guards'].values()) for record in pair)
            rows.append({'id': case['id'], 'partition': case['partition'], 'family': case['family'],
                         'word': word['index'], 'desired': desired, 'actual': actual, 'pitch_change_st': pitch,
                         'ordered': ordered, 'guards': guards,
                         'error_db': float(np.mean([abs(a - b) if a is not None else 12. for a, b in zip(actual, desired, strict=True)])),
                         'zero_error_db': float(np.abs(desired).mean())})
    groups = defaultdict(list)
    for row in rows:
        groups[row['partition']].append(row)
    summary = {}
    for part, group in groups.items():
        supported = [row for row in group if None not in row['actual']]
        family = defaultdict(list)
        for row in group:
            family[row['family']].append(row)
        summary[part] = {'word_grades': len(group), 'both_observed': len(supported), 'ordered': sum(row['ordered'] for row in group),
                         'ordered_with_all_guards': sum(row['ordered'] and row['guards'] for row in group),
                         'mean_error_db_with_missing': averages(group, 'error_db'), 'zero_error_db': averages(group, 'zero_error_db'),
                         'family_balanced_error_db': float(np.mean([averages(values, 'error_db') for values in family.values()])),
                         'family_balanced_zero_error_db': float(np.mean([averages(values, 'zero_error_db') for values in family.values()]))}
    return {'scope': 'Actual independent word-timed HNR endpoint, strength, paired identity, audibility, and pitch drift. Full registered words retained.',
            'summary': summary, 'word_voice_guards': summarize_guards(records), 'rows': rows}


def inverse(root, registration):
    capture = load(root / 'capture/summary.json')
    if capture['registration_sha256'] != digest(registration):
        raise ValueError('Inverse targets do not match registration')
    records = evidence(root)
    result = []
    for case in capture['rows']:
        prior_error = None
        for arm in ('word-warped', 'code-fit', 'code-residual-fit'):
            take = case['takes'][arm]
            record = records[case['id'], arm]
            if take['sha256'] != record['lexical']['target']['sha256']:
                raise ValueError('Changed inverse candidate PCM')
            cells = []
            for index, desired in record['source_measures'].items():
                actual = record['target_measures'].get(index, [None] * 4)
                for axis, (a, b, scale) in enumerate(zip(actual, desired, (3., 4., .2, .2), strict=True)):
                    if b is not None:
                        cells.append({'word': index, 'axis': axis, 'target': float(b), 'actual': float(a) if a is not None else None,
                                      'normalized_error': abs(float(a - b)) / scale if a is not None else 4.})
            error = averages(cells, 'normalized_error')
            if prior_error is None:
                prior_error = error
            gates = {**record['guards'], 'absolute_words': record['lexical']['target_exact'],
                     'all_codes': take['exact_codes'] == take['target_codes'],
                     'acoustic_error_improved': error is not None and prior_error is not None and error < prior_error}
            result.append({'id': case['id'], 'partition': case['partition'], 'family': case['family'], 'style': case['style'],
                           'strength': case['strength'], 'arm': arm, 'exact_codes': take['exact_codes'], 'target_codes': take['target_codes'],
                           'native_emitted_codes': take['native_emitted_codes'], 'residual_rms': take['residual_rms'], 'gates': gates,
                           'qualified': all(gates.values()), 'acoustic_error': error, 'warped_error': prior_error, 'cells': cells})
    summary = {}
    entries = defaultdict(list)
    for row in result:
        entries[row['partition'], row['arm']].append(row)
    for (partition, arm), rows in entries.items():
        summary.setdefault(partition, {})[arm] = {'takes': len(rows), 'qualified': sum(row['qualified'] for row in rows),
            'exact_codes': sum(row['exact_codes'] for row in rows), 'target_codes': sum(row['target_codes'] for row in rows),
            'gates_missed': {gate: sum(not row['gates'][gate] for row in rows) for gate in rows[0]['gates']},
            'mean_acoustic_error': averages([row for row in rows if row['acoustic_error'] is not None], 'acoustic_error')}
    return {'scope': 'Inverse frame target representability on fitting/internal families; exact native code reconstruction, actual absolute words, acoustic teacher endpoints, identity and peak. No shared model trained.',
            'summary': summary, 'word_voice_guards': summarize_guards(records), 'rows': result}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('hnr', 'inverse'))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--registration', required=True, type=Path)
    args = parser.parse_args()
    result = (harmonicity if args.mode == 'hnr' else inverse)(args.root, args.registration)
    write_json(args.root / 'control-decision.json', result)
