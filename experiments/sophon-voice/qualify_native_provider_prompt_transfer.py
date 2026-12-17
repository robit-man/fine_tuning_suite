"""Score actual cross-script native reference control against registered provider word grades."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from audit_voiced_grain import inventory
from compare_native_expression import verified_word_clocks, word_catalog
from package_expression_returns import word_voice


def load(path):
    return read_pinned(path, digest(path))


@lru_cache(maxsize=256)
def acoustic(path, pin):
    return inventory(Path(path), pin)


def measurement(member, clocks, word):
    target = member['target']
    span = clocks[target['archive']][target['name']][1].get(word)
    if span is None:
        return None, None
    value = word_voice(acoustic(member['target_path'], target['sha256']), span)
    return ((12. * np.log2(value['median_f0_hz']), value['hnr_median_db']) if value else (None, None))


def qualify(args):
    root = args.root
    registration = load(root / 'registration.json')
    original = read_pinned(args.grades / 'registration.json', registration['grade_registration_sha256'])
    lexical = load(root / 'lexical/plan.json')
    decision = load(root / 'lexical/decision.json')
    identity = load(root / 'speaker.json')
    pin = digest(root / 'lexical/plan.json')
    if decision['plan_sha256'] != pin or identity['plan_sha256'] != pin:
        raise ValueError('Actual prompt word and speaker evidence belongs to another render')
    archives = {}
    for key, item in lexical['archives'].items():
        path = Path(item['root'])
        if digest(path / 'clock-evidence.sha256') != item['pin']:
            raise ValueError('Changed source word clock')
        archives[key] = path
    if lexical['new_unique_wavs']:
        archives['new'] = root / 'lexical'
    clocks = {key: verified_word_clocks(path, word_catalog(path)) for key, path in archives.items()}
    members = {(row['id'], row['arm']): row for row in lexical['members']}
    selected = {row['id'] for row in registration['rows']}
    rows = []
    for case in original['rows']:
        if case['partition'] == 'separate-validation':
            continue
        for obs in case['observations']:
            word = obs['index']
            measurements = {}
            if case['id'] in selected:
                measurements = {arm: measurement(members[(case['id'], arm)], clocks, word)
                                for arm in ('stock', 'neutral-reference', 'light-reference', 'strong-reference')}
            cells = []
            for axis, desired in enumerate(('target_pitch_st', 'target_hnr_db')):
                for reference in ('stock', 'neutral-reference'):
                    expected = obs[desired]
                    actual = []
                    for arm in ('light-reference', 'strong-reference'):
                        a = measurements.get(reference, (None, None))[axis]
                        b = measurements.get(arm, (None, None))[axis]
                        actual.append(float(b-a) if a is not None and b is not None else None)
                    difference = expected[1] - expected[0]
                    ordered = bool(actual[0] is not None and actual[1] is not None and (actual[1]-actual[0])*difference > 0.)
                    scale = 3. if axis == 0 else 4.
                    errors = [abs(value-wanted)/scale if value is not None else 4. for value, wanted in zip(actual, expected, strict=True)]
                    cells.append({'axis': 'pitch' if axis == 0 else 'hnr', 'reference': reference, 'desired': expected, 'actual': actual,
                                  'normalized_loss': float(np.mean(errors)), 'zero_loss': float(np.abs(expected).mean()/scale), 'ordered': ordered})
            rows.append({'id': case['id'], 'style': case['style'], 'partition': case['partition'], 'family': case['family'],
                         'word': word, 'rendered': case['id'] in selected, 'cells': cells})
    groups = defaultdict(list)
    for row in rows:
        groups[row['partition']].append(row)
    result = {}
    for part, group in groups.items():
        result[part] = {'registered_cases': sum(case['partition']==part for case in original['rows']),
                        'rendered_cases': sum(case['partition']==part for case in registration['rows']), 'registered_words':len(group),
                        'rendered_words':sum(row['rendered'] for row in group), 'axes':{}}
        for axis in ('pitch','hnr'):
            for reference in ('stock','neutral-reference'):
                cells = [cell for row in group if row['rendered'] for cell in row['cells'] if cell['axis']==axis and cell['reference']==reference]
                result[part]['axes'][axis+'-'+reference] = {'word_grades':len(cells),'ordered':sum(cell['ordered'] for cell in cells),
                    'actual_cells':sum(value is not None for cell in cells for value in cell['actual']),
                    'normalized_mean_loss':float(np.mean([cell['normalized_loss'] for cell in cells])) if cells else None,
                    'zero_mean_loss':float(np.mean([cell['zero_loss'] for cell in cells])) if cells else None}
        word_results = {}
        for arm in ('stock', 'neutral-reference', 'light-reference', 'strong-reference'):
            comparisons = [row for row in decision['rows'] if row['arm'] == arm and row['partition'] == part]
            if comparisons:
                word_results[arm] = {'takes': len(comparisons), 'retained': sum(row['word_retained'] for row in comparisons),
                                     'exact': sum(row['target_exact'] for row in comparisons),
                                     'final_supported': sum(row['final_word_supported'] for row in comparisons)}
        result[part]['words'] = word_results
    write_json(root / 'grade-decision.json', {'scope': 'Actual stock-relative and reference-neutral-relative provider word-grade response on cross-script native reference conditioning. Unrendered registered cases remain visible; no release-grade claim.',
               'registration_sha256': digest(root / 'registration.json'),'word_sha256':digest(root / 'lexical/evidence.sha256'),
               'speaker_sha256':digest(root / 'speaker-evidence.sha256'),'summary':result,'rows':rows})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--grades', type=Path, required=True)
    qualify(parser.parse_args())
