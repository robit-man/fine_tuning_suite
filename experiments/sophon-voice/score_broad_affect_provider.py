"""Match native explicit style/grade audio to the original provider word targets for identical text."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_voiced_grain import inventory
from compare_native_expression import read_clocks, word_catalog
from score_graded_native_delivery import AXES, measures
from score_native_e2_expressive_development import AXES as UTTERANCE_AXES, inspect
from training_suite.sophon_affect import GRADES, STYLES


def read_targets(paths, pins):
    targets = {}
    for path, pin in zip(paths, pins, strict=True):
        source = read_pinned(path, pin)
        for row in source['rows']:
            key = row['style'], row['text']
            if key in targets:
                raise ValueError(f'Duplicate registered provider target for {key}')
            targets[key] = {**row, 'registration_sha256': pin}
    return targets


def word_targets(case):
    """Preserve measured timing for whisper and other nonvoiced words."""
    cells = defaultdict(list)
    for source in case['sources']:
        for target in source['word_targets']:
            values = (target['pitch_change_st'], target['periodicity_change_db'],
                      target['duration_change_ms']['ctc'], target['duration_change_ms']['whisper'])
            for axis, vector in enumerate(values):
                for grade_index in (1, 2):
                    value = vector[grade_index]
                    if value is not None:
                        cells[target['index'], axis, grade_index].append((source['weight'], value))
    indices = sorted({index for index, _, _ in cells})
    result = {}
    for index in indices:
        values = []
        for axis in range(len(AXES)):
            pair = []
            for grade_index in (1, 2):
                samples = cells[index, axis, grade_index]
                pair.append(sum(weight * value for weight, value in samples) / sum(weight for weight, _ in samples) if samples else None)
            values.append(pair)
        result[index] = values
    return result


def score(args):
    sources = read_targets(args.provider_registration, args.provider_sha256)
    root = args.native
    panel = read_pinned(root / 'registration.json', args.native_sha256)
    catalog = word_catalog(root)
    ctc, whisper = read_clocks(root, catalog)
    rows = []
    for group in panel['groups']:
        style, text = group['style'], group['text']
        source = sources.get((style, text))
        if source is None:
            continue
        if set(group['arms']) != {'neutral', *GRADES}:
            raise ValueError('Matched native grade target must have neutral/light/strong audio')
        native, utterance = {}, {}
        for arm, key in group['arms'].items():
            if key not in catalog:
                native[arm] = None
                continue
            take = catalog[key]
            if take['text'] != text or not take['waveform_sha256'] == ctc[key]['hash'] == whisper[key]['input_sha256']:
                raise ValueError('Mismatched native lexical source or waveform')
            acoustic = inventory(root / take['file'], take['waveform_sha256'])
            native[arm] = (supported_words(text, ctc[key], whisper[key]), acoustic)
            if source.get('utterance_acoustic'):
                utterance[arm] = inspect({'file': str(root / take['file']), 'sha256': take['waveform_sha256'], 'samples': take['samples'], 'text': text})
        comparisons = []
        labels = words(text)
        for index, expected in word_targets(source).items():
            if source['text'] != text or not 0 <= index < len(labels):
                raise ValueError('Provider target word index differs from matched script')
            value = {}
            for arm, take in native.items():
                value[arm] = measures(take[0].get(index), take[1]) if take is not None else [None] * len(AXES)
            comparison = {}
            for i, axis in enumerate(AXES):
                base = value['neutral'][i]
                observed = {grade: float(value[grade][i] - base) if value[grade][i] is not None and base is not None else None for grade in GRADES}
                target = dict(zip(GRADES, expected[i], strict=True))
                comparison[axis] = {'target': target, 'observed': observed}
            comparisons.append({'word_index': index, 'word': labels[index], 'axes': comparison})
        utterance_comparison = {}
        for axis in UTTERANCE_AXES:
            if not source.get('utterance_acoustic'):
                continue
            comparisons_by_grade = {}
            for grade in GRADES:
                values = {}
                for label, take in (('provider', source['utterance_acoustic']), ('native', utterance)):
                    base, directed = take.get('neutral', {}).get(axis), take.get(grade, {}).get(axis)
                    values[label] = directed-base if directed is not None and base is not None else None
                comparisons_by_grade[grade] = values
            utterance_comparison[axis] = comparisons_by_grade
        rows.append({'native_group': group['id'], 'native_arms': group['arms'], 'provider_script': source['id'],
                     'provider_registration_sha256': source['registration_sha256'], 'provider_split': source['split'], 'style': style,
                     'text': text, 'word_targets': comparisons, 'utterance_comparison': utterance_comparison})
    cohorts = defaultdict(list)
    for row in rows:
        cohorts[row['provider_split']].append(row)
    summaries = {}
    for split, cases in cohorts.items():
        axes = {}
        for axis in AXES:
            registered = [word['axes'][axis] for case in cases for word in case['word_targets']]
            grades = {}
            for grade in GRADES:
                valid = [item for item in registered if item['observed'][grade] is not None and item['target'][grade] is not None]
                grades[grade] = {'registered': len(registered), 'provider_target_supported': sum(item['target'][grade] is not None for item in registered), 'supported': len(valid),
                                 'stock_zero_change_median_abs_error': median(abs(item['target'][grade]) for item in valid) if valid else None,
                                 'conditioned_median_abs_error': median(abs(item['target'][grade] - item['observed'][grade]) for item in valid) if valid else None}
            ordered = [cell for cell in registered if all(cell['observed'][g] is not None and cell['target'][g] is not None for g in GRADES)]
            grades['ordering'] = {'registered': len(registered), 'supported': len(ordered),
                                  'matches_provider_order': sum((r['target']['strong']-r['target']['light'])*(r['observed']['strong']-r['observed']['light']) > 0 for r in ordered),
                                  'provider_ties': sum(r['target']['strong'] == r['target']['light'] for r in ordered),
                                  'native_ties': sum(r['observed']['strong'] == r['observed']['light'] for r in ordered)}
            axes[axis] = grades
        utterance_axes = {}
        for axis in UTTERANCE_AXES:
            grade_cells = [row['utterance_comparison'][axis] for row in cases if axis in row['utterance_comparison']]
            if not grade_cells:
                continue
            grades = {}
            for grade in GRADES:
                valid = [cell[grade] for cell in grade_cells if cell[grade]['native'] is not None and cell[grade]['provider'] is not None]
                grades[grade] = {'registered': len(grade_cells), 'supported': len(valid),
                                 'provider_median_delta': median(item['provider'] for item in valid) if valid else None,
                                 'native_median_delta': median(item['native'] for item in valid) if valid else None,
                                 'neutral_median_abs_error': median(abs(item['provider']) for item in valid) if valid else None,
                                 'native_median_abs_error': median(abs(item['provider']-item['native']) for item in valid) if valid else None}
            ordered = [cell for cell in grade_cells if all(cell[g][route] is not None for g in GRADES for route in ('native','provider'))]
            grades['ordering'] = {'registered': len(grade_cells), 'supported': len(ordered),
                                  'matches_provider_order': sum((cell['strong']['provider']-cell['light']['provider'])*(cell['strong']['native']-cell['light']['native']) > 0 for cell in ordered),
                                  'native_ties': sum(cell['strong']['native'] == cell['light']['native'] for cell in ordered)}
            utterance_axes[axis] = grades
        summaries[split] = {'scripts': len(cases), 'styles': sorted({row['style'] for row in cases}), 'axes': axes,
                            'utterance_axes': utterance_axes}
    result = {'scope': 'Matched original provider reference target deltas and direct emitted native word-clock deltas, measured with the same Praat metrics and independently aligned words. Original provider training and held registration splits are reported separately; unsupported cells remain in denominators. No listening or conversational selection claim.',
              'native_registration_sha256': args.native_sha256, 'native_clock_evidence_sha256': digest(root / 'clock-evidence.sha256'),
              'provider_registration_sha256': args.provider_sha256, 'registered_native_groups': len(panel['groups']),
              'matched_provider_groups': len(rows), 'unmatched_styles': sorted(set(STYLES) - {r['style'] for r in rows}),
              'summaries': summaries, 'rows': rows}
    write_json(args.out, result)
    print({split: {'scripts': item['scripts'], 'styles': item['styles']} for split, item in summaries.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--native-sha256', required=True)
    parser.add_argument('--provider-registration', type=Path, action='append', required=True)
    parser.add_argument('--provider-sha256', action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    score(parser.parse_args())
