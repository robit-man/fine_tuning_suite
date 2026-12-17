"""Create independent matched provider target deltas from prospectively held original PCM."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_voiced_grain import inventory
from compare_native_expression import read_clocks, word_catalog
from score_graded_native_delivery import AXES, measures
from score_native_e2_expressive_development import inspect
from training_suite.evals.transcription import word_error_counts


def prepare(args):
    root = args.root
    evidence = root / 'evidence.sha256'
    if digest(evidence) != args.evidence_sha256:
        raise ValueError('Held provider evidence manifest changed')
    for line in evidence.read_text().splitlines():
        pin, filename = line.split(maxsplit=1)
        path = Path(filename).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != pin:
            raise ValueError(f'Provider evidence artifact changed: {path}')
    plan = read_pinned(root / 'request-plan.json', digest(root / 'request-plan.json'))
    captures = read_pinned(root / 'attempts.json', digest(root / 'attempts.json'))
    catalog = word_catalog(root)
    ctc, whisper = read_clocks(root, catalog)
    families = defaultdict(dict)
    for row in plan['rows']:
        if row['split'] != 'separate-validation' or row['requested_strength'] not in ('neutral', 'light', 'strong'):
            raise ValueError('Use only prospectively held triplets')
        families[row['script_family']][row['requested_strength']] = row
    result, coverage = [], []
    for family, triplet in families.items():
        if set(triplet) != {'neutral', 'light', 'strong'} or len({row['text'] for row in triplet.values()}) != 1 or len({row['speaker'] for row in triplet.values()}) != 1:
            raise ValueError('Held provider triplet changed its script or speaker')
        text, speaker = triplet['neutral']['text'], triplet['neutral']['speaker']
        style = triplet['light']['requested_style']
        if style != triplet['strong']['requested_style']:
            raise ValueError('Inconsistent requested provider delivery style')
        takes, acoustic, supported, utterance = {}, {}, {}, {}
        for grade, row in triplet.items():
            key = row['id']
            item = captures.get(key, {})
            take = {'id': key, 'status': item.get('status', 'unsubmitted'), 'requested_cue': row.get('requested_cue'),
                    'requested_strength': grade, 'file': item.get('file'), 'sha256': item.get('sha256')}
            if key in catalog:
                file = root / catalog[key]['file']
                if item['status'] != 'captured' or not item['sha256'] == digest(file) == ctc[key]['hash'] == whisper[key]['input_sha256']:
                    raise ValueError('Original provider word clock identity differs')
                acoustic[grade] = inventory(file, item['sha256'])
                utterance[grade] = inspect({'file': str(file), 'sha256': item['sha256'], 'samples': item['samples'], 'text': text})
                supported[grade] = supported_words(text, ctc[key], whisper[key])
                take['word_edits'] = [word_error_counts(text, transcript)[0] for transcript in (ctc[key]['decoded'], whisper[key]['transcript'])]
                take['lexical_exact_both'] = not any(take['word_edits'])
            takes[grade] = take
        targets = []
        if len(supported) == 3:
            for index, word in enumerate(words(text)):
                by_grade = {grade: measures(supported[grade].get(index), acoustic[grade]) for grade in ('neutral', 'light', 'strong')}
                if not all(index in supported[grade] for grade in ('neutral', 'light', 'strong')):
                    continue
                delta = {grade: [float(value-base) if value is not None and base is not None else None
                                 for value, base in zip(by_grade[grade], by_grade['neutral'], strict=True)] for grade in ('light', 'strong')}
                targets.append({'index': index, 'word': word, 'pitch_change_st': [0., delta['light'][0], delta['strong'][0]],
                                'periodicity_change_db': [0., delta['light'][1], delta['strong'][1]],
                                'duration_change_ms': {'ctc': [0., delta['light'][2], delta['strong'][2]], 'whisper': [0., delta['light'][3], delta['strong'][3]]}})
        source = {'family': family, 'speaker': speaker, 'weight': 1., 'word_targets': targets, 'takes': list(takes.values())}
        result.append({'id': family, 'style': style, 'text': text, 'split': 'separate-validation', 'sources': [source], 'utterance_acoustic': utterance})
        coverage.append({'family': family, 'style': style, 'text': text, 'registered_words': len(words(text)), 'complete_target_words': len(targets), 'takes': takes,
                         'target_axis_coverage': {axis: {grade: sum(row[field][index] is not None for row in targets) for grade,index in (('light',1),('strong',2))}
                                                  for axis,field in (('pitch_st','pitch_change_st'),('harmonicity_db','periodicity_change_db'))}})
    report = {'scope': 'Original provider same-voice, same-word cue-strength deltas derived from dual-supported word windows, with pitch/harmonicity only where voiced support exists and original PCM. All registered cases and missing captures/words retained. No training eligibility or perceptual cue assertion.',
              'provider_evidence_sha256': args.evidence_sha256, 'axes': AXES, 'rows': result,
              'coverage': coverage, 'registered_takes': len(plan['rows']), 'captured_takes': len(catalog),
              'registered_words': sum(row['registered_words'] for row in coverage), 'target_words': sum(row['complete_target_words'] for row in coverage)}
    write_json(args.out, report)
    print({key: report[key] for key in ('registered_takes', 'captured_takes', 'registered_words', 'target_words')}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--evidence-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    prepare(parser.parse_args())
