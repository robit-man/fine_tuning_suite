"""Register independently supported grade timing targets from partial fitting captures."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import os
import wave

from audit_opening_breath import digest, read_pinned, words, write_json
from compare_native_expression import verified_word_clocks, word_catalog
from prepare_native_duration_code_targets import consensus


def duration(span, clock):
    if clock == 'ctc':
        return 1000. * (span['ctc']['end_s'] - span['ctc']['start_s'])
    return 1000. * (span['whisper'][1] - span['whisper'][0])


def prepare(args):
    root = args.source
    evidence = root / 'labeled-evidence.sha256'
    if digest(evidence) != args.evidence_sha256:
        raise ValueError('Original fitting provider evidence changed')
    for line in evidence.read_text().splitlines():
        pin, filename = line.split(maxsplit=1)
        path = Path(filename).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != pin:
            raise ValueError(f'Provider fitting source artifact changed: {path}')
    plan = read_pinned(root / 'request-plan.json', digest(root / 'request-plan.json'))
    transcript = read_pinned(root / 'labeled-corpus.json', digest(root / 'labeled-corpus.json'))
    catalog = word_catalog(root)
    clocks = verified_word_clocks(root, catalog, evidence_name='labeled-evidence.sha256')
    labeled = {row['id']: row for row in transcript['rows']}
    if set(labeled) != catalog.keys():
        raise ValueError('Provider fitting lexical admission is incomplete')
    groups = defaultdict(dict)
    labels = {'none': 'neutral', 'low': 'light', 'extreme': 'strong'}
    for row in plan['rows']:
        if row['split'] != 'train' or row['requested_strength'] not in labels:
            raise ValueError('Only registered new fitting grade controls are permitted')
        grade = labels[row['requested_strength']]
        family = row['script_family']
        if grade in groups[family]:
            raise ValueError('Duplicate planned grade in provider source family')
        groups[family][grade] = row
    out = args.out
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    (out / 'audio').mkdir(mode=0o700, exist_ok=True)

    def take(row):
        key = row['id']
        if key not in labeled:
            return {'id': key, 'status': 'uncaptured'}
        saved = labeled[key]
        exact = not any(clocks[key][0])
        source = root / catalog[key]['file']
        if (saved['lexical_exact_both'] != exact or row['text'] != catalog[key]['text']
                or saved['sha256'] != digest(source) or saved['sha256'] != catalog[key]['waveform_sha256']):
            raise ValueError('Provider fitting waveform or original lexical screening changed')
        destination = out / 'audio' / f'{saved["sha256"]}.wav'
        if not destination.exists():
            os.link(source, destination)
        with wave.open(str(destination), 'rb') as stream:
            if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, 24000):
                raise ValueError('Expected original provider 24 kHz PCM16')
            samples = stream.getnframes()
        return {'id': key, 'status': 'captured', 'file': str(destination.relative_to(out)), 'sha256': saved['sha256'],
                'samples': samples, 'lexical_exact_both': exact, 'source_path': str(source)}

    rows, coverage, speakers = [], [], []
    for family, triplet in groups.items():
        if (set(triplet) != {'neutral', 'light', 'strong'} or len({row['text'] for row in triplet.values()}) != 1
                or len({row['provider_voice_id'] for row in triplet.values()}) != 1):
            raise ValueError('Planned same-script, same-voice fitting triplet changed')
        text, style = triplet['neutral']['text'], triplet['light']['requested_style']
        if triplet['strong']['requested_style'] != style:
            raise ValueError('Fitting grade labels differ')
        takes = {grade: take(row) for grade, row in triplet.items()}
        targets = {}
        if takes['neutral'].get('lexical_exact_both'):
            baseline = clocks[takes['neutral']['id']][1]
            for grade in ('light', 'strong'):
                if not takes[grade].get('lexical_exact_both'):
                    continue
                current = clocks[takes[grade]['id']][1]
                observations = []
                for index in sorted(baseline.keys() & current.keys()):
                    ctc, whisper = (duration(current[index], engine) - duration(baseline[index], engine) for engine in ('ctc', 'whisper'))
                    observations.append({'index': index, 'word': words(text)[index], 'ctc_ms': ctc, 'whisper_ms': whisper,
                                         'consensus_ms': consensus(ctc, whisper)})
                if any(item['consensus_ms'] is not None for item in observations):
                    targets[grade] = observations
        coverage.append({'id': family, 'style': style, 'text': text, 'takes': takes, 'eligible_grades': list(targets)})
        if targets:
            rows.append({'id': family, 'style': style, 'text': text, 'partition': 'fit', 'family': family,
                         'speaker': triplet['neutral']['speaker'], 'grade_word_targets': targets})
            speakers.append({'id': family, 'native_id': family, 'style': style, 'text': text,
                             'provider_speaker': triplet['neutral']['speaker'], 'baseline': takes['neutral'],
                             'grades': {grade: takes[grade] for grade in targets}})
    report = {'scope': 'New original fitting-only provider timing deltas on independently supported same-script words. Partial capture and lexical misses remain in the denominator. Each accepted grade has its own exact neutral and directed recording.',
              'evidence_sha256': args.evidence_sha256, 'prior_exposure_sha256': plan['prior_exposure_sha256'],
              'registered_takes': len(plan['rows']), 'captured_takes': len(catalog), 'coverage': coverage, 'rows': rows}
    write_json(out / 'registration.json', report)
    write_json(out / 'summary.json', {'scope': report['scope'],
                                     'speaker_scope': 'Original fitting provider same-script neutral and directed grade identity pairs with dual exact words.',
                                     'rows': speakers})
    print({'registered_takes': len(plan['rows']), 'captured': len(catalog), 'eligible_scripts': len(rows),
           'eligible_grades': sum(len(row['grade_word_targets']) for row in rows)}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--evidence-sha256', required=True)
    prepare(parser.parse_args())
