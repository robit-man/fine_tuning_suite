"""Independent audio-event detector evidence on fixed human expressive development pairs."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from score_e2_word_progress import verify_manifest


ARMS = ('source-reference', 'base', 'warmstart', 'provider-rich-final')
EVENTS = {
    'speech': ('Speech',),
    'whisper': ('Whispering',),
    'laugh': ('Laughter', 'Giggle', 'Snicker', 'Belly laugh', 'Chuckle, chortle'),
    'breath': ('Breathing', 'Gasp', 'Sigh'),
    'cry': ('Crying, sobbing',),
}


def load(path):
    return read_pinned(path, digest(path))


def prepare(root):
    verify_manifest(root / 'render-evidence.sha256')
    registration = load(root / 'registration.json')
    out = root / 'events'
    out.mkdir()
    (out / 'audio').mkdir()
    clips = {}
    members = []
    for arm in ARMS:
        capture = load(root / arm / 'summary.json')
        if capture['registration_sha256'] != digest(root / 'registration.json') or capture['arm'] != arm:
            raise ValueError('Actual event scoring needs the fixed original expressive panel')
        if {r['id'] for r in capture['rows']} != {r['id'] for r in registration['rows']}:
            raise ValueError('Incomplete actual expressive event inputs')
        for row in capture['rows']:
            pin = row['sha256']
            path = Path(row['file'])
            if digest(path) != pin:
                raise ValueError('Registered expressive PCM changed')
            if pin not in clips:
                relative = Path('audio') / f'{pin}.wav'
                (out / relative).hardlink_to(path)
                clips[pin] = {'id': pin, 'file': str(relative), 'sha256': pin, 'samples': row['samples']}
            members.append({'id': row['id'], 'arm': arm, 'sha256': pin})
    write_json(out / 'catalog.json', {'scope': 'Deduplicated actual source and generated PCM for independent audio-only event scoring.',
               'registration_sha256': digest(root / 'registration.json'), 'rows': list(clips.values())})
    write_json(out / 'members.json', {'catalog_sha256': digest(out / 'catalog.json'), 'members': members})


def score(root):
    out = root / 'events'
    registration = load(root / 'registration.json')
    catalog = load(out / 'catalog.json')
    members = load(out / 'members.json')
    events = load(out / 'audio-events.json')
    if (events['catalog_sha256'] != digest(out / 'catalog.json')
            or members['catalog_sha256'] != events['catalog_sha256']):
        raise ValueError('Independent event detector catalog changed')
    known = {r['id']: r for r in catalog['rows']}
    labels = events['labels']
    probabilities = {}
    for row in events['rows']:
        if row['id'] not in known or row['sha256'] != known[row['id']]['sha256']:
            raise ValueError('Event detector scored different audio')
        values = np.asarray([frame['scores'] for frame in row['frames']], dtype=float)
        if not len(values) or values.shape[1] != len(labels):
            raise ValueError('No detector windows on registered speech')
        probabilities[row['sha256']] = {}
        for name, alternatives in EVENTS.items():
            trace = values[:, [labels.index(label) for label in alternatives]].max(axis=1)
            probabilities[row['sha256']][name] = {'window_max': float(trace.max()),
                                                'window_mean': float(trace.mean())}
    if set(probabilities) != set(known):
        raise ValueError('Incomplete independent event detection')
    by_case = {(r['id'], r['arm']): r['sha256'] for r in members['members']}
    groups = defaultdict(list)
    for row in registration['rows']:
        groups[row['mode'], row['actor'], row['family'], row['category']].append(row)
    contrasts = []
    for key, rows in groups.items():
        neutral = [r for r in rows if r['style'] == 'neutral']
        if len(neutral) != 1:
            raise ValueError('Expected exactly one matched neutral take')
        plain = neutral[0]['id']
        for row in rows:
            if row['id'] == plain:
                continue
            directed = row['id']
            result = {}
            for arm in ARMS:
                before = probabilities[by_case[plain, arm]]
                after = probabilities[by_case[directed, arm]]
                result[arm] = {event: {metric: after[event][metric] - before[event][metric]
                                      for metric in ('window_mean', 'window_max')} for event in EVENTS}
            contrasts.append({'mode': key[0], 'actor': key[1], 'family': key[2], 'category': key[3],
                              'style': row['style'], 'neutral': plain, 'directed': directed, 'delta': result})
    by_style = defaultdict(list)
    for row in contrasts:
        by_style[row['mode'], row['style']].append(row)
    summary = {}
    for (mode, style), rows in sorted(by_style.items()):
        by_arm = summary.setdefault(mode, {})[style] = {}
        for arm in ARMS:
            by_event = by_arm[arm] = {}
            for event in EVENTS:
                source = [r['delta']['source-reference'][event]['window_max'] for r in rows]
                actual = [r['delta'][arm][event]['window_max'] for r in rows]
                by_event[event] = {'pairs': len(rows), 'median_original_max_delta': median(source),
                                   'median_actual_max_delta': median(actual),
                                   'original_nonzero': sum(a != 0. for a in source),
                                   'same_direction': sum(a * b > 0. for a, b in zip(source, actual, strict=True))}
    write_json(out / 'summary.json', {
        'scope': 'Frozen YAMNet AudioSet audio-only classifier scores on exact original human and actual generated PCM. Matched publisher-directed minus neutral comparisons. No human cue recognition or perceptual-naturalness claim.',
        'audio_events_sha256': digest(out / 'audio-events.json'), 'unique_waveforms': len(probabilities),
        'model_sha256': events['model_sha256'], 'classes_sha256': events['classes_sha256'],
        'summary': summary, 'contrasts': contrasts,
        'rows': [{**r, 'scores': probabilities[r['sha256']]} for r in members['members']]})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'score'))
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root) if args.mode == 'prepare' else score(args.root)
