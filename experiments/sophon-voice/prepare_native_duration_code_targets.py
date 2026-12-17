"""Register fitting-only native code-duration targets from independently timed matched provider speech."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import re

from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import verified_word_clocks, word_catalog
from score_graded_native_delivery import provider_targets
from training_suite.sophon_affect import GRADES, STYLES


def normalized(text):
    return ' '.join(re.findall(r'\w+', text.casefold()))


def consensus(ctc, whisper):
    """Use signed duration supervision only where independent clocks agree in direction."""
    if not all(math.isfinite(value) for value in (ctc, whisper)):
        raise ValueError('Nonfinite provider word-duration target')
    if ctc * whisper < 0.:
        return None
    return (ctc + whisper) / 2.


def supported_interval(span):
    """Use the overlapping interval, not a guessed token boundary."""
    ctc, whisper = span['ctc'], span['whisper']
    start = max(ctc['start_s'], whisper[0])
    end = min(ctc['end_s'], whisper[1])
    return (start, end) if end > start else None


def register(args):
    policy = read_pinned(args.policy_registration, args.policy_sha256)
    source = {}
    for path, pin in zip(args.provider_registration, args.provider_sha256, strict=True):
        for row in read_pinned(path, pin)['rows']:
            if row['id'] in source:
                raise ValueError('Duplicate provider scripted target')
            source[row['id']] = row
    held = set()
    held_pins = {}
    for path in args.held_registration:
        pin = digest(path)
        data = read_pinned(path, pin)
        held_pins[str(path)] = pin
        for row in data.get('groups', data.get('rows', [])):
            for field in ('text', 'spoken_reply'):
                if isinstance(row.get(field), str):
                    held.add(normalized(row[field]))
    clocks = {}
    rows, excluded = [], []
    for item in policy['rows']:
        identifier, style, text = item['id'], item['style'], item['text']
        target = source.get(identifier)
        if target is None or target['text'] != text or target['style'] != style:
            raise ValueError(f'Provider target source changed: {identifier}')
        if item['partition'] != 'fit' or target['split'] != 'train' or normalized(text) in held:
            excluded.append({'id': identifier, 'style': style, 'reason': 'original provider/policy held or independent evaluation text'})
            continue
        clock_root = Path(item['clock_root'])
        if clock_root not in clocks:
            if digest(clock_root / 'clock-evidence.sha256') != item['clock_pin']:
                raise ValueError('Original native independent word clock changed')
            clocks[clock_root] = (verified_word_clocks(clock_root, word_catalog(clock_root)), item['clock_pin'])
        word_clock, pin = clocks[clock_root]
        if pin != item['clock_pin']:
            raise ValueError('Original source clock registration disagrees')
        native_wav = Path(item['source'])
        stock = read_pinned(native_wav.with_suffix('.json'), digest(native_wav.with_suffix('.json')))
        frames = native_wav.with_suffix('.safetensors')
        if (digest(native_wav) != item['source_sha256'] or stock['waveform_sha256'] != item['source_sha256']
                or digest(frames) != stock['latent_sha256'] or not stock['native_replay_exact']
                or stock['tagged_text'] != text or stock['id'] != item['native_id']):
            raise ValueError(f'Original native source identity changed: {identifier}')
        native_words = word_clock[item['clock_id']][1]
        targets = provider_targets(target)
        all_grades = {}
        for grade_index, grade in enumerate(GRADES):
            observations = []
            for index, values in sorted(targets.items()):
                ctc, whisper = map(float, values[2:, grade_index])
                span = supported_interval(native_words[index]) if index in native_words else None
                value = consensus(ctc, whisper)
                observations.append({'index': index, 'ctc_ms': ctc, 'whisper_ms': whisper,
                                     'consensus_ms': value, 'native_overlap_s': span})
            all_grades[grade] = observations
        if not any(row['consensus_ms'] is not None and row['native_overlap_s'] for grade in all_grades.values() for row in grade):
            excluded.append({'id': identifier, 'style': style, 'reason': 'no concordantly timed native and provider word spans'})
            continue
        rows.append({'id': identifier, 'style': style, 'text': text, 'family': item['family'], 'partition': 'fit',
                     'native_wav': str(native_wav), 'native_wav_sha256': item['source_sha256'],
                     'native_latent': str(frames), 'native_latent_sha256': stock['latent_sha256'],
                     'native_meta_sha256': digest(native_wav.with_suffix('.json')), 'native_frames': stock['latent_shape'][0],
                     'native_samples': stock['replay_samples'], 'native_source_sha256': digest(native_wav.parent/'source.json'),
                     'clock_root': str(clock_root), 'clock_pin': pin, 'clock_id': item['clock_id'],
                     'grade_word_targets': all_grades})
    by_style = defaultdict(list)
    for row in rows:
        by_style[row['style']].append(row)
    # Predeclare a broad feasibility pilot using source targets only, never measured candidate results.
    def change(row):
        return sum(abs(word['consensus_ms']) for grade in row['grade_word_targets'].values() for word in grade
                   if word['native_overlap_s'] and word['consensus_ms'] is not None)
    # Prefer text diversity before target magnitude. Some provider directions
    # share only two fitting scripts, so prioritize the least flexible styles.
    used_scripts = Counter()
    pilot = []
    for _, items in sorted(by_style.items(), key=lambda pair: (len({normalized(row['text']) for row in pair[1]}), pair[0])):
        selected = min(items, key=lambda row: (used_scripts[normalized(row['text'])], -change(row), row['id']))
        pilot.append(selected['id'])
        used_scripts[normalized(selected['text'])] += 1
    if not pilot:
        raise ValueError('No previously registered fitting-only native duration targets')
    registration = {'scope': 'Fitting-only independently measured native/provider word-duration deltas. Original fitting partitions preserved and prior independent held texts excluded. Word span disagreements are explicit. Prospective one-script-per-available-style representational feasibility pilot, not model qualification.',
                    'policy_registration_sha256': args.policy_sha256, 'provider_registration_sha256': args.provider_sha256,
                    'held_registration_sha256': held_pins, 'fitting_rows': rows, 'excluded': excluded,
                    'style_counts': dict(Counter(row['style'] for row in rows)), 'missing_fitting_styles': sorted(set(STYLES)-set(by_style)),
                    'pilot_ids': pilot, 'pilot_distinct_scripts': len(used_scripts)}
    args.out.mkdir(mode=0o700, exist_ok=True)
    write_json(args.out / 'registration.json', registration)
    print(json.dumps({'fitting_rows': len(rows), 'excluded': len(excluded), 'pilot': len(pilot), 'missing': registration['missing_fitting_styles']}), flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--policy-registration',type=Path,required=True)
    parser.add_argument('--policy-sha256',required=True)
    parser.add_argument('--provider-registration',type=Path,action='append',required=True)
    parser.add_argument('--provider-sha256',action='append',required=True)
    parser.add_argument('--held-registration',type=Path,action='append',required=True)
    parser.add_argument('--out',type=Path,required=True)
    register(parser.parse_args())
