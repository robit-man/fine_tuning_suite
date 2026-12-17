"""Measure same-script, same-speaker identity variation on original fitting references."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from statistics import median
import wave

from audit_opening_breath import digest, read_pinned, write_json


def register(args):
    native = read_pinned(args.native_registration, args.native_sha256)
    permitted = {row['id']: row for row in native['fitting_rows']}
    rows, excluded = [], []
    args.out.mkdir(mode=0o700, exist_ok=True)
    (args.out / 'audio').mkdir(mode=0o700, exist_ok=True)
    seen = set()
    for path, pin in zip(args.provider_registration, native['provider_registration_sha256'], strict=True):
        source = read_pinned(path, pin)
        for row in source['rows']:
            identifier = row['id']
            if identifier not in permitted:
                continue
            if row['split'] != 'train' or (row['text'], row['style']) != (permitted[identifier]['text'], permitted[identifier]['style']):
                raise ValueError('Original provider fitting partition or script changed')
            seen.add(identifier)
            for number, triplet in enumerate(row['sources']):
                name = f'{identifier}-speaker-{number}'
                takes = triplet['takes']
                if (triplet.get('excluded_reason') or len(takes) != 3
                        or [take['requested_strength'] for take in takes] != [0, .5, 1.]
                        or any(take.get('lexical_exact_both') is False for take in takes)):
                    excluded.append({'id': name, 'reason': 'incomplete or lexically excluded original provider triplet'})
                    continue
                records = []
                for take in takes:
                    root = Path(take['archive']).parent if 'archive' in take else args.supplement_audio_root
                    original = root / take['file']
                    if digest(original) != take['sha256']:
                        raise ValueError('Authentic provider reference audio changed')
                    target = args.out / 'audio' / (take['sha256'] + '.wav')
                    if not target.exists():
                        os.link(original, target)
                    if digest(target) != take['sha256']:
                        raise ValueError('Provider reference copy changed')
                    with wave.open(str(target), 'rb') as stream:
                        if (stream.getframerate(), stream.getsampwidth(), stream.getnchannels()) != (24000, 2, 1):
                            raise ValueError('Expected archived original 24 kHz PCM16 mono reference')
                        samples = stream.getnframes()
                    records.append({'status': 'captured', 'file': str(target.relative_to(args.out)), 'sha256': take['sha256'],
                                    'samples': samples, 'source_id': take['id'], 'source_path': str(original)})
                rows.append({'id': name, 'native_id': identifier, 'style': row['style'], 'text': row['text'],
                             'provider_speaker': triplet['speaker'], 'baseline': records[0],
                             'grades': dict(zip(('light', 'strong'), records[1:], strict=True))})
    if seen != set(permitted):
        raise ValueError('The complete earlier fitting registration must be represented')
    report = {'scope': 'Authentic provider same-script and same-speaker grade references from the earlier disjoint fitting registration. No held or candidate PCM defines these reference measurements.',
              'speaker_scope': 'Independent CAM++ and ECAPA cosine on original same-speaker provider neutral/light/strong triplets, within the same script and voice.',
              'native_registration_sha256': args.native_sha256, 'provider_registration_sha256': native['provider_registration_sha256'],
              'rows': rows, 'excluded': excluded}
    write_json(args.out / 'summary.json', report)
    print(json.dumps({'source_triplets': len(rows), 'excluded': len(excluded), 'scripts': len(seen),
                      'styles': dict(Counter(row['style'] for row in rows))}), flush=True)


def compare(args):
    reference = read_pinned(args.out / 'summary.json', digest(args.out / 'summary.json'))
    identity = read_pinned(args.out / 'speaker.json', digest(args.out / 'speaker.json'))
    by_id = {row['id']: row for row in reference['rows']}
    by_control = defaultdict(list)
    for row in identity['rows']:
        source = by_id[row['id']]
        by_control[source['native_id'], row['grade']].append(row)
    results = []
    for (identifier, grade), rows in sorted(by_control.items()):
        results.append({'id': identifier, 'grade': grade, 'reference_pairs': len(rows),
                        'reference_pair_median': {axis: median(row[axis] for row in rows) for axis in ('cam', 'ecapa')}})
    result = {'scope': 'Measured authentic ElevenLabs identity change by grade, same script and same voice. Prospective comparator is both candidate paired similarities at least the matching source median, with original lexical, timing and peak checks. Original strict .98 feasibility result remains separate.',
              'source_summary_sha256': digest(args.out / 'summary.json'), 'speaker_sha256': digest(args.out / 'speaker.json'),
              'source_pairs': len(identity['rows']), 'overall_median': {axis: median(row[axis] for row in identity['rows']) for axis in ('cam', 'ecapa')},
              'rows': results}
    write_json(args.out / 'reference-identity.json', result)
    print(json.dumps({key: result[key] for key in ('source_pairs', 'overall_median')}), flush=True)


def match(args):
    reference_path = args.out / 'reference-identity.json'
    reference = read_pinned(reference_path, args.reference_sha256)
    decision_path = args.diagnostic / 'duration-target-decision.json'
    decision = read_pinned(decision_path, args.diagnostic_sha256)
    thresholds = {(row['id'], row['grade']): row for row in reference['rows']}
    rows = []
    for row in decision['rows']:
        if row['status'] != 'captured':
            continue
        grade = row['grade'].split('-', 1)[0]
        target = thresholds[row['id'], grade]
        observed = {axis: row['voice'][axis] for axis in ('cam', 'ecapa')}
        parity = all(observed[axis] >= target['reference_pair_median'][axis] for axis in observed)
        remaining = {key: value for key, value in row['gates'].items() if key not in ('paired_identity', 'native_frame_route')}
        qualified = parity and all(remaining.values())
        route = row.get('route', 'native-refined')
        rows.append({'id': row['id'], 'style': row['style'], 'grade': grade, 'route': route,
                     'same_script_provider_median': target['reference_pair_median'], 'source_pairs': target['reference_pairs'],
                     'candidate': observed, 'identity_parity': parity, 'other_original_gates': remaining,
                     'physical_comparison_passed': qualified,
                     'eligible_native_fitting_target': qualified and route in ('native-prior', 'native-refined')})
    totals = {}
    for route in sorted({row['route'] for row in rows}):
        items = [row for row in rows if row['route'] == route]
        totals[route] = {'cases': len(items), 'identity_parity': sum(row['identity_parity'] for row in items),
                         'physical_comparison_passed': sum(row['physical_comparison_passed'] for row in items),
                         'eligible_native_fitting_targets': sum(row['eligible_native_fitting_target'] for row in items)}
    report = {'scope': 'Separate fitting-only comparison against authentic measured same-script provider identity, keeping every original lexical, timing and peak gate. Original strict .98 decision is retained; direct conditioning is explanatory only. This does not qualify a shared model or deployment.',
              'reference_sha256': args.reference_sha256, 'diagnostic_sha256': args.diagnostic_sha256,
              'prior_strict_qualified': decision['qualified'], 'routes': totals, 'rows': rows}
    write_json(args.match_out or args.out / 'matched-diagnostic-identity.json', report)
    print(json.dumps(totals), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'compare', 'match'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--native-registration', type=Path)
    parser.add_argument('--native-sha256')
    parser.add_argument('--provider-registration', type=Path, action='append')
    parser.add_argument('--supplement-audio-root', type=Path)
    parser.add_argument('--diagnostic', type=Path)
    parser.add_argument('--diagnostic-sha256')
    parser.add_argument('--reference-sha256')
    parser.add_argument('--match-out', type=Path)
    args = parser.parse_args()
    {'register': register, 'compare': compare, 'match': match}[args.mode](args)
