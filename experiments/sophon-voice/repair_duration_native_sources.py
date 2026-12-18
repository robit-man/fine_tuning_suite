"""Recover lexical-exact fitting baselines on the same original provider words."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re

from audit_opening_breath import digest, read_pinned, words, write_json
from capture_registered_duration_baselines import capture as capture_stock
from compare_native_expression import verified_word_clocks, word_catalog


def variants(text, fresh):
    candidates = [('original', text)] if fresh else []
    candidates += [('flow', re.sub(r'[.!?:;]+(?=\s)', ',', text)),
                   ('continuous', re.sub(r'[,.;:!?]+(?=\s)', '', text)),
                   ('bare-terminal', text.rstrip('.!?'))]
    result, seen = [], set() if fresh else {text}
    for label, value in candidates:
        if value in seen:
            continue
        if words(value) != words(text):
            raise ValueError('Repairs may only change original punctuation')
        seen.add(value)
        result.append((label, value))
    return result


def register(args):
    original = read_pinned(args.original, args.original_sha256)
    refreshed = read_pinned(args.refreshed, args.refreshed_sha256)
    latest = read_pinned(args.fresh, args.fresh_sha256)
    if refreshed['original_native_registration_sha256'] != args.original_sha256:
        raise ValueError('Repair must use the entire genuine original fitting partition')
    missed = set() if args.fresh_only else {row['id'] for row in refreshed['fresh_baseline_excluded']}
    old = [row for row in original['fitting_rows'] if row['id'] in missed]
    fresh = latest['rows']
    all_sources = {row['id']: row for row in [*old, *fresh]}
    if len(old) != len(missed) or len(all_sources) != len(old) + len(fresh) or any(row['partition'] != 'fit' for row in all_sources.values()):
        raise ValueError('Native source repair cannot change fitting membership')
    groups = defaultdict(list)
    for row in all_sources.values():
        groups[row['text']].append(row['id'])
    attempts, unresolved = [], []
    for text, ids in groups.items():
        choices = variants(text, any(row['id'] in ids for row in fresh))
        if not choices:
            unresolved.extend(ids)
        for order, (name, variant) in enumerate(choices):
            pin = sha256((text+'\0'+variant).encode()).hexdigest()
            attempts.append({'id': pin[:24], 'text': variant, 'reference': text, 'variant': name, 'order': order,
                             'seed': int(pin[:8],16), 'targets': ids})
    plan = {'scope': 'All previously missed original fitting neutral baselines and genuinely new fitting provider scripts, same original words. Predeclared punctuation-only alternate phrase boundaries. First qualifying source in registered order, both independent ASR clocks, final support and peak screening. All attempts and failures preserved.',
            'original_sha256': args.original_sha256, 'refreshed_sha256': args.refreshed_sha256,
            'fresh_sha256': args.fresh_sha256, 'audit_sha256': args.audit_sha256, 'punctuation_sha256': args.punctuation_sha256,
            'source_rows': list(all_sources.values()), 'old_source_count': len(old), 'fresh_source_count': len(fresh),
            'rows': attempts, 'unresolved_without_variants': unresolved}
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = args.out / 'registration.json'
    if path.exists() and read_pinned(path, digest(path)) != plan:
        raise ValueError('Predeclared native repair population changed')
    if not path.exists():
        write_json(path, plan)
    print({'original_misses': len(old), 'new_sources': len(fresh), 'distinct_scripts': len(groups), 'attempts': len(attempts)}, flush=True)
    return plan


def capture(args, plan):
    args.arm = 'stock'
    capture_stock(args, plan)


def stage(args, plan):
    root = args.out
    actual = read_pinned(root / 'stock/summary.json', digest(root / 'stock/summary.json'))
    by_id = {row['id']: row for row in actual['rows']}
    if by_id.keys() != {row['id'] for row in plan['rows']} or actual['completed'] != actual['replay_exact']:
        raise ValueError('Repair capture must account for all prospective attempts with exact replay')
    takes, reviews = [], []
    for row in plan['rows']:
        key = row['id']
        saved = by_id[key]
        filename = f'stock/{key}.wav'
        if saved['tagged_text'] != row['text'] or digest(root/filename) != saved['waveform_sha256']:
            raise ValueError('Actual native source repair changed its registered input')
        takes.append({'id': key, 'text': row['reference'], 'file': filename, 'waveform_sha256': saved['waveform_sha256'],
                      'samples': saved['replay_samples'], 'language': 'en', 'sample_rate_hz': 24000, 'max_arrival_gap_ms': None})
        reviews.append({'parent': key, 'annotation': row['reference'], 'playback': {'file': str(root/filename), 'sha256': saved['waveform_sha256']},
                        'speaker': 'default-native', 'review_stratum': 'fitting-source-repair'})
    write_json(root/'ctc-input.json', {'review': reviews})
    write_json(root/'whisper-input.json', {'cases': takes})


def select(args, plan):
    from prepare_native_duration_code_targets import supported_interval

    root = args.out
    clocks = verified_word_clocks(root, word_catalog(root))
    audio = read_pinned(root/'audibility.json', digest(root/'audibility.json'))
    physical = {row['id']: row for row in audio['rows']}
    if set(physical) != clocks.keys() or clocks.keys() != {row['id'] for row in plan['rows']}:
        raise ValueError('Both clocks and physical checks must account for every repair attempt')
    attempts, selected = [], {}
    for row in plan['rows']:
        edits, _, _ = clocks[row['id']]
        measured = physical[row['id']]
        admissible = not any(edits) and measured['final_word_supported'] and measured['full_scale_samples'] == 0 and measured['oversampled_peak_dbfs'] <= 0
        attempts.append({**row, 'word_edits': edits, 'final_supported': measured['final_word_supported'], 'passed': admissible})
        if admissible:
            for key in row['targets']:
                selected.setdefault(key, row)
    stock = root/'stock'
    identity = read_pinned(stock/'source.json', digest(stock/'source.json'))
    if identity['audit_sha256'] != plan['audit_sha256'] or identity['punctuation_fit_sha256'] is not None:
        raise ValueError('Repair native source changed its approved neutral model')
    rows, missed = [], []
    for source in plan['source_rows']:
        key = source['id']
        if key not in selected:
            missed.append({'id': key, 'style': source['style'], 'text': source['text'], 'reason': 'no exact qualifying neutral repair'})
            continue
        attempt = selected[key]
        name = attempt['id']
        meta_file = stock/f'{name}.json'
        meta = read_pinned(meta_file, digest(meta_file))
        wav, latent = stock/f'{name}.wav', stock/f'{name}.safetensors'
        if (meta['tagged_text'] != attempt['text'] or digest(wav) != meta['waveform_sha256'] or digest(latent) != meta['latent_sha256']
                or physical[name]['sha256'] != meta['waveform_sha256']
                or words(meta['tagged_text']) != words(source['text']) or not meta['native_replay_exact']):
            raise ValueError('The chosen neutral repair changed source words or PCM')
        spans = clocks[name][1]
        targets = {}
        for grade, observations in source['grade_word_targets'].items():
            aligned = [{**item, 'native_overlap_s': supported_interval(spans[item['index']]) if item['index'] in spans else None}
                       for item in observations]
            if any(item['consensus_ms'] is not None and item['native_overlap_s'] for item in aligned):
                targets[grade] = aligned
        if not targets:
            missed.append({'id': key, 'style': source['style'], 'text': source['text'], 'reason': 'no concordantly supported original provider and native word intervals'})
            continue
        rows.append({**source, 'native_wav': str(wav), 'native_wav_sha256': meta['waveform_sha256'],
                     'native_latent': str(latent), 'native_latent_sha256': meta['latent_sha256'], 'native_meta_sha256': digest(meta_file),
                     'native_frames': meta['latent_shape'][0], 'native_samples': meta['replay_samples'],
                     'native_source_sha256': digest(stock/'source.json'), 'native_source_audit_sha256': identity['audit_sha256'],
                     'clock_root': str(root), 'clock_pin': digest(root/'clock-evidence.sha256'), 'clock_id': name,
                     'native_text': attempt['text'], 'grade_word_targets': targets, 'neutral_repair_variant': attempt['variant']})
    styles = Counter(row['style'] for row in rows)
    report = {'scope': plan['scope'], 'repair_registration_sha256': digest(root/'registration.json'), 'capture_sha256': digest(stock/'summary.json'),
              'clock_evidence_sha256': digest(root/'clock-evidence.sha256'), 'attempts': attempts, 'source_count': len(plan['source_rows']),
              'fitting_rows': rows, 'excluded': missed, 'pilot_ids': [row['id'] for row in rows], 'style_counts': dict(styles),
              'eligible_grades': sum(len(row['grade_word_targets']) for row in rows)}
    if len(rows)+len(missed) != len(plan['source_rows']):
        raise ValueError('Native repair admission lost original sources')
    write_json(root/'repaired-registration.json', report)
    print({'source_count': report['source_count'], 'eligible': len(rows), 'eligible_grades': report['eligible_grades'],
           'styles': dict(styles), 'retained_misses': len(missed)}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register','capture','stage','select'))
    for name in ('original','refreshed','fresh','out','audit','punctuation','model','upstream'):
        parser.add_argument('--'+name, type=Path, required=name in ('original','refreshed','fresh','out'))
    for name in ('original-sha256','refreshed-sha256','fresh-sha256','audit-sha256','punctuation-sha256','gpu'):
        parser.add_argument('--'+name, required=name!='gpu')
    parser.add_argument('--memory-mib', type=int)
    parser.add_argument('--fresh-only',action='store_true',help='Register only newly verified provider archive scripts; earlier repair population already recorded')
    args = parser.parse_args()
    plan = register(args)
    if args.mode != 'register':
        {'capture': capture, 'stage': stage, 'select': select}[args.mode](args, plan)
