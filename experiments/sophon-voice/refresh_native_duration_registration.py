"""Bind duration targets to freshly emitted approved neutral native speech."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import verified_word_clocks, word_catalog
from prepare_native_duration_code_targets import supported_interval


def register(args):
    prior = read_pinned(args.original, args.original_sha256)
    renewed = read_pinned(args.baseline / 'registration.json', digest(args.baseline / 'registration.json'))
    decision = read_pinned(args.baseline / 'baseline-decision.json', args.baseline_decision_sha256)
    if renewed['source_sha256'] != args.original_sha256 or decision['registered'] != len(renewed['rows']):
        raise ValueError('The refreshed native baseline must cover the complete original fitting registration')
    original_rows = {row['id']: row for row in prior['fitting_rows']}
    by_target = {target: row for row in renewed['rows'] for target in row['targets']}
    if set(by_target) != set(original_rows):
        raise ValueError('The renewed native registration lost fitting source targets')
    physical = {row['id']: row for row in read_pinned(args.baseline / 'audibility.json', digest(args.baseline / 'audibility.json'))['rows']}
    alias = read_pinned(args.baseline / 'logical-audio.json', digest(args.baseline / 'logical-audio.json'))['aliases']
    clocks = verified_word_clocks(args.baseline, word_catalog(args.baseline))
    clock_pin = digest(args.baseline / 'clock-evidence.sha256')
    stock = args.baseline / 'stock'
    source_contract = read_pinned(stock / 'source.json', digest(stock / 'source.json'))
    if source_contract['audit_sha256'] != renewed['audit_sha256'] or source_contract.get('punctuation_fit_sha256') is not None:
        raise ValueError('Use the active approved neutral baseline; optional terminal component failed held qualification')
    rows, excluded = [], []
    for identifier, row in original_rows.items():
        case = by_target[identifier]
        name = case['id']
        clock_id = alias[f'{name}:baseline']
        edits, spans, _ = clocks[clock_id]
        observed = physical[clock_id]
        if any(edits) or not observed['final_word_supported'] or observed['full_scale_samples'] or observed['oversampled_peak_dbfs'] > 0:
            excluded.append({'id': identifier, 'style': row['style'], 'text': row['text'], 'baseline_id': name,
                             'reason': 'fresh native baseline failed both-clock exact words, supported final or original-level physical check',
                             'edits': edits, 'final_word_supported': observed['final_word_supported']})
            continue
        meta_file = stock / f'{name}.json'
        meta = read_pinned(meta_file, digest(meta_file))
        audio, frames = stock / f'{name}.wav', stock / f'{name}.safetensors'
        if (meta['tagged_text'] != row['text'] or not meta['native_replay_exact'] or meta['waveform_sha256'] != digest(audio)
                or meta['latent_sha256'] != digest(frames) or observed['sha256'] != meta['waveform_sha256']):
            raise ValueError('Fresh exact native source or independent word clock changed')
        targets = {grade: [{**target, 'native_overlap_s': supported_interval(spans[target['index']])
                            if target['index'] in spans else None} for target in words] for grade, words in row['grade_word_targets'].items()}
        if not any(target['consensus_ms'] is not None and target['native_overlap_s'] for words in targets.values() for target in words):
            excluded.append({'id': identifier, 'style': row['style'], 'text': row['text'], 'baseline_id': name,
                             'reason': 'fresh native and provider word spans lack independently supported concordant targets'})
            continue
        rows.append({**row, 'native_wav': str(audio), 'native_wav_sha256': meta['waveform_sha256'],
                     'native_latent': str(frames), 'native_latent_sha256': meta['latent_sha256'], 'native_meta_sha256': digest(meta_file),
                     'native_frames': meta['latent_shape'][0], 'native_samples': meta['replay_samples'],
                     'native_source_sha256': digest(stock / 'source.json'), 'native_source_audit_sha256': source_contract['audit_sha256'],
                     'clock_root': str(args.baseline), 'clock_pin': clock_pin, 'clock_id': clock_id,
                     'grade_word_targets': targets, 'refreshed_baseline_id': name})
    styles = Counter(row['style'] for row in rows)
    if len(rows) + len(excluded) != len(original_rows):
        raise ValueError('Refreshed duration registration denominator changed')
    report = {**prior, 'scope': 'All originally eligible fitting-only style/script targets on freshly captured approved neutral speech. Preserve original provider timing deltas and replace only native independently supported word spans. Admit every exact-word and supported-final baseline; record all fresh misses. Full eligible population, no selection by target render.',
              'original_native_registration_sha256': args.original_sha256, 'fresh_baseline_decision_sha256': args.baseline_decision_sha256,
              'fitting_rows': rows, 'original_fitting_count': len(original_rows), 'fresh_baseline_excluded': excluded,
              'style_counts': dict(styles), 'missing_fitting_styles': sorted(set(prior['style_counts'])-set(styles) | set(prior['missing_fitting_styles'])),
              'pilot_ids': [row['id'] for row in rows], 'pilot_distinct_scripts': len({row['text'] for row in rows})}
    args.out.mkdir(mode=0o700, exist_ok=True)
    write_json(args.out / 'registration.json', report)
    print(json.dumps({'original': len(original_rows), 'eligible_fresh': len(rows), 'excluded_fresh': len(excluded),
                      'styles': dict(styles), 'distinct_scripts': report['pilot_distinct_scripts']}), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('original','baseline','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    for name in ('original-sha256','baseline-decision-sha256'):
        parser.add_argument('--'+name, required=True)
    register(parser.parse_args())
