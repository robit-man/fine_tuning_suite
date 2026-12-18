"""Reuse verified exact caller waveform/reference audits before scoring repairs."""

from argparse import ArgumentParser
from pathlib import Path
import json

from prepare_affect_selection_curriculum import digest, write
from repair_affect_selection_recordings import verified_source
from training_suite.sophon_speech import MARKUP


CONTRACT = ('scope', 'asr_model_sha256', 'device', 'gpu', 'compute_type', 'temperature_fallback')


def identity(entry):
    return entry['waveform_sha256'], entry['text'], entry['sample_rate_hz'], entry['language']


def audited_rows(catalog, report):
    rows = {row['id']: row for row in report['rows']}
    if len(rows) != len(catalog) or len(report['rows']) != len(rows) or set(rows) != {row['id'] for row in catalog}:
        raise ValueError('Independent caller word audit membership changed')
    for case in catalog:
        row = rows[case['id']]
        if (row['input_sha256'] != case['waveform_sha256'] or row['language'] != case['language']
                or row['reference'] != ' '.join(MARKUP.sub('', case['text']).split())):
            raise ValueError('Independent caller PCM or reference changed')
    return rows


def prepare(root, original, source_pin):
    prior_catalog = original['whisper-input.json']['cases']
    prior = original['whisper.json']
    audited_rows(prior_catalog, prior)
    archive = {identity(row): row['id'] for row in prior_catalog}
    input_path = root / 'repair-whisper-input.json'
    catalog = json.loads(input_path.read_text())['cases']
    fresh, lookup, members = [], {}, []
    for case in catalog:
        if digest(root / case['file']) != case['waveform_sha256']:
            raise ValueError('Captured caller PCM changed')
        key = identity(case)
        if key in archive:
            origin, name = 'original', archive[key]
        else:
            origin = 'fresh'
            if key not in lookup:
                lookup[key] = case['id']
                fresh.append(case)
            name = lookup[key]
        members.append({'id': case['id'], 'source': origin, 'source_id': name})
    write(root / 'fresh-whisper-input.json', {'cases': fresh})
    plan = {'original_evidence_sha256': source_pin, 'repair_catalog_sha256': digest(input_path),
            'fresh_catalog_sha256': digest(root / 'fresh-whisper-input.json'),
            'logical_cases': len(catalog), 'distinct_new': len(fresh),
            'archive_reuses': sum(member['source'] == 'original' for member in members), 'members': members}
    write(root / 'word-reuse.json', plan)
    print(json.dumps({k: v for k, v in plan.items() if k not in ('members',)}), flush=True)


def merge(root, original, source_pin):
    plan = json.loads((root / 'word-reuse.json').read_text())
    catalog_path = root / 'repair-whisper-input.json'
    fresh_path = root / 'fresh-whisper-input.json'
    if (plan['original_evidence_sha256'] != source_pin or plan['repair_catalog_sha256'] != digest(catalog_path)
            or plan['fresh_catalog_sha256'] != digest(fresh_path)):
        raise ValueError('Caller audit reuse inputs changed')
    prior = original['whisper.json']
    old_catalog = original['whisper-input.json']['cases']
    old_rows = audited_rows(old_catalog, prior)
    fresh_catalog = json.loads(fresh_path.read_text())['cases']
    if fresh_catalog:
        recent = json.loads((root / 'fresh-whisper.json').read_text())
        if recent['catalog_sha256'] != plan['fresh_catalog_sha256'] or any(recent[key] != prior[key] for key in CONTRACT):
            raise ValueError('Fresh recognition clock differs from original')
        fresh_rows = audited_rows(fresh_catalog, recent)
    else:
        fresh_rows = {}
    source_keys = {'original': {row['id']: identity(row) for row in old_catalog},
                   'fresh': {row['id']: identity(row) for row in fresh_catalog}}
    sources = {'original': old_rows, 'fresh': fresh_rows}
    catalog = json.loads(catalog_path.read_text())['cases']
    rows = []
    for case, member in zip(catalog, plan['members'], strict=True):
        origin, name = member['source'], member['source_id']
        if case['id'] != member['id'] or source_keys[origin][name] != identity(case):
            raise ValueError('Caller recognition reuse would change waveform or exact text')
        rows.append({**sources[origin][name], 'id': case['id']})
    result = {**prior, 'catalog_sha256': digest(catalog_path), 'rows': rows}
    audited_rows(catalog, result)
    write(root / 'repair-whisper.json', result)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('prepare', 'merge'))
    cli.add_argument('--root', type=Path, required=True)
    cli.add_argument('--source', type=Path, required=True)
    cli.add_argument('--source-sha256', required=True)
    args = cli.parse_args()
    original = verified_source(args.source, args.source_sha256)
    (prepare if args.mode == 'prepare' else merge)(args.root, original, args.source_sha256)
