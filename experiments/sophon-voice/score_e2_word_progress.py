"""Report provisional paired word-clock convergence without interrupting active recognition."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json
import os
from tempfile import NamedTemporaryFile

from audit_opening_breath import digest
from training_suite.evals.transcription import word_error_counts


def load(path):
    return json.loads(path.read_bytes())


def verify_manifest(manifest):
    for line in manifest.read_text().splitlines():
        checksum, filename = line.split('  ', 1)
        if digest(Path(filename)) != checksum:
            raise ValueError(f'Changed completed evidence: {filename}')


def whisper_progress(lex, expected_model, catalog):
    complete = lex / 'whisper.json'
    if complete.exists():
        # The merged final report is atomically published by the shard runner.
        data = load(complete)
        if (data['catalog_sha256'] != digest(lex / 'whisper-input.json')
                or data['asr_model_sha256'] != expected_model or data['device'] != 'cpu'
                or data['compute_type'] != 'int8' or data['temperature_fallback']):
            raise ValueError('Completed Whisper clock differs from the original decoder')
        if [row['id'] for row in data['rows']] != [row['id'] for row in catalog]:
            raise ValueError('Merged Whisper receipt changed its catalog')
        return {row['id']: row for row in data['rows']}, True
    directory = lex / 'whisper-shards'
    index = directory / 'plan.json'
    if not index.exists():
        return {}, False
    plan = load(index)
    if plan['catalog_sha256'] != digest(lex / 'whisper-input.json') or plan['asr_sha256'] != expected_model:
        raise ValueError('Active Whisper shard plan changed catalog or model')
    rows = {}
    auditor = digest(Path(__file__).with_name('audit_playback_words.py'))
    for shard in range(plan['workers']):
        path = directory / f'shard-{shard}.checkpoint.json'
        if not path.exists():
            continue
        shard_catalog = lex / f'.whisper-catalog-{shard}.json'
        target = catalog[shard::plan['workers']]
        if load(shard_catalog)['cases'] != target:
            raise ValueError('Active Whisper shard changed its original membership')
        data = load(path)
        contract = data['contract']
        if (contract['catalog'] != digest(shard_catalog) or contract['model'] != expected_model
                or contract['code'] != auditor or contract['precision'] != 'int8'):
            raise ValueError('Active Whisper shard changed the pinned decode contract')
        observed = data['rows']
        if len(observed) > len(target) or any((row['id'],row['input_sha256']) != (case['id'],case['waveform_sha256'])
                for row, case in zip(observed, target)):
            raise ValueError('Active Whisper receipt is not an exact original catalog prefix')
        for row in observed:
            if row['id'] in rows:
                raise ValueError('Duplicate active Whisper case')
            rows[row['id']] = row
    return rows, False


def ctc_progress(lex, aligner):
    path = lex / 'ctc/summary.json'
    if not path.exists():
        return {}, False
    try:
        data = load(path)
    except json.JSONDecodeError:
        # CTC writes its completed receipt once at the end.
        return {}, False
    if (data['input_sha256'] != digest(lex/'ctc-input.json') or data['aligner_sha256'] != aligner
            or data['device'] != 'cpu' or data['compute_dtype'] != 'torch.float32'):
        raise ValueError('Completed CTC clock differs from the original decoder')
    expected = load(lex/'ctc-input.json')['review']
    if len(data['rows']) != len(expected) or any((row['parent'], row['hash']) != (case['parent'], case['playback']['sha256'])
            for row, case in zip(data['rows'], expected)):
        raise ValueError('Completed CTC receipt changed its original catalog')
    return {row['parent']: row for row in data['rows']}, True


def score(root, previous):
    lex = root/'lexical'
    prior = previous/'lexical'
    verify_manifest(prior/'evidence.sha256')
    verify_manifest(prior/'clock-evidence.sha256')
    old = load(prior/'decision.json')
    if old['plan_sha256'] != digest(prior/'plan.json'):
        raise ValueError('Original baseline word decision changed')
    base = {row['id']: row for row in old['rows'] if row['arm'] == 'base'}
    plan = load(lex/'plan.json')
    if plan['registration_sha256'] != digest(root/'registration.json'):
        raise ValueError('Current word plan no longer matches frozen evaluation registration')
    catalog = load(lex/'whisper-input.json')['cases']
    whisper, whisper_complete = whisper_progress(lex, load(prior/'whisper.json')['asr_model_sha256'], catalog)
    ctc, ctc_complete = ctc_progress(lex, load(prior/'ctc/summary.json')['aligner_sha256'])
    takes = {row['id']: row for row in catalog}
    rows = []
    groups = defaultdict(list)
    for member in plan['members']:
        if member['arm'] == 'base':
            continue
        original = base[member['id']]
        source, target = member['source'], member['target']
        if (member['text'] != original['text'] or source['sha256'] != original['target']['sha256']
                or member['partition'] != original['partition'] or member['group'] != original['group']):
            raise ValueError('Current candidate no longer matches its exact original word anchor')
        if target['archive'] != 'new':
            raise ValueError('This progress report expects distinct candidate word-clock inputs')
        take = takes[target['name']]
        if take['waveform_sha256'] != target['sha256'] or take['text'] != member['text']:
            raise ValueError('Current candidate WAV or reference changed')
        record = {'id': member['id'], 'partition': member['partition'], 'group': member['group'], 'arm': member['arm'],
                  'source_sha256': source['sha256'], 'target_sha256': target['sha256'], 'clocks': {}}
        for clock, lookup, index, hash_key, text_key in (('ctc',ctc,0,'hash','decoded'),('whisper',whisper,1,'input_sha256','transcript')):
            value = lookup.get(target['name'])
            if value is None:
                continue
            if value[hash_key] != target['sha256']:
                raise ValueError('Progress word clock refers to different PCM')
            source_edits = original['target_edits'][index]
            target_edits = word_error_counts(member['text'], value[text_key])[0]
            record['clocks'][clock] = {'base_edits': source_edits, 'candidate_edits': target_edits,
                                      'regression': target_edits > source_edits, 'transcript': value[text_key]}
        rows.append(record)
        groups[record['partition'],record['group'],record['arm']].append(record)
    summary = {}
    for (partition, group, arm), members in sorted(groups.items()):
        result = {'registered': len(members), 'clocks': {}}
        for clock in ('ctc','whisper'):
            subset = [row['clocks'][clock] for row in members if clock in row['clocks']]
            result['clocks'][clock] = {'observed': len(subset), 'base_edits': sum(row['base_edits'] for row in subset),
                'candidate_edits': sum(row['candidate_edits'] for row in subset),
                'regressed_cases': sum(row['regression'] for row in subset), 'exact_cases': sum(row['candidate_edits']==0 for row in subset)}
        result['known_regression_cases'] = sum(any(clock['regression'] for clock in row['clocks'].values()) for row in members)
        summary.setdefault(partition,{}).setdefault(group,{})[arm] = result
    return {'scope': 'Provisional word-count evidence only on exact paired original/candidate PCM. Partial Whisper prefix and completed CTC, before final merged word timing and identity qualification. A measured per-case edit regression already violates the all-words-retained guard. Absence of a measured regression never establishes a gate pass.',
            'registration_sha256': digest(root/'registration.json'), 'plan_sha256': digest(lex/'plan.json'),
            'baseline_decision_sha256': digest(prior/'decision.json'), 'ctc_complete': ctc_complete, 'whisper_complete': whisper_complete,
            'summary': summary, 'rows': rows}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--previous',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    result = score(args.root,args.previous)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=args.out.parent, delete=False) as pending:
        json.dump(result,pending,indent=2,ensure_ascii=False,allow_nan=False)
        pending.write('\n')
    os.replace(pending.name,args.out)
    print(json.dumps({'ctc_complete':result['ctc_complete'],'whisper_complete':result['whisper_complete'],'summary':result['summary']},ensure_ascii=False))


if __name__ == '__main__':
    main()
