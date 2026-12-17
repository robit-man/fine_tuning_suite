"""Compare the frozen acoustic candidate and exact reused measured-mel baseline."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from audit_opening_breath import digest, read_pinned, write_json


def load(path):
    return read_pinned(path, digest(path))


def score(root, previous):
    registration = load(root / 'registration.json')
    selection = load(root / 'qualification-contract.json')
    old = load(previous / 'mel-score.json')
    if old['registration_sha256'] != digest(previous / 'registration.json'):
        raise ValueError('Previous measured-mel evaluation registration changed')
    baseline = load(root / 'base/summary.json')
    candidate = load(root / selection['arm'] / 'summary.json')
    if any(item['registration_sha256'] != digest(root / 'registration.json') for item in (baseline, candidate)):
        raise ValueError('Actual candidate or baseline capture changed')
    expected = {row['id'] for row in registration['rows'] if row['mode'] == 'same-voice'}
    old_rows = {row['id']:row for row in old['rows'] if row['arm'] == 'base'}
    base_rows = {row['id']:row for row in baseline['rows'] if row['mode'] == 'same-voice'}
    new_rows = {row['id']:row for row in candidate['rows'] if row['mode'] == 'same-voice'}
    if set(old_rows) != expected or set(base_rows) != expected or set(new_rows) != expected:
        raise ValueError('Measured native acoustic evaluation lacks a source case')
    results, groups = [], defaultdict(list)
    for name in sorted(expected):
        prior, base, row = old_rows[name], base_rows[name], new_rows[name]
        if prior['source_sha256'] != base['target_sha256'] or prior['generated_sha256'] != base['mel_sha256']:
            raise ValueError('Previous baseline score describes different measured or generated mel')
        source, actual = Path(row['target_file']), Path(row['mel_file'])
        if digest(source) != row['target_sha256'] or digest(actual) != row['mel_sha256']:
            raise ValueError('Frozen measured or generated mel changed')
        wanted = load_file(source)['mel'].reshape(80,-1)
        generated = load_file(actual)['mel'].reshape(80,-1)
        if generated.shape != wanted.shape or not np.isfinite(generated).all():
            raise ValueError('Native mel shape or finiteness changed')
        error = generated-wanted
        transitions = np.abs(np.diff(error,axis=-1))
        joins = transitions[:,15::16]
        result = {'id':name,'arm':selection['arm'],'kind':row['kind'],'style':row['style'],
            'source_sha256':row['target_sha256'],'generated_sha256':row['mel_sha256'],
            'frames':wanted.shape[-1],'joins':joins.shape[-1],
            'mel_mse':float(np.mean(error**2)),'mel_mae':float(np.mean(np.abs(error))),
            'mean_transition_error':float(transitions.mean()) if transitions.size else None,
            'mean_packet_join_error':float(joins.mean()) if joins.size else None}
        for item in (prior,result):
            results.append(item)
            groups[item['kind'],item['arm']].append(item)
    summary = {}
    for (kind,arm), rows in groups.items():
        values = {'cases':len(rows)}
        for metric in ('mel_mse','mel_mae','mean_transition_error','mean_packet_join_error'):
            observed = [row[metric] for row in rows if row[metric] is not None]
            values[metric] = {'median':float(np.median(observed)) if observed else None,'scored':len(observed)}
        summary.setdefault(kind,{})[arm] = values
    write_json(root/'mel-score.json', {'scope':'Actual native causal measured-mel and packet-join error. Exact previous baseline evidence reused by matching mel hashes. Independent PCM voice and audibility gates separate.',
        'registration_sha256':digest(root/'registration.json'),'baseline_score_sha256':digest(previous/'mel-score.json'),
        'candidate_capture_sha256':digest(root/selection['arm']/'summary.json'),'summary':summary,'rows':results})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--previous',type=Path,required=True)
    args = cli.parse_args()
    score(args.root,args.previous)
