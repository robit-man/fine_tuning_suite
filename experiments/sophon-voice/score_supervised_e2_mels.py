"""Measure actual causal decoder mels against the original same-voice source."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from audit_opening_breath import digest, read_pinned, write_json


def score(root, out):
    registration_path = root / 'registration.json'
    registration = read_pinned(registration_path, digest(registration_path))
    expected = {row['id'] for row in registration['rows'] if row['mode'] == 'same-voice'}
    rows, groups, receipts = [], defaultdict(list), {}
    for arm in ('base', 'epoch-1', 'epoch-2'):
        path = root / arm / 'summary.json'
        receipts[arm] = digest(path)
        summary = read_pinned(path, receipts[arm])
        if summary['registration_sha256'] != digest(registration_path):
            raise ValueError('Mel replay registration changed')
        members = [row for row in summary['rows'] if row['mode'] == 'same-voice']
        if len(members) != len(expected) or {row['id'] for row in members} != expected:
            raise ValueError('Incomplete same-voice mel panel')
        for row in members:
            source, actual = Path(row['target_file']), Path(row['mel_file'])
            if digest(source) != row['target_sha256'] or digest(actual) != row['mel_sha256']:
                raise ValueError('Measured or generated mel identity changed')
            wanted = load_file(source)['mel'].reshape(80, -1)
            generated = load_file(actual)['mel'].reshape(80, -1)
            if wanted.shape != generated.shape or not np.isfinite(generated).all():
                raise ValueError('Actual causal mel clock or value changed')
            error = generated - wanted
            transitions = np.abs(np.diff(error, axis=-1))
            joins = transitions[:, 15::16]
            result = {'id': row['id'], 'arm': arm, 'kind': row['kind'], 'style': row['style'],
                      'source_sha256': row['target_sha256'], 'generated_sha256': row['mel_sha256'],
                      'frames': wanted.shape[-1], 'joins': joins.shape[-1],
                      'mel_mse': float(np.mean(error ** 2)), 'mel_mae': float(np.mean(np.abs(error))),
                      'mean_transition_error': float(transitions.mean()) if transitions.size else None,
                      'mean_packet_join_error': float(joins.mean()) if joins.size else None}
            rows.append(result)
            groups[row['kind'], arm].append(result)
    metrics = ('mel_mse', 'mel_mae', 'mean_transition_error', 'mean_packet_join_error')
    aggregate = {}
    for (kind, arm), entries in groups.items():
        stats = {'cases': len(entries)}
        for metric in metrics:
            observed = [row[metric] for row in entries if row[metric] is not None]
            stats[metric] = {'median': float(np.median(observed)) if observed else None, 'scored': len(observed)}
        aggregate.setdefault(kind, {})[arm] = stats
    write_json(out, {'scope': 'Actual causal E2 generated mel comparison with exact measured same-voice source mel. Error across the native 16-frame packet join measures spectral reconstruction, independently of perceived output. Independent transcript, voice and PCM quality gates remain separate.',
                     'registration_sha256': digest(registration_path), 'capture_sha256': receipts,
                     'summary': aggregate, 'rows': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    score(args.root, args.out)
