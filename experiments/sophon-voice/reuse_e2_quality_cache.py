"""Reuse sealed original-level SQUIM results when new E2 arms share actual PCM."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json


def prepare(teacher, previous, out):
    source = teacher / 'reference-free-quality.json'
    prior = previous / 'quality/quality.json'
    native = read_pinned(source, digest(source))
    measured = read_pinned(prior, digest(prior))
    if native['model_sha256'] != measured['model_sha256']:
        raise ValueError('SQUIM estimator identity changed across the existing receipts')
    plan_path = previous / 'quality/lexical/plan.json'
    plan = read_pinned(plan_path, digest(plan_path))
    if len(measured['rows']) != len(plan['members']):
        raise ValueError('Previous actual waveform quality report is incomplete')
    cache = {}
    for row in native['rows']:
        for role in ('source', 'target'):
            score = row[role + '_scores']
            if score['status'] == 'scored':
                cache[row[role + '_sha256']] = score
    for expected, row in zip(plan['members'], measured['rows'], strict=True):
        for role in ('source', 'target'):
            if expected[role] != row[role]:
                raise ValueError('Existing quality report refers to a different registered waveform')
            score = row[role + '_quality']
            if score['status'] == 'scored':
                cache[row[role]['sha256']] = score
    out.mkdir()
    write_json(out / 'reference-free-quality.json', {
        'scope': 'Exact original PCM quality scores from the prior pinned provider and native E2 comparisons.',
        'model_sha256': measured['model_sha256'], 'provider_quality_sha256': digest(source),
        'previous_quality_sha256': digest(prior), 'previous_plan_sha256': digest(plan_path),
        'rows': [{'source_sha256': pin, 'target_sha256': pin, 'source_scores': score, 'target_scores': score}
                 for pin, score in sorted(cache.items())],
    })


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('teacher', 'previous', 'out'):
        cli.add_argument('--' + name, type=Path, required=True)
    args = cli.parse_args()
    prepare(args.teacher, args.previous, args.out)
