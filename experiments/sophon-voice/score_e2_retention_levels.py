"""Measure stock-relative and original-source speech levels for a frozen native E2 panel."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, write_json
from score_e2_word_progress import verify_manifest
from score_native_e2_level_calibration import delta, load, profile, summarize


def score(root: Path) -> None:
    verify_manifest(root / 'render-evidence.sha256')
    arm = load(root / 'qualification-contract.json')['arm']
    registration = load(root / 'registration.json')
    baseline = load(root / 'base/summary.json')
    candidate = load(root / arm / 'summary.json')
    pin = digest(root / 'registration.json')
    if baseline['registration_sha256'] != pin or candidate['registration_sha256'] != pin:
        raise ValueError('Frozen level comparison registration changed')
    expected = {row['id']: row for row in registration['rows']}
    before = {row['id']: row for row in baseline['rows']}
    after = {row['id']: row for row in candidate['rows']}
    if set(expected) != set(before) or set(expected) != set(after):
        raise ValueError('Incomplete frozen level comparison')
    cache = {}
    rows = []
    for key, item in expected.items():
        stock = before[key]
        generated = after[key]
        original = profile(item['source'], item['source_sha256'], cache)
        control = profile(stock['file'], stock['sha256'], cache)
        target = profile(generated['file'], generated['sha256'], cache)
        rows.append({
            'id': key, 'partition': item['partition'], 'group': item['group'],
            'source_sha256': item['source_sha256'], 'baseline_sha256': stock['sha256'],
            'target_sha256': generated['sha256'], 'source': original,
            'baseline': control, 'target': target,
            'base_minus_source': delta(control, original),
            'target_minus_source': delta(target, original),
            'target_minus_base': delta(target, control),
        })
    comparisons = ('base_minus_source', 'target_minus_source', 'target_minus_base')
    write_json(root / 'levels.json', {
        'scope': 'Original continuous PCM. Fixed 20 ms speech-band levels versus exact stock and original source.',
        'arm': arm, 'registration_sha256': pin,
        'render_evidence_sha256': digest(root / 'render-evidence.sha256'),
        'summary': summarize(rows, ('partition', 'group'), comparisons),
        'rows': rows,
    })


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, required=True)
    score(cli.parse_args().root)
