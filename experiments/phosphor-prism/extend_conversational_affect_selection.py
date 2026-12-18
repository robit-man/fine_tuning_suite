"""Add independent conversational contexts across every expressive delivery grade."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from extend_affect_selection_curriculum import merge
from extend_neutral_affect_selection import normalized
from prepare_affect_selection_curriculum import GRADES, STYLES, dialogue_rows, digest, render, write
from repair_affect_selection_recordings import verified_source


def register(args, original):
    rows = dialogue_rows(args.dialogue)
    prior = original['registration.json']['rows']
    for field in ('id', 'family', 'request', 'spoken_reply'):
        previous = {normalized(row[field]) for row in prior}
        added = [normalized(row[field]) for row in rows]
        if len(set(added)) != len(added) or previous.intersection(added):
            raise ValueError(f'New conversational examples overlap prior {field}')
    counts = Counter((row['partition'], row['style'], row['grade']) for row in rows)
    expected = {
        (partition, style, grade): count
        for partition, count in (('fit', 2), ('internal-calibration', 1), ('separate-validation', 1))
        for style in STYLES
        for grade in GRADES
    }
    if counts != expected or any(row['mode'] != 'conversation' for row in rows):
        raise ValueError('Every expressive grade needs two independent fitting and one calibration and held conversation')
    plan = {
        'scope': 'Independent conversational delivery contexts across all expressive styles and grades, preserving original registered sources, lexical misses and split boundaries.',
        'source_evidence_sha256': args.source_sha256,
        'dialogue_sha256': digest(args.dialogue),
        'rows': rows,
        'counts': [{'partition': p, 'style': s, 'grade': g, 'count': n} for (p, s, g), n in sorted(counts.items())],
    }
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = args.out / 'registration.json'
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError('Existing conversational registration changed')
    else:
        write(path, plan)
    print({'rows': len(rows), 'partitions': dict(Counter(row['partition'] for row in rows))}, flush=True)
    return plan


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'capture', 'merge'))
    for name in ('source', 'out', 'dialogue', 'voice-map'):
        cli.add_argument('--' + name, type=Path, required=name != 'voice-map')
    cli.add_argument('--source-sha256', required=True)
    cli.add_argument('--worker-url')
    args = cli.parse_args()
    args.voice = None
    source = verified_source(args.source, args.source_sha256)
    registration = register(args, source)
    if args.mode == 'capture':
        render(args, registration)
    elif args.mode == 'merge':
        merge(args, source, registration)
