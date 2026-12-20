"""Score disjoint native PCM shards and rebind their exact case receipts to the full run."""

from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import time

from audit_opening_breath import digest, read_pinned, write_json
from score_e2_word_progress import verify_manifest


def register(args):
    verify_manifest(args.root / 'render-evidence.sha256')
    verify_manifest(args.teacher / 'evidence.sha256')
    parent = read_pinned(args.root / 'registration.json', digest(args.root / 'registration.json'))
    capture = read_pinned(args.root / 'capture.json', digest(args.root / 'capture.json'))
    if (capture['registration_sha256'] != digest(args.root / 'registration.json')
            or capture['original_pcm_exact'] != len(parent['rows'])):
        raise ValueError('Complete exact original PCM capture required')
    by_id = {row['id']: row for row in capture['rows']}
    archive = read_pinned(args.teacher / 'measurement.json', digest(args.teacher / 'measurement.json'))
    known = {(arm['sha256'], row['text']) for row in archive['rows'] for arm in row['arms'].values()}
    new = set()
    for row in parent['rows']:
        take = by_id[row['id']]
        for member in {'approved': take['approved'], **take['arms']}.values():
            key = (member['sha256'], row['text'])
            if key in known:
                continue
            if key in new:
                raise ValueError('New recognition inputs span repeated exact PCM and text; shard them together before scoring')
            new.add(key)
    remaining = len(parent['rows']) - args.start
    if not 0 < args.start < len(parent['rows']) or not 0 < args.workers <= remaining:
        raise ValueError('Invalid contiguous native scoring shard allocation')
    args.out.mkdir(parents=True, exist_ok=True)
    shards = []
    for index in range(args.workers):
        start = args.start + (remaining * index) // args.workers
        end = args.start + (remaining * (index + 1)) // args.workers
        path = args.out / f'shard-{index + 1}'
        path.mkdir()
        rows = parent['rows'][start:end]
        ids = [row['id'] for row in rows]
        write_json(path / 'registration.json', {**parent, 'rows': rows})
        write_json(path / 'capture.json', {**capture, 'registration_sha256': digest(path / 'registration.json'),
                                          'original_pcm_exact': len(rows), 'rows': [by_id[name] for name in ids]})
        pins = [args.root / 'render-evidence.sha256', path / 'registration.json', path / 'capture.json']
        (path / 'render-evidence.sha256').write_text(''.join(f'{digest(pin)}  {pin}\n' for pin in pins))
        shards.append({'path': str(path), 'start': start, 'stop': end, 'ids': ids,
                       'registration_sha256': digest(path / 'registration.json'),
                       'capture_sha256': digest(path / 'capture.json')})
    plan = {'scope': 'Disjoint auxiliary CPU recognition shards on complete original captured fitting PCM. '
             'Full parent score remains authoritative. Every completed exact case is rebound only after matching '
             'the original rendered assets, source roster, original recognizer and speaker teacher. No held input.',
            'root': str(args.root), 'registration_sha256': digest(args.root / 'registration.json'),
            'capture_sha256': digest(args.root / 'capture.json'), 'teacher': str(args.teacher),
            'teacher_sha256': digest(args.teacher / 'teacher.json'),
            'teacher_evidence_sha256': digest(args.teacher / 'evidence.sha256'),
            'speaker_manifest': str(args.speaker_manifest), 'speaker_manifest_sha256': digest(args.speaker_manifest),
            'scorer_sha256': digest(args.scorer), 'start': args.start, 'workers': args.workers,
            'full_cases': len(parent['rows']), 'exact_prior_members': len(known),
            'distinct_new_members': len(new), 'shards': shards}
    write_json(args.out / 'shards.json', plan)
    print({'parent_prefix': args.start, 'auxiliary_cases': remaining, 'shards': args.workers,
           'distinct_new_members': len(new)}, flush=True)


def rebind(args, plan, shard, path, parent_members):
    name = path.stem
    if name not in shard['ids']:
        raise ValueError('Unexpected scored case in native auxiliary shard')
    pin = digest(path)
    case = read_pinned(path, pin)
    child_identity = {'registration_sha256': shard['registration_sha256'],
                      'capture_sha256': shard['capture_sha256'], 'teacher_sha256': plan['teacher_sha256'],
                      'speaker_manifest_sha256': plan['speaker_manifest_sha256']}
    expected = parent_members[name]
    if (case['id'] != name or case['identity'] != child_identity or case['arms'].keys() != expected.keys()
            or any(case['arms'][arm]['sha256'] != member['sha256'] or case['arms'][arm]['file'] != member['file']
                   or digest(Path(member['file'])) != member['sha256'] for arm, member in expected.items())):
        raise ValueError('Auxiliary native score differs from full captured PCM or teacher settings')
    parent = {**case, 'identity': {**child_identity, 'registration_sha256': plan['registration_sha256'],
                                  'capture_sha256': plan['capture_sha256']}}
    destination = args.root / 'scored-cases' / path.name
    temp = args.out / 'rebind-staging' / f'{path.stem}.{os.getpid()}.json'
    write_json(temp, parent)
    try:
        # Atomic no-overwrite publish. The sequential parent may have already
        # completed a boundary case; preserve its record in that event.
        os.link(temp, destination)
        inserted = True
    except FileExistsError:
        previous = read_pinned(destination, digest(destination))
        if previous['id'] != name or previous['identity'] != parent['identity'] or previous['arms'].keys() != expected.keys():
            raise ValueError('Existing full-run native score changed')
        for arm, member in expected.items():
            if previous['arms'][arm]['sha256'] != member['sha256']:
                raise ValueError('Existing full-run native score refers to different PCM')
        inserted = False
    finally:
        temp.unlink(missing_ok=True)
    return {'id': name, 'child_file': str(path), 'child_sha256': pin, 'parent_file': str(destination),
            'parent_sha256': digest(destination), 'inserted': inserted}


def run(args):
    plan = read_pinned(args.out / 'shards.json', digest(args.out / 'shards.json'))
    verify_manifest(args.root / 'render-evidence.sha256')
    if (str(args.root) != plan['root'] or digest(args.root / 'registration.json') != plan['registration_sha256']
            or digest(args.root / 'capture.json') != plan['capture_sha256']
            or digest(args.teacher / 'evidence.sha256') != plan['teacher_evidence_sha256']
            or digest(args.scorer) != plan['scorer_sha256']
            or digest(args.speaker_manifest) != plan['speaker_manifest_sha256']):
        raise ValueError('Full captured PCM, scorer or teacher changed')
    captured = read_pinned(args.root / 'capture.json', plan['capture_sha256'])
    parent_members = {row['id']: {'approved': row['approved'], **row['arms']} for row in captured['rows']}
    (args.out / 'rebind-staging').mkdir(exist_ok=True)
    journal = args.out / 'rebound-cases'
    journal.mkdir(exist_ok=True)
    workers = []
    outcomes = {}
    try:
        for shard in plan['shards']:
            path = Path(shard['path'])
            verify_manifest(path / 'render-evidence.sha256')
            log = (path / 'score.log').open('wb')
            command = [str(args.native), '-u', '-c',
                       'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")',
                       str(args.deps), str(args.scorer), 'score', '--out', str(path), '--plan-sha256', shard['registration_sha256'],
                       '--teacher', str(args.teacher), '--speaker-teacher', str(args.speaker_teacher),
                       '--speaker-manifest', str(args.speaker_manifest), '--threads', str(args.threads)]
            workers.append((shard, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT), log))
        total = sum(len(shard['ids']) for shard in plan['shards'])
        seen = set()
        for path in journal.glob('*.json'):
            record = read_pinned(path, digest(path))
            if (digest(Path(record['child_file'])) != record['child_sha256']
                    or digest(Path(record['parent_file'])) != record['parent_sha256']):
                raise ValueError('Previously rebound native score changed')
            seen.add(record['id'])
        while True:
            for shard, worker, _ in workers:
                for path in (Path(shard['path']) / 'scored-cases').glob('*.json'):
                    if path.stem in seen:
                        continue
                    result = rebind(args, plan, shard, path, parent_members)
                    write_json(journal / path.name, result)
                    seen.add(path.stem)
                    print(f'rebound {len(seen)}/{total} {path.stem} inserted={result["inserted"]}', flush=True)
            if all(worker.poll() is not None for _, worker, _ in workers):
                # Each child publishes its case journal atomically before its
                # final decision. One final sweep handles the last write.
                for shard, worker, _ in workers:
                    for path in (Path(shard['path']) / 'scored-cases').glob('*.json'):
                        if path.stem not in seen:
                            result = rebind(args, plan, shard, path, parent_members)
                            write_json(journal / path.name, result)
                            seen.add(path.stem)
                            print(f'rebound {len(seen)}/{total} {path.stem} inserted={result["inserted"]}', flush=True)
                    outcomes[shard['path']] = worker.returncode
                break
            time.sleep(3)
        write_json(args.out / 'result.json', {'scope': plan['scope'], 'cases': total, 'rebound': len(seen),
            'child_exit_codes': outcomes, 'inserted': sum(read_pinned(p, digest(p))['inserted'] for p in journal.glob('*.json'))})
        pins = [args.out / 'shards.json', args.out / 'result.json', *sorted(journal.glob('*.json'))]
        (args.out / 'evidence.sha256').write_text(''.join(f'{digest(pin)}  {pin}\n' for pin in pins))
        if len(seen) != total or any(outcomes.values()):
            raise RuntimeError('An auxiliary score shard failed; parent sequential score retains authoritative coverage')
    finally:
        for _, worker, log in workers:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()
            log.close()


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'run'))
    for name in ('root', 'out', 'teacher', 'speaker-teacher', 'speaker-manifest', 'scorer', 'native', 'deps'):
        cli.add_argument('--' + name, type=Path, required=name in ('root', 'out', 'teacher', 'speaker-manifest', 'scorer'))
    cli.add_argument('--start', type=int, default=227)
    cli.add_argument('--workers', type=int, default=3)
    cli.add_argument('--threads', type=int, default=2)
    args = cli.parse_args()
    (register if args.mode == 'register' else run)(args)
