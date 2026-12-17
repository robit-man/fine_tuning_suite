"""Rebind an exactly matching native E2 baseline to an expanded training registration."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json


def reuse(previous, root):
    previous_registration = previous / 'registration.json'
    registration = root / 'registration.json'
    old = read_pinned(previous_registration, digest(previous_registration))
    new = read_pinned(registration, digest(registration))
    if {k: v for k, v in old.items() if k != 'dataset_sha256'} != {
            k: v for k, v in new.items() if k != 'dataset_sha256'}:
        raise ValueError('Native baseline inputs, conditions or panel changed')
    path = previous / 'base/summary.json'
    summary = read_pinned(path, digest(path))
    if summary['registration_sha256'] != digest(previous_registration) or summary['checkpoint_sha256'] is not None:
        raise ValueError('Existing baseline was not the unmodified renderer')
    if summary['arm'] != 'base' or {row['id'] for row in summary['rows']} != {row['id'] for row in new['rows']}:
        raise ValueError('Incomplete existing native baseline')
    for row in summary['rows']:
        for key, checksum in [('file', 'sha256'), ('mel_file', 'mel_sha256')]:
            if digest(Path(row[key])) != row[checksum]:
                raise ValueError('Existing actual PCM or mel changed')
    folder = root / 'base'
    folder.mkdir()
    write_json(folder / 'summary.json', {
        **summary, 'registration_sha256': digest(registration),
        'reused_capture_sha256': digest(path), 'reused_registration_sha256': digest(previous_registration),
        'reused_capture_path': str(path),
    })


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--previous', type=Path, required=True)
    cli.add_argument('--root', type=Path, required=True)
    args = cli.parse_args()
    reuse(args.previous, args.root)
