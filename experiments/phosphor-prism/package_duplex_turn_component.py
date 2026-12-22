"""Stage a verified native acoustic turn component for both model bundles."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('encoder', 'readout', 'qualification', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    acoustic = json.loads((args.encoder / 'encoder.json').read_text())
    readout = json.loads((args.readout / 'readout.json').read_text())
    qualification = json.loads(args.qualification.read_text())
    required = ('within_pause_false_release', 'backchannel_false_release', 'handoff_teacher_retention')
    if not all(qualification['gates'].get(name) is True for name in required):
        raise ValueError('frozen acoustic qualification did not pass all applicable gates')
    if qualification['checkpoint_sha256'] != readout['readout_sha256']:
        raise ValueError('frozen score belongs to a different readout')
    args.output.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, info in acoustic['files'].items():
        source = args.encoder / name
        if digest(source) != info['sha256'] or source.stat().st_size != info['size_bytes']:
            raise ValueError(f'original encoder package changed: {name}')
        files[name] = source
    files['encoder.json'] = args.encoder / 'encoder.json'
    files['readout.json'] = args.readout / 'readout.json'
    files['readout.safetensors'] = args.readout / 'readout.safetensors'
    if digest(files['readout.safetensors']) != readout['readout_sha256']:
        raise ValueError('readout weight digest changed')
    qualification.update(encoder_sha256=acoustic['files']['encoder.safetensors']['sha256'],
                         encoder_revision=acoustic['revision'], source_score_sha256=digest(args.qualification))
    (args.output / 'qualification.json').write_text(json.dumps(qualification, indent=2) + '\n')
    for name, source in files.items():
        shutil.copyfile(source, args.output / name)
    inventory = {name: {'sha256': digest(args.output / name), 'size_bytes': (args.output / name).stat().st_size}
                 for name in (*files, 'qualification.json')}
    (args.output / 'package.json').write_text(json.dumps({'schema': 1, 'files': inventory}, indent=2) + '\n')
    print(json.dumps({'files': len(inventory), 'total_bytes': sum(row['size_bytes'] for row in inventory.values())}), flush=True)


if __name__ == '__main__':
    main()
