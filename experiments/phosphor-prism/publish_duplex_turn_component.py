"""Publish one qualified native acoustic turn package to both Phosphor bundles."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, get_token, hf_hub_download


REPOSITORIES = ('cudabenchmarktest/Phosphor', 'cudabenchmarktest/Phosphor-Prism')
PREFIX = 'speech/duplex-turn/'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--deployment-evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    package = json.loads((args.package / 'package.json').read_text())
    qualification = json.loads((args.package / 'qualification.json').read_text())
    deployment = json.loads(args.deployment_evidence.read_text())
    required = ('within_pause_false_release', 'backchannel_false_release', 'handoff_teacher_retention')
    if not all(qualification['gates'].get(name) is True for name in required):
        raise ValueError('acoustic qualification has an unmet gate')
    if deployment['package_sha256'] != digest(args.package / 'package.json'):
        raise ValueError('deployment receipt belongs to another package')
    for variant in ('Phosphor', 'Phosphor-Prism'):
        record = deployment['variants'][variant]
        if record['passed'] is not True or digest(Path(record['receipt'])) != record['sha256']:
            raise ValueError(f'actual deployment qualification incomplete for {variant}')
    for name, info in package['files'].items():
        path = args.package / name
        if digest(path) != info['sha256'] or path.stat().st_size != info['size_bytes']:
            raise ValueError(f'qualified component changed: {name}')
    token = get_token()
    if not token:
        raise RuntimeError('Hugging Face publish credential unavailable')
    api = HfApi()
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for repo in REPOSITORIES:
        name = repo.rsplit('/', 1)[1]
        out = args.output / name
        out.mkdir(exist_ok=True)
        revision = api.model_info(repo, revision='main', files_metadata=True, token=False).sha
        originals = {filename: Path(hf_hub_download(repo, filename, revision=revision, token=False))
                     for filename in ('manifest.json', 'README.md', 'SHA256SUMS')}
        manifest = json.loads(originals['manifest.json'].read_text())
        inventory = manifest.get('weights', manifest.get('files'))
        size_key = 'size_bytes' if 'size_bytes' in next(iter(inventory.values())) else 'size'
        for filename, info in package['files'].items():
            path = PREFIX + filename
            inventory[path] = {'sha256': info['sha256'], size_key: info['size_bytes']}
            manifest.setdefault('voice_components', {})['duplex_turn_' + filename.replace('.', '_').replace('-', '_')] = {
                'path': path, 'sha256': info['sha256']}
        manifest['duplex_turn_qualification'] = {'source_encoder_revision': qualification['encoder_revision'],
                                                'source_score_sha256': qualification['source_score_sha256'],
                                                'deployment_receipt_sha256': digest(args.deployment_evidence),
                                                'rollback_revision': revision}
        write_json(out / 'manifest.json', manifest)
        readme = originals['README.md'].read_text()
        if '## Native duplex turn component' not in readme:
            readme += ('\n\n## Native duplex turn component\n\n'
                       'The qualified component preserves the original DuplexJev acoustic encoder and a calibrated '
                       'learned four-way turn readout. Compatible harnesses use it concurrently with microphone capture '
                       'and speculative response preparation. See the [qualification receipt](speech/duplex-turn/qualification.json).\n')
        (out / 'README.md').write_text(readme)
        sums = dict((filename.strip(), hash_value) for hash_value, filename in
                    (line.split(maxsplit=1) for line in originals['SHA256SUMS'].read_text().splitlines() if line.strip()))
        updates = {PREFIX + name: args.package / name for name in package['files']}
        updates.update({filename: out / filename for filename in ('manifest.json', 'README.md')})
        sums.update({name: digest(path) for name, path in updates.items()})
        (out / 'SHA256SUMS').write_text(''.join(f'{value}  {path}\n' for path, value in sums.items()))
        updates['SHA256SUMS'] = out / 'SHA256SUMS'
        commit = api.create_commit(repo_id=repo, repo_type='model', token=token, revision='main', parent_commit=revision,
                                   commit_message='Add qualified native DuplexJev acoustic turn component',
                                   operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
                                               for name, path in updates.items()])
        for filename, local in updates.items():
            if digest(Path(hf_hub_download(repo, filename, revision=commit.oid, token=False))) != digest(local):
                raise RuntimeError(f'public component readback failed: {repo}/{filename}')
        results[name] = {'repo': repo, 'revision': commit.oid, 'rollback_revision': revision,
                         'package_sha256': digest(args.package / 'package.json')}
        write_json(out / 'public-verification.json', results[name])
        print(json.dumps(results[name]), flush=True)
    write_json(args.output / 'public-verification.json', results)


if __name__ == '__main__':
    main()
