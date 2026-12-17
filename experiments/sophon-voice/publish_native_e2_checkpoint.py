"""Update both active Phosphor Hub native E2 bundles from one verified package."""
from argparse import ArgumentParser
from pathlib import Path
import json

from huggingface_hub import CommitOperationAdd, HfApi, get_token, hf_hub_download

from audit_opening_breath import digest, read_pinned, write_json
from score_e2_word_progress import verify_manifest


REPOSITORIES = {
    'Phosphor': 'cudabenchmarktest/Phosphor',
    'Phosphor-Prism': 'cudabenchmarktest/Phosphor-Prism',
}
MODEL = 'speech/e2/model.safetensors'
CHECKPOINT = 'speech/checkpoints/2026-12-17-provider-rich/checkpoint.json'


def load(path):
    return read_pinned(path, digest(path))


def stage(args):
    verify_manifest(args.root / 'package-evidence.sha256')
    verify_manifest(args.evaluation / 'decision-evidence.sha256')
    verify_manifest(args.audition / 'playback-evidence.sha256')
    verify_manifest(args.approval / 'listening-evidence.sha256')
    package = load(args.root / 'package.json')
    replay = load(args.root / 'replay-verification.json')
    if replay['exact_pcm'] != replay['cases'] or replay['exact_mel'] != replay['cases']:
        raise ValueError('Production weight package did not reproduce the selected actual PCM/mel')
    model = args.root / 'model/e2/model.safetensors'
    if digest(model) != package['merged']['sha256']:
        raise ValueError('Production weight file changed')
    decision = load(args.evaluation / 'decision.json')
    lexical = load(args.evaluation / 'lexical/decision.json')['summary']
    cue_cases = []
    for playlist in ('playlist-1.json', 'playlist-2.json'):
        for row in load(args.audition / playlist)['rows']:
            if row['arm'] != 'provider-rich-final':
                raise ValueError('Operator selected playback does not match the package checkpoint')
            cue_cases.append({'id': row['id'], 'style': row['style'], 'sha256': row['sha256']})
    api = HfApi()
    revisions = {}
    for name, repo in REPOSITORIES.items():
        info = api.model_info(repo, revision='main', files_metadata=True, token=False)
        file = next(item for item in info.siblings if item.rfilename == MODEL)
        old_hash = file.lfs.sha256
        if old_hash not in (package['original']['sha256'], package['merged']['sha256']):
            raise ValueError(f'Active {name} native decoder lineage changed; inspect before publishing')
        revisions[name] = info.sha
    descriptor = {
        'schema': 'phosphor.voice.active-native-e2-checkpoint.v1',
        'activation': 'active speech/e2/model.safetensors',
        'source_revision': package['source_revision'],
        'checkpoint_sha256': package['checkpoint_sha256'],
        'base_e2': package['original'], 'active_e2': package['merged'],
        'tensor_inventory': {'changed': len(package['changed_tensors']),
                             'unchanged': package['unchanged_tensors']},
        'rollback_revisions': revisions,
        'actual_replay': {'cases': replay['cases'], 'exact_pcm': replay['exact_pcm'],
                          'exact_mel': replay['exact_mel']},
        'evaluation': {'cohort_decisions': decision['decisions'],
                       'independent_words': lexical,
                       'release_basis': 'Operator approved activation after original-level default native voice listening across 17 affectation recordings. Independent cohort gates retain their measured outcomes.',
                       'audition_cases': cue_cases,
                       'scope': 'Fixed code-transfer and native-history component replay. Conversational cue selection and physical deployed voice qualification are separate.'},
        'provenance': {'package_evidence_sha256': digest(args.root / 'package-evidence.sha256'),
                       'evaluation_evidence_sha256': digest(args.evaluation / 'decision-evidence.sha256'),
                       'audition_evidence_sha256': digest(args.audition / 'playback-evidence.sha256')}
    }
    out = args.root / 'publication'
    out.mkdir(exist_ok=True)
    write_json(out / 'checkpoint.json', descriptor)
    plan = {}
    for name, repo in REPOSITORIES.items():
        target = out / name
        target.mkdir()
        revision = revisions[name]
        files = {filename: Path(hf_hub_download(repo, filename, revision=revision, token=False))
                 for filename in ('manifest.json', 'README.md', 'SHA256SUMS')}
        manifest = load(files['manifest.json'])
        inventory = manifest.get('weights', manifest.get('files'))
        size_key = 'size_bytes' if 'size_bytes' in inventory[MODEL] else 'size'
        inventory[MODEL] = {**inventory[MODEL], 'sha256': package['merged']['sha256'],
                            size_key: package['merged']['bytes']}
        descriptor_file = out / 'checkpoint.json'
        inventory[CHECKPOINT] = {'sha256': digest(descriptor_file), size_key: descriptor_file.stat().st_size}
        manifest.setdefault('voice_components', {})['december_17_active_native_e2'] = {
            'schema': descriptor['schema'], 'path': CHECKPOINT, 'sha256': digest(descriptor_file),
            'runtime_weight': MODEL, 'status': 'active', 'qualification': 'operator-authorized with independent cohort results recorded'}
        previous = manifest['voice_components'].get('december_16_evaluation_checkpoint')
        if previous:
            previous['base_revision'] = revision
        write_json(target / 'manifest.json', manifest)
        readme = files['README.md'].read_text()
        readme += ('\n\n## December 17 active native voice checkpoint\n\n'
                   'The bundled speech E2 model now incorporates the completed provider-rich native acoustic checkpoint. '
                   'The original Talker, HiFT and bundled voice conditioning remain part of the same speech stack. '
                   'The operator approved the sampled affectation delivery. The '
                   '[release evaluation](speech/checkpoints/2026-12-17-provider-rich/checkpoint.json) documents the '
                   'exact production weight replay and outstanding independent word and identity gates. '
                   'The December 16 opt-in control checkpoint refers to its original base revision; '
                   'use its recorded base assets for historical comparisons.\n')
        (target / 'README.md').write_text(readme)
        sums = {}
        for line in files['SHA256SUMS'].read_text().splitlines():
            value, path = line.split(maxsplit=1)
            sums[path.strip()] = value
        sums.update({MODEL: package['merged']['sha256'], CHECKPOINT: digest(descriptor_file),
                     'manifest.json': digest(target / 'manifest.json'), 'README.md': digest(target / 'README.md')})
        (target / 'SHA256SUMS').write_text(''.join(f'{value}  {path}\n' for path, value in sums.items()))
        plan[name] = {'repo': repo, 'parent_commit': revision,
                      'files': {MODEL: str(model), CHECKPOINT: str(descriptor_file),
                                **{file: str(target / file) for file in files}},
                      'sha256': {file: sums[file] for file in (MODEL, CHECKPOINT, 'manifest.json', 'README.md', 'SHA256SUMS') if file in sums}}
        plan[name]['sha256']['SHA256SUMS'] = digest(target / 'SHA256SUMS')
    write_json(out / 'plan.json', plan)


def publish(root):
    out = root / 'publication'
    plan = load(out / 'plan.json')
    token = get_token()
    if not token:
        raise RuntimeError('No authenticated Hub credential is available')
    api = HfApi()
    revisions = {}
    for name, entry in plan.items():
        receipt = out / name / 'published.json'
        for path, filename in entry['files'].items():
            if digest(Path(filename)) != entry['sha256'][path]:
                raise ValueError(f'Staged publication file changed: {path}')
        if receipt.exists():
            revision = load(receipt)['commit']
        else:
            info = api.model_info(entry['repo'], revision='main', files_metadata=True, token=False)
            if info.sha != entry['parent_commit']:
                # A successful commit followed by a lost response is recoverable.
                current = Path(hf_hub_download(entry['repo'], CHECKPOINT, revision=info.sha, token=False))
                if digest(current) != entry['sha256'][CHECKPOINT]:
                    raise ValueError(f'Unexpected concurrent changes in {entry["repo"]}')
                revision = info.sha
            else:
                commit = api.create_commit(repo_id=entry['repo'], repo_type='model', revision='main',
                    parent_commit=entry['parent_commit'], token=token,
                    commit_message='Activate operator-approved provider-rich native speech E2 checkpoint',
                    operations=[CommitOperationAdd(path_in_repo=path, path_or_fileobj=filename)
                                for path, filename in entry['files'].items()])
                revision = commit.oid
            write_json(receipt, {'repo': entry['repo'], 'commit': revision, 'parent_commit': entry['parent_commit']})
        public = api.model_info(entry['repo'], revision=revision, files_metadata=True, token=False)
        siblings = {item.rfilename: item for item in public.siblings}
        weight = siblings[MODEL]
        if weight.lfs.sha256 != entry['sha256'][MODEL] or weight.size != Path(entry['files'][MODEL]).stat().st_size:
            raise ValueError(f'Public native E2 file differs from verified package: {entry["repo"]}')
        for path in (CHECKPOINT, 'manifest.json', 'README.md', 'SHA256SUMS'):
            file = Path(hf_hub_download(entry['repo'], path, revision=revision, token=False))
            if digest(file) != entry['sha256'][path]:
                raise ValueError(f'Public bundle metadata changed: {entry["repo"]}/{path}')
        revisions[name] = {'repo': entry['repo'], 'revision': revision, 'weight_sha256': weight.lfs.sha256,
                           'weight_bytes': weight.size}
        write_json(out / name / 'public-verification.json', revisions[name])
        print(name, revision, 'public hashes verified', flush=True)
    write_json(out / 'public-verification.json', revisions)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('stage', 'publish'))
    for name in ('root', 'evaluation', 'audition', 'approval'):
        cli.add_argument('--' + name, type=Path)
    args = cli.parse_args()
    stage(args) if args.mode == 'stage' else publish(args.root)
