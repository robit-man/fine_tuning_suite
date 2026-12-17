"""Freeze a human expressive development panel disjoint from native E2 fitting."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import importlib.util

from audit_opening_breath import digest, read_pinned, write_json
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.data import transcript_digest


STYLE_SETS = {
    'delivery': {'default', 'confused', 'enunciated', 'happy', 'laughing', 'sad', 'whisper'},
    'emphasis': {'default', 'emphasis'},
    'whisper': {'default', 'whisper'},
}
GROUPS_PER_ACTOR = {'delivery': 4, 'emphasis': 2, 'whisper': 2}


def load(path):
    return read_pinned(path, digest(path))


def select(args):
    combined = args.training
    verify_manifest(combined / 'targets-evidence.sha256')
    training = load(combined / 'registration.json')
    verify_manifest(combined.parent / 'admission-evidence.sha256')
    frontend = load(combined.parent / 'admission.json')
    if load(combined / 'targets/summary.json')['mel_source_sha256'] != frontend['mel_source_sha256']:
        raise ValueError('Combined fitting target frontend provenance changed')
    fit = [row for row in training['rows'] if row['partition'] == 'fit']
    fit_text = {transcript_digest(row['text']) for row in fit}
    fit_audio = {row['source_sha256'] for row in fit}
    fit_speakers = {row['speaker'] for row in fit}
    definitions = {
        'delivery': args.expresso / 'corpus',
        'emphasis': args.expresso / 'emphasis-corpus',
        'whisper': args.expresso / 'whole-delivery-fit/native-whisper-expanded-pairs.TN9G7y/corpus',
    }
    selected = []
    omissions = []
    used = set()
    refs = defaultdict(list)
    pins = {}
    for category, root in definitions.items():
        manifest = root / 'manifest.json'
        pin = load(root / 'summary.json')['verification']['manifest_sha256']
        corpus = read_pinned(manifest, pin)
        pins[category] = {'manifest': str(manifest), 'sha256': pin}
        groups = defaultdict(list)
        for row in corpus['samples']:
            if row['split'] != 'dev':
                continue
            audio = row['audio']
            style = row['style']
            family = transcript_digest(row['text_verbatim'])
            speaker = 'expresso-' + row['speaker_id']
            if family in fit_text or audio['sha256'] in fit_audio or speaker in fit_speakers:
                omissions.append({'id': row['id'], 'reason': 'Fitting text, voice or audio overlap'})
                continue
            item = {'id': 'expresso-dev-' + category + '-' + row['id'],
                    'speaker': speaker, 'actor': row['speaker_id'], 'kind': 'expressive-human-expresso',
                    'partition': 'development-diagnostic', 'category': category,
                    'family': family, 'text': row['text_verbatim'],
                    'style': 'neutral' if style == 'default' else style,
                    'published_style': style, 'source': str(root / audio['path']),
                    'source_sha256': audio['sha256'], 'samples': audio['frames'],
                    'source_manifest_sha256': pin}
            if 'emphasis_span' in row:
                item['emphasis_span'] = row['emphasis_span']
            if style == 'default' and audio['frames'] >= 72000:
                refs[speaker].append(item)
            groups[speaker, row['text_verbatim']].append(item)
        for speaker in sorted({key[0] for key in groups}):
            count = 0
            eligible = sorted(
                (rows for (actor, _), rows in groups.items() if actor == speaker),
                key=lambda rows: (rows[0]['family'], rows[0]['id']),
            )
            for rows in eligible:
                if count == GROUPS_PER_ACTOR[category]:
                    break
                family = rows[0]['family']
                if (speaker, family) in used or {row['published_style'] for row in rows} != STYLE_SETS[category]:
                    continue
                # Delivery and whisper define one take per direction. Emphasis
                # intentionally includes every distinct marked-word variant.
                if category != 'emphasis' and len(rows) != len(STYLE_SETS[category]):
                    continue
                if len({row['source_sha256'] for row in rows}) != len(rows):
                    continue
                selected.extend(sorted(rows, key=lambda row: row['id']))
                used.add((speaker, family))
                count += 1
            if count != GROUPS_PER_ACTOR[category]:
                raise ValueError(f'Incomplete published {category} panel for {speaker}')
    if len({row['source_sha256'] for row in selected}) != len(selected):
        raise ValueError('Selected development waveform occurs in two groups')
    enrollment = {}
    for speaker, candidates in refs.items():
        neutral = [row for row in candidates if (speaker, row['family']) not in used]
        if not neutral:
            raise ValueError(f'Missing distinct neutral development enrollment for {speaker}')
        enrollment[speaker] = min(neutral, key=lambda row: (abs(row['samples'] - 96000), row['id']))
    for row in selected:
        ref = enrollment[row['speaker']]
        if row['family'] == ref['family'] or row['source_sha256'] == ref['source_sha256']:
            raise ValueError('Development target is its own enrollment')
        row['reference'] = ref
        for source in (row, ref):
            if digest(Path(source['source'])) != source['source_sha256']:
                raise ValueError('Original published development waveform changed')
    args.out.mkdir(exist_ok=True)
    write_json(args.out / 'selection.json', {
        'scope': 'Prospectively selected existing publisher development actors and scripts, disjoint from all original combined E2 fitting sources. All selected voices and delivery directions preserved irrespective of recognition. These are engineering development diagnostics, with no access to separate final validation.',
        'training_registration_sha256': digest(combined / 'registration.json'),
        'dataset_sha256': training['dataset_sha256'], 'source_manifests': pins,
        'frontend_admission_sha256': digest(combined.parent / 'admission.json'),
        'codec_sha256': frontend['codec_sha256'], 'speaker_sha256': frontend['speaker_sha256'],
        'extractor_sha256': frontend['extractor_sha256'], 'mel_source_sha256': frontend['mel_source_sha256'],
        'groups_per_actor': GROUPS_PER_ACTOR, 'rows': selected, 'omitted': omissions,
        'style_counts': dict(Counter(row['style'] for row in selected)),
        'actor_counts': dict(Counter(row['actor'] for row in selected))})
    print(f'Frozen {len(selected)} original expressive development recordings, {len(used)} actor/text groups', flush=True)


def extract(args):
    import torch
    from safetensors.torch import save_file
    from capture_provider_codec_teachers import extract_codes
    from prepare_native_e2_flow_targets import prepare

    data = load(args.out / 'selection.json')
    if digest(args.frontend / 'speech_tokenizer_v3.onnx') != data['codec_sha256']:
        raise ValueError('Original speech tokenizer changed')
    clone_path = args.upstream / 'e2e/plugin/sophon_realtime/clone.py'
    if digest(clone_path) != data['extractor_sha256']:
        raise ValueError('Original enrollment frontend changed')
    spec = importlib.util.spec_from_file_location('expressive_development_clone', clone_path)
    clone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clone)
    torch.set_num_threads(2)
    root = args.out / 'source-targets'
    root.mkdir()
    codes_dir = root / 'codes'
    codes_dir.mkdir()
    for index, row in enumerate(data['rows'], 1):
        source = Path(row['source'])
        if digest(source) != row['source_sha256']:
            raise ValueError('Frozen expressive source changed')
        codes, samples = extract_codes(source, args.frontend, clone)
        if samples != row['samples']:
            raise ValueError('Frozen expressive source clock changed')
        feature = codes_dir / (row['source_sha256'] + '.safetensors')
        save_file({'speech_token': codes.contiguous()}, str(feature))
        row.update(feature=str(feature), feature_sha256=digest(feature), code_count=codes.numel())
        print(f'code {index}/{len(data["rows"])} {row["style"]}', flush=True)
    write_json(root / 'registration.json', data)
    prepare(root, args.upstream, args.frontend, root / 'dataset')
    prepared = load(root / 'dataset/summary.json')['rows']
    rows = []
    for row in prepared:
        if row['prompt']['codes'] < 50:
            raise ValueError('Expressive development neutral enrollment shorter than fixed prompt')
        rows.append({**row, 'mode': 'same-voice', 'group': 'expressive-development-same-voice'})
        rows.append({**row, 'id': 'default-' + row['id'], 'speaker': 'default-native',
                     'mode': 'default-code', 'group': 'expressive-development-default-voice'})
    write_json(args.out / 'registration.json', {
        'scope': data['scope'], 'dataset_sha256': data['dataset_sha256'],
        'evaluation_selection_sha256': digest(args.out / 'selection.json'),
        'source_target_sha256': digest(root / 'dataset/summary.json'), 'rows': rows})
    raw = args.out / 'source-reference'
    raw.mkdir()
    write_json(raw / 'summary.json', {'scope': 'Original published human waveform reference for both routes; not generated speech.',
               'registration_sha256': digest(args.out / 'registration.json'), 'arm': 'source-reference',
               'rows': [{**row, 'arm': 'source-reference', 'file': row['source'], 'sha256': row['source_sha256']}
                        for row in rows]})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('select', 'extract'))
    for name in ('training', 'expresso', 'out', 'frontend', 'upstream'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    select(args) if args.mode == 'select' else extract(args)
