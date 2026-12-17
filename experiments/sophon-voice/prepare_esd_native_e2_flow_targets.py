"""Expand native acoustic supervision with previously word-admitted ESD fitting audio."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_native_e2_flow_targets import prepare


def collect(root, cache, original):
    evidence = {}
    for line in (root / 'evidence.sha256').read_text().splitlines():
        pin, path = line.split(maxsplit=1)
        evidence[Path(path).resolve()] = pin
    screen_path = root / 'four-affect-targets.json'
    screen = read_pinned(screen_path, evidence[screen_path.resolve()])
    registration = read_pinned(root / 'registration.json', screen['registration_sha256'])
    audio = read_pinned(root / 'audio.json', screen['capture_sha256'])
    read_pinned(root / 'ctc/summary.json', screen['ctc_sha256'])
    read_pinned(root / 'whisper.json', screen['whisper_sha256'])
    cases = {row['id']: row for row in registration['cases']}
    if any(row['split'] != 'train' for row in cases.values()) or registration.get('held_audio_accessed'):
        raise ValueError('ESD admission must contain only the original fitting partition')
    takes = set()
    for pair in screen['rows']:
        case = cases[pair['case']]
        if case['script_sha256'] != pair['script_sha256'] or case['speaker'] != pair['reader']:
            raise ValueError('ESD source and word admission disagree')
        if pair['admitted_twin_clock']:
            if not all(pair[key][clock] for key in ('neutral_words','directed_words')
                       for clock in ('ctc_exact','whisper_exact')):
                raise ValueError('ESD paired admission lacks both complete recognitions')
            takes.update(((pair['case'], 'neutral'), (pair['case'], pair['direction'])))
    if len(takes) != screen['summary']['acoustic_files_measured']:
        raise ValueError('ESD word-admitted take count differs from screening receipt')
    contract = read_pinned(cache / 'contract.json', digest(cache / 'contract.json'))
    for key in ('codec_sha256', 'speaker_sha256'):
        if contract[key] != original[key]:
            raise ValueError('Cached fitting frontend does not match the original voice assets')
    cached = {row['wav_sha256']: row for row in map(json.loads, (cache / 'train.jsonl').read_text().splitlines())}
    records = []
    for item in audio['audio']:
        if (item['case'], item['style']) not in takes:
            continue
        case = cases[item['case']]
        if item['speaker'] != case['speaker'] or item['script_sha256'] != case['script_sha256']:
            raise ValueError('ESD captured take has changed its registered source identity')
        source = root / item['file']
        if digest(source) != item['sha256']:
            raise ValueError('ESD captured waveform changed')
        row = {'id': 'esd-' + item['case'] + '-' + item['style'], 'partition': 'fit',
               'kind': 'expressive-human', 'speaker': 'esd-' + item['speaker'],
               'family': item['script_sha256'], 'text': case['text'], 'style': item['style'],
               'source': str(source), 'source_sha256': item['sha256'], 'samples': item['frames'],
               'admission_sha256': digest(screen_path)}
        if hit := cached.get(item['sha256']):
            path = cache / hit['feature_file']
            if hit['split'] != 'train' or digest(path) != hit['feature_sha256']:
                raise ValueError('Cached ESD code identity changed')
            row.update(feature=str(path), feature_sha256=hit['feature_sha256'], code_count=hit['codes'])
        records.append(row)
    if len(records) != len(takes):
        raise ValueError('Missing word-admitted ESD source')
    return records


def register(args):
    original = read_pinned(args.base / 'registration.json', digest(args.base / 'registration.json'))
    records = [row for root, cache in args.esd for row in collect(Path(root), Path(cache), original)]
    by_speaker = defaultdict(list)
    for row in records:
        by_speaker[row['speaker']].append(row)
    rows, omitted = [], []
    for row in records:
        candidates = [ref for ref in by_speaker[row['speaker']] if ref['style'] == 'neutral'
                      and ref['family'] != row['family'] and words(ref['text']) != words(row['text'])
                      and ref['samples'] >= 48000]
        if not candidates:
            omitted.append({**row, 'reason': 'No distinct same-reader word-admitted neutral prompt'})
            continue
        ref = min(candidates, key=lambda item: (abs(item['samples']-96000),
                  sha256((row['id']+item['id']).encode()).hexdigest()))
        rows.append({**row, 'reference': ref})
    args.out.mkdir(exist_ok=True)
    write_json(args.out / 'admission.json', {
        'scope': 'Previously admitted fitting-only ESD clean recordings. Separate same-reader neutral script reference. No held scripts or audio.',
        'base_registration_sha256': digest(args.base / 'registration.json'),
        'codec_sha256': original['codec_sha256'], 'speaker_sha256': original['speaker_sha256'],
        'extractor_sha256': original['extractor_sha256'], 'mel_source_sha256': original['mel_source_sha256'],
        'rows': rows, 'omitted': omitted, 'style_counts': dict(Counter(row['style'] for row in rows)),
        'cached_targets': sum('feature' in row for row in rows),
    })


def extract(args):
    import torch
    from safetensors.torch import save_file
    from capture_provider_codec_teachers import extract_codes

    data = read_pinned(args.out / 'admission.json', digest(args.out / 'admission.json'))
    if digest(args.frontend / 'speech_tokenizer_v3.onnx') != data['codec_sha256']:
        raise ValueError('Native speech tokenizer changed')
    script = args.upstream / 'e2e/plugin/sophon_realtime/clone.py'
    if digest(script) != data['extractor_sha256']:
        raise ValueError('Native frontend implementation changed')
    spec = importlib.util.spec_from_file_location('esd_flow_clone', script)
    clone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clone)
    torch.set_num_threads(2)
    features = args.out / 'codes'
    features.mkdir()
    for index, row in enumerate(data['rows'], 1):
        if 'feature' not in row:
            source = Path(row['source'])
            if digest(source) != row['source_sha256']:
                raise ValueError('Registered expressive audio changed')
            codes, samples = extract_codes(source, args.frontend, clone)
            if samples != row['samples']:
                raise ValueError('Registered expressive audio sample count changed')
            path = features / (row['source_sha256'] + '.safetensors')
            save_file({'speech_token': codes.contiguous()}, str(path))
            row.update(feature=str(path), feature_sha256=digest(path), code_count=codes.numel())
        # Previously extracted complete enrollment features use exactly the same
        # released frontend. Short or otherwise uncached targets only need codes.
        ref = row['reference']
        if 'feature' in ref:
            ref['kind'] = 'human'
        print(f'code {index}/{len(data["rows"])} {row["style"]}', flush=True)
    write_json(args.out / 'registration.json', data)
    prepare(args.out, args.upstream, args.frontend, args.out / 'expressive')
    base_path = args.base / 'dataset/summary.json'
    base = read_pinned(base_path, digest(base_path))
    expressive_path = args.out / 'expressive/summary.json'
    expressive = read_pinned(expressive_path, digest(expressive_path))
    rows = base['rows'] + expressive['rows']
    if len({row['id'] for row in rows}) != len(rows) or len({row['source_sha256'] for row in rows}) != len(rows):
        raise ValueError('Duplicate source audio in combined flow optimization')
    output = args.out / 'dataset'
    output.mkdir()
    write_json(output / 'summary.json', {
        'scope': 'Original measured native E2 supervision plus pre-admitted expressive human fitting recordings.',
        'base_sha256': digest(base_path), 'expressive_sha256': digest(expressive_path),
        'rows': rows, 'omitted': base['omitted'] + expressive['omitted'],
        'partitions': dict(Counter(row['partition'] for row in rows)),
        'expressive_styles': dict(Counter(row['style'] for row in expressive['rows'])),
    })


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'extract'))
    for name in ('out', 'base', 'frontend', 'upstream'):
        cli.add_argument('--' + name, type=Path)
    cli.add_argument('--esd', nargs=2, action='append', metavar=('SCREEN', 'CACHE'))
    args = cli.parse_args()
    if args.mode == 'register':
        register(args)
    else:
        extract(args)
