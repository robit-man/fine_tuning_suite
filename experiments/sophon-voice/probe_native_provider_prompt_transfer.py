"""Test cross-script expression reference transfer inside the original causal decoder."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import os
import wave

import numpy as np
import torch
from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from compare_native_expression import verified_word_clocks, word_catalog
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def load(path):
    return read_pinned(path, digest(path))


def register(args):
    teacher = load(args.teacher / 'grade-decision.json')
    capture = read_pinned(args.teacher / 'capture/summary.json', teacher['capture_sha256'])
    grades = load(args.grades / 'registration.json')
    rows = {row['id']: row for row in capture['rows']}
    sustained = set(grades['styles']) - {'laugh', 'speech_laugh', 'sigh', 'breath', 'cadence'}
    choices = defaultdict(list)
    for pair in teacher['pairs']:
        if (pair['qualified'] and pair['partition'] == 'fit' and pair['requested_style'] in sustained
                and pair['requested_strength'] in ('extreme', 'high')):
            choices[pair['requested_style']].append(pair)
    prompts, targets = {}, []
    for case in grades['rows']:
        if case['partition'] not in ('fit', 'internal-calibration'):
            continue
        # Reference audio is always an admitted fitting family other than the
        # target text. Choose the most complete measured fitting teacher before
        # any target re-render, including the internal calibration scripts.
        options = [pair for pair in choices[case['style']] if rows[pair['directed']]['family'] != case['family']]
        if not options:
            continue
        selected = max(options, key=lambda pair: (pair['coverage'], pair['direction'], -pair['normalized_error'], pair['directed']))
        name = selected['directed']
        prompts[name] = {role: rows[selected[role]] for role in ('neutral', 'directed')}
        targets.append({**case, 'prompt': name})
    write_json(args.out / 'registration.json', {'scope': 'Cross-script, fitting-only native-code affect reference pairs. Preserve original baked speaker projection, original Talker frames, code and decoder sample clocks. Separate evaluation families remain sealed.',
               'teacher_decision_sha256': digest(args.teacher / 'grade-decision.json'), 'grade_registration_sha256': digest(args.grades / 'registration.json'),
               'prompts': prompts, 'rows': targets, 'omitted_grade_cases': len(grades['rows']) - len(targets)})


def prompt_alignment(neutral, directed, anchors):
    left, right = anchors[neutral['id']], anchors[directed['id']]
    neutral_features = read_features(neutral)
    directed_features = read_features(directed)
    base, other = neutral_features['mel'].numpy(), directed_features['mel'].numpy()
    old, new = [0.], [0.]
    for index in sorted(left.keys() & right.keys()):
        a, b = left[index], right[index]
        x = min(base.shape[1] - 1., ((a['start_s'] + a['end_s']) / 2.) / .02)
        y = min(other.shape[1] - 1., ((b['start_s'] + b['end_s']) / 2.) / .02)
        if x > old[-1] and y > new[-1] and x < base.shape[1] - 1 and y < other.shape[1] - 1:
            old.append(x)
            new.append(y)
    if len(old) < 3:
        raise ValueError('No reliable neutral/directed prompt word alignment')
    old.append(base.shape[1] - 1)
    new.append(other.shape[1] - 1)
    mapped = np.interp(np.arange(base.shape[1]), old, new)
    aligned = np.stack([np.interp(mapped, np.arange(other.shape[1]), band) for band in other]).astype(np.float32)
    return neutral_features['speech_token'], torch.from_numpy(base.copy())[None], torch.from_numpy(aligned)[None]


def read_features(row):
    path = Path(row['feature_file'])
    if digest(path) != row['feature_sha256']:
        raise ValueError('Provider native reference feature bytes changed')
    return load_file(path)


def run(args):
    registration = load(args.root / 'registration.json')
    if not registration['rows']:
        raise ValueError('No admissible cross-script prompt teachers')
    lexical = load(args.teacher / 'lexical/plan.json')
    clocks = {'new': verified_word_clocks(args.teacher / 'lexical', word_catalog(args.teacher / 'lexical'))}
    for key, row in lexical['archives'].items():
        path = Path(row['root'])
        if digest(path / 'clock-evidence.sha256') != row['pin']:
            raise ValueError('Original native word evidence changed')
        clocks[key] = verified_word_clocks(path, word_catalog(path))
    anchors = {row['id']: clocks[row['target']['archive']][row['target']['name']][1] for row in lexical['members']}
    identity = load(Path(registration['rows'][0]['native_capture']) / 'capture/source.json')
    engine, core = load_audited_engine(args, identity)
    stock_prompt = core.prompts['en']
    prompts = {}
    for name, pair in registration['prompts'].items():
        code, neutral, directed = prompt_alignment(pair['neutral'], pair['directed'], anchors)
        mu = core.m2.pla(core.m2.emb(code.cuda().long())).repeat_interleave(2, dim=1).transpose(1, 2).float()
        if mu.shape != neutral.shape or mu.shape != directed.shape:
            raise ValueError('Expression reference changed the fixed neutral prompt codec clock')
        prompts[name] = (mu, neutral.cuda(), directed.cuda())
    args.out.mkdir(mode=0o700)
    write_json(args.out / 'ready.json', {'pid': os.getpid(), 'gpu': args.gpu, 'memory_mib': args.memory_mib})
    rows = []
    for case in registration['rows']:
        folder = Path(case['native_capture']) / 'capture'
        name = case['native_id']
        source = load(folder / f'{name}.json')
        tensor = folder / f'{name}.safetensors'
        if digest(tensor) != source['latent_sha256'] or digest(Path(case['source'])) != case['source_sha256']:
            raise ValueError('Original causal source frames or PCM changed')
        frames = load_file(tensor, device='cuda')['frames']
        with wave.open(case['source'], 'rb') as stream:
            expected = stream.readframes(stream.getnframes())
        mu, neutral, directed = prompts[case['prompt']]
        takes = {}
        for arm, strength in (('stock', None), ('neutral-reference', 0.), ('light-reference', .5), ('strong-reference', 1.)):
            core.prompts['en'] = stock_prompt if strength is None else (mu, torch.lerp(neutral, directed, strength))
            try:
                pcm = replay_latents(core, engine, 'en', frames, source['native_adapter_plans'], source['native_decoder_batches'])
            finally:
                core.prompts['en'] = stock_prompt
            if len(pcm) != len(expected) or (arm == 'stock' and pcm != expected):
                raise ValueError(f'Native prompt zero or duration changed for {case["id"]}')
            path = args.out / f'{case["id"]}-{arm}.wav'
            _wav(path, pcm)
            takes[arm] = {'file': str(path), 'sha256': digest(path), 'samples': len(pcm)//2}
            print(f'render {case["id"]} {arm}', flush=True)
        rows.append({**case, 'takes': takes})
    write_json(args.out / 'summary.json', {'scope': 'Chronological original native decoder, fixed Talker latent output and code schedule. Cross-text neutral-reference and interpolated teacher mel expression prompts, original native speaker projection unchanged.',
               'registration_sha256': digest(args.root / 'registration.json'), 'rows': rows})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('register', 'render'))
    parser.add_argument('--out', type=Path, required=True)
    for name in ('teacher', 'grades', 'root', 'audit', 'model', 'upstream'):
        parser.add_argument('--'+name, type=Path)
    parser.add_argument('--gpu')
    parser.add_argument('--memory-mib', type=int)
    args = parser.parse_args()
    if args.phase == 'register':
        register(args)
    else:
        with torch.inference_mode():
            run(args)
