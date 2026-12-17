"""Measure objective and stock-rehearsal gradient conflicts on fitting PCM only."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint

from audit_opening_breath import digest, write_json
from fit_e2_native_waveform_projection import native_mels
from fit_native_e2_acoustic_retention import identity, prepare_case
from fit_native_e2_supervised_flow import install, load_original
from native_hift_source import prepare_native_source, render_native_source
from native_phone_supervision import phone_teacher, posterior, retention_kl
from prepare_native_e2_gain_targets import level_loss
from probe_native_e2_waveform_gradients import load, norm, register, similarity, vector


def cap(value, maximum):
    return value * min(1., maximum / max(norm(value), 1e-12))


def run(args):
    from speechbrain.inference.classifiers import EncoderClassifier

    registration = load(args.root / 'registration.json')
    targets = load(args.targets / 'summary.json')
    if targets['registration_sha256'] != registration['fit_registration_sha256']:
        raise ValueError('Actual gain target registration changed')
    by_id = {row['id']: row for row in targets['rows']}
    frozen = Path(registration['checkpoint'])
    if digest(frozen) != registration['checkpoint_sha256']:
        raise ValueError('Frozen fitting attribution checkpoint changed')
    args.out.mkdir(mode=0o700)
    adapter, decoder, aff, hift, _ = load_original(args)
    os.environ.update(S220_NT='2', E2V2_KVC='1', S220_E2B_ALL='1', E2V2_OUT_GAIN='0.5')
    import engine220 as engine

    for module in hift.modules():
        if parametrize.is_parametrized(module, 'weight'):
            parametrize.remove_parametrizations(module, 'weight')
    prepare_native_source(hift)
    voice = load_file(args.model / 'voices/chelsie.safetensors', device='cuda')
    core = SimpleNamespace(m2=adapter, dec=decoder, aff=aff, hift=hift, pool=[],
        prompts={key: (voice[f'prompt_mu.{key}'], voice[f'prompt_mel.{key}']) for key in ('en', 'zh', 'ja')},
        spk={key: voice[f'spk.{key}'].float() for key in ('en', 'zh', 'ja')})
    if not hasattr(engine._ES.Stream, 'gen0'):
        engine._ES.Stream.gen0 = engine._ES.Stream.gen
    engine.EN.E2Batch.BK = (1, 2, 4, 8, 16)
    core.eb = engine.EN.E2Batch(core)
    for name, pin in load(args.speaker_manifest)['files'].items():
        if digest(args.speaker_teacher / name) != pin:
            raise ValueError('Frozen speaker teacher changed')
    speaker = EncoderClassifier.from_hparams(source=str(args.speaker_teacher), savedir=str(args.out / 'speaker'),
        overrides={'pretrained_path': str(args.speaker_teacher)}, run_opts={'device': 'cuda'}).eval().requires_grad_(False)
    phones = phone_teacher(args.phones, load(args.phones)).cuda().eval().requires_grad_(False)
    anchors = {'default': (core.prompts['en'], core.spk['en'])}
    adapters = install(decoder.estimator)
    factors = load_file(frozen, device='cuda')
    with torch.no_grad():
        for name, module in adapters.items():
            module.down.weight.copy_(factors[name + '.down'])
            module.up.weight.copy_(factors[name + '.up'])
    parameters = [p for unit in adapters.values() for p in (unit.down.weight, unit.up.weight)]
    write_json(args.out / 'ready.json', {'gpu': args.gpu, 'pid': os.getpid(), 'cases': len(registration['rows'])})

    rows = []
    directions = defaultdict(list)
    for row in registration['rows']:
        if row['partition'] != 'fit':
            raise ValueError('Gradient attribution cannot use internal or held examples')
        target = by_id[row['id']]
        if any(target[key] != row[key] for key in ('source_sha256', 'target_sha256', 'partition', 'mode')):
            raise ValueError('Gain-aware source no longer matches registered example')
        feature = Path(target['feature_file'])
        if digest(feature) != target['feature_sha256']:
            raise ValueError('Gain-aware target features changed')
        with torch.no_grad():
            item = prepare_case(row, core, engine, anchors, speaker, phones)
            values = load_file(feature, device='cuda')
            item['gold'] = values.get('gain_aware_mel', item['gold']).reshape_as(item['gold'])
        core.prompts['en'], core.spk['en'] = item['prompt'], item['spk']
        mel = native_mels(engine, core, 'en', item['mu'], gradient=True)
        pcm = render_native_source(hift, mel, item['windows'], recompute=True, pitch_reference=mel.detach())
        embedding = checkpoint(identity, speaker, pcm, use_reentrant=False)
        predicted = checkpoint(posterior, phones, pcm, use_reentrant=False)
        if predicted.shape != item['phones'].shape:
            raise ValueError('Actual native and target phonetic clocks differ')
        phone_kl = retention_kl(predicted, item['phones'])
        primary = F.mse_loss(mel, item['gold']) + .5 * F.l1_loss(torch.diff(mel, dim=-1), torch.diff(item['gold'], dim=-1))
        loudness = 2. * level_loss(pcm, values['speech_packet_power'])
        speaker_loss = 6. * (1. - embedding @ item['identity'])
        phone_loss = .25 * phone_kl
        losses = {'mel': primary, 'energy': loudness, 'speaker': speaker_loss, 'phone': phone_loss}
        gradients = {name: vector(loss, parameters) for name, loss in losses.items()}
        confidence, labels = item['phones'].max(-1)
        active = (confidence.exp() >= .5) & (labels != phones.config.pad_token_id)
        divergence = F.kl_div(predicted, item['phones'], log_target=True, reduction='none').sum(-1).clamp_min(0.)
        if active.any():
            count = max(1, round(int(active.sum()) * .1))
            gradients['phone_tail'] = vector(divergence[active].topk(count).values.mean(), parameters, retain=False)
        if not all(torch.isfinite(value).all() for value in gradients.values()):
            raise ValueError('Nonfinite actual acoustic objective derivative')
        main = gradients['mel']
        maximum = norm(main)
        combined_wave = gradients['speaker'] + gradients['phone']
        direction = main + cap(gradients['energy'], maximum) + cap(combined_wave, maximum)
        role = 'measured-source' if row['mode'] == 'same-voice' else 'native-rehearsal'
        direction = cap(direction * (2. if role == 'native-rehearsal' else 1.), 1.)
        directions[role].append((row['id'], direction.detach().cpu()))
        result = {'id': row['id'], 'kind': row['kind'], 'role': role, 'losses': {name: float(loss.detach()) for name, loss in losses.items()},
            'gradient_norms': {name: norm(value) for name, value in gradients.items()},
            'objective_cosines': {f'{a}/{b}': similarity(gradients[a], gradients[b]) for a, b in combinations(gradients, 2)},
            'combined_waveform_scale': min(1., maximum / max(norm(combined_wave), 1e-12)), 'active_phone_frames': int(active.sum())}
        rows.append(result)
        print(f'gradient {len(rows)}/{len(registration["rows"])} {row["kind"]}', flush=True)
        del item, values, mel, pcm, embedding, predicted, losses, gradients, main, combined_wave, direction
        del primary, loudness, speaker_loss, phone_loss, phone_kl, divergence, confidence, labels, active
    pairs = []
    for source, source_direction in directions['measured-source']:
        for stock, stock_direction in directions['native-rehearsal']:
            dot = float(source_direction @ stock_direction)
            pairs.append({'source': source, 'stock': stock, 'cosine': similarity(source_direction, stock_direction), 'dot': dot})
    cosines = [row['cosine'] for row in pairs if row['cosine'] is not None]
    write_json(args.out / 'summary.json', {'scope': 'Frozen fitting-only true acoustic objective gradients on original forward PCM; no optimizer step. Independent speaker and phone derivatives, actual stock-versus-source optimizer direction conflicts. Local phone-tail derivative measures confident active CTC frames only.',
        'registration_sha256': digest(args.root/'registration.json'), 'gain_targets_sha256': digest(args.targets/'summary.json'),
        'rows': rows, 'cross_role_pairs': pairs, 'cross_role_negative': sum(row['dot'] < 0 for row in pairs),
        'cross_role_median_cosine': median(cosines) if cosines else None, 'peak_mib': torch.cuda.max_memory_reserved()/1024**2})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'run'))
    for name in ('fit', 'midpoint', 'root', 'out', 'targets', 'model', 'audit', 'upstream', 'speaker-teacher', 'speaker-manifest', 'phones'):
        cli.add_argument('--' + name, type=Path)
    cli.add_argument('--gpu')
    cli.add_argument('--memory-mib', type=int)
    args = cli.parse_args()
    if args.mode == 'register':
        register(args.fit, args.midpoint, args.out)
    else:
        run(args)
