"""Fitting-only phonetic-tail and multi-objective conflict protection pilot."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import os

import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint

from audit_opening_breath import digest, write_json
from fit_e2_native_waveform_projection import native_mels
from fit_native_e2_acoustic_retention import checkpoint_weights, identity, prepare_case
from fit_native_e2_projected_rehearsal_pilot import combine_gradients
from fit_native_e2_supervised_flow import SEED, install, load_original
from native_hift_source import prepare_native_source, render_native_source
from native_phone_supervision import phone_teacher, posterior, retention_kl
from prepare_native_e2_gain_targets import level_loss
from probe_native_e2_gradient_conflicts import cap
from probe_native_e2_waveform_gradients import load, norm, vector


ARM = 'local-phone'


def register(args):
    source = args.fit
    contract = load(source/'fit/contract.json')
    schedule = load(source/'schedule.json')
    if contract['schedule_sha256'] != digest(source/'schedule.json'):
        raise ValueError('Matched pilot schedule changed')
    args.root.mkdir(exist_ok=True)
    (args.root / 'registration.json').write_bytes((source / 'registration.json').read_bytes())
    (args.root / 'fit').mkdir()
    (args.root/'schedule.json').write_bytes((source/'schedule.json').read_bytes())
    write_json(args.root/'fit/contract.json', {'scope': 'Third matched short pilot. Identical checkpoint, exposure groups, optimizer and LR as the two completed matched arms.',
        'registration_sha256': digest(args.root/'registration.json'), 'audit_sha256': contract['audit_sha256'],
        'schedule_sha256': digest(args.root/'schedule.json'), 'gain_targets_sha256': contract['gain_targets_sha256'],
        'warmstart_sha256': schedule['warmstart_sha256'], 'arm': ARM, 'learning_rate': contract['learning_rate'],
        'optimizer_steps_per_arm': len(schedule['groups']), 'examples_per_update': 4,
        'objective': 'Existing mel, actual level, speaker and average phone losses, plus highest-divergence 10 percent confident active phonetic frames. Combine phone derivatives under the same independent cap; project mutually opposing per-objective parameter gradients, then preserve the native rehearsal direction as in the matched projected arm.'})


def project_objectives(gradients):
    """Project opposing derivatives in a deterministic cyclic order per objective."""
    projected = []
    conflicts = 0
    for index, gradient in enumerate(gradients):
        direction = gradient.clone()
        for offset in range(1, len(gradients)):
            other = gradients[(index + offset) % len(gradients)]
            dot = direction @ other
            if dot < 0:
                direction = direction - dot / other.square().sum().clamp_min(1e-12) * other
                conflicts += 1
        projected.append(direction)
    return torch.stack(projected).sum(0), conflicts


def example_gradient(core, engine, row, target, anchors, speaker, phones, parameters):
    feature = Path(target['feature_file'])
    if any(target[key] != row[key] for key in ('source_sha256', 'target_sha256', 'partition', 'mode')) or digest(feature) != target['feature_sha256']:
        raise ValueError('Actual gain target changed')
    with torch.no_grad():
        item = prepare_case(row, core, engine, anchors, speaker, phones)
        values = load_file(feature, device='cuda')
        item['gold'] = values.get('gain_aware_mel', item['gold']).reshape_as(item['gold'])
    core.prompts['en'], core.spk['en'] = item['prompt'], item['spk']
    actual_mel = native_mels(engine, core, 'en', item['mu'], gradient=True)
    emitted = render_native_source(core.hift, actual_mel, item['windows'], recompute=True, pitch_reference=actual_mel.detach())
    embedding = checkpoint(identity, speaker, emitted, use_reentrant=False)
    predicted = checkpoint(posterior, phones, emitted, use_reentrant=False)
    if predicted.shape != item['phones'].shape:
        raise ValueError('Local phonetic target clock changed')
    mel = F.mse_loss(actual_mel, item['gold'])
    transition = F.l1_loss(torch.diff(actual_mel, dim=-1), torch.diff(item['gold'], dim=-1))
    cosine = embedding @ item['identity']
    phone = retention_kl(predicted, item['phones'])
    confidence, labels = item['phones'].max(-1)
    active = (confidence.exp() >= .5) & (labels != phones.config.pad_token_id)
    divergence = F.kl_div(predicted, item['phones'], log_target=True, reduction='none').sum(-1).clamp_min(0.)
    local = divergence[active].topk(max(1, round(int(active.sum())*.1))).values.mean() if active.any() else predicted.sum()*0.
    main = vector(mel + .5*transition, parameters)
    energy = vector(2.*level_loss(emitted, values['speech_packet_power']), parameters)
    scale = norm(main)
    speech = cap(vector(6.*(1.-cosine), parameters), scale)
    words = cap(vector(.25*phone, parameters), scale)
    worst = cap(vector(.25*local, parameters, retain=False), scale)
    phonetic = cap(words + worst, scale)
    gradient, conflicts = project_objectives([main, cap(energy, scale), speech, phonetic])
    if not torch.isfinite(gradient).all():
        raise ValueError('Non-finite actual native acoustic gradient')
    return cap(gradient * (1. if row['mode'] == 'same-voice' else 2.), 1.), {
        'mel': float(mel.detach()), 'speaker_cosine': float(cosine.detach()), 'phone_kl': float(phone.detach()),
        'local_phone_kl': float(local.detach()), 'active_phone_frames': int(active.sum()), 'objective_conflicts': conflicts}


def run(args):
    from speechbrain.inference.classifiers import EncoderClassifier

    registration = load(args.root/'registration.json')
    schedule = load(args.root/'schedule.json')
    contract = load(args.root/'fit/contract.json')
    targets = load(args.targets/'summary.json')
    if (targets['registration_sha256'] != digest(args.root/'registration.json') or
            contract['gain_targets_sha256'] != digest(args.targets/'summary.json') or
            contract['schedule_sha256'] != digest(args.root/'schedule.json')):
        raise ValueError('Pilot registration or gain targets changed')
    frozen = Path(schedule['warmstart'])
    if digest(frozen) != schedule['warmstart_sha256']:
        raise ValueError('Pilot warmstart checkpoint changed')
    by_id = {row['id']: row for row in registration['rows'] if row['partition'] == 'fit'}
    target_by_id = {row['id']: row for row in targets['rows']}
    adapter, decoder, aff, hift, _ = load_original(args)
    os.environ.update(S220_NT='2', E2V2_KVC='1', S220_E2B_ALL='1', E2V2_OUT_GAIN='0.5')
    import engine220 as engine

    for module in hift.modules():
        if parametrize.is_parametrized(module, 'weight'):
            parametrize.remove_parametrizations(module, 'weight')
    prepare_native_source(hift)
    voice = load_file(args.model/'voices/chelsie.safetensors', device='cuda')
    core = SimpleNamespace(m2=adapter, dec=decoder, aff=aff, hift=hift, pool=[],
        prompts={key: (voice[f'prompt_mu.{key}'], voice[f'prompt_mel.{key}']) for key in ('en', 'zh', 'ja')},
        spk={key: voice[f'spk.{key}'].float() for key in ('en', 'zh', 'ja')})
    if not hasattr(engine._ES.Stream, 'gen0'):
        engine._ES.Stream.gen0 = engine._ES.Stream.gen
    engine.EN.E2Batch.BK = (1, 2, 4, 8, 16)
    core.eb = engine.EN.E2Batch(core)
    for name, pin in load(args.speaker_manifest)['files'].items():
        if digest(args.speaker_teacher/name) != pin:
            raise ValueError('Frozen speaker teacher changed')
    speaker = EncoderClassifier.from_hparams(source=str(args.speaker_teacher), savedir=str(args.root/'fit/speaker'),
        overrides={'pretrained_path': str(args.speaker_teacher)}, run_opts={'device': 'cuda'}).eval().requires_grad_(False)
    phones = phone_teacher(args.phones, load(args.phones)).cuda().eval().requires_grad_(False)
    anchors = {'default': (core.prompts['en'], core.spk['en'])}
    adapters = install(decoder.estimator)
    frozen_weights = load_file(frozen, device='cuda')
    parameters = [parameter for layer in adapters.values() for parameter in (layer.down.weight, layer.up.weight)]
    root = args.root/'fit'
    write_json(root/'ready.json', {'gpu': args.gpu, 'pid': os.getpid(), 'groups': len(schedule['groups'])})
    with torch.no_grad():
        for name, layer in adapters.items():
            layer.down.weight.copy_(frozen_weights[name+'.down'])
            layer.up.weight.copy_(frozen_weights[name+'.up'])
    torch.manual_seed(SEED)
    optimizer = torch.optim.AdamW(parameters, lr=contract['learning_rate'], weight_decay=.0001, foreach=False)
    history = []
    for group, ids in enumerate(schedule['groups'], 1):
        optimizer.zero_grad(set_to_none=True)
        data = [example_gradient(core, engine, by_id[identifier], target_by_id[identifier], anchors, speaker, phones, parameters) for identifier in ids]
        direction, dot = combine_gradients([item[0] for item in data[:3]], data[3][0], True)
        offset = 0
        for parameter in parameters:
            size = parameter.numel()
            parameter.grad = direction[offset:offset+size].reshape_as(parameter).clone()
            offset += size
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        history.append({'arm': ARM, 'group': group, 'preprojection_dot': dot, 'rows': [dict(id=identifier, **item[1]) for identifier, item in zip(ids, data)]})
        print(f'group {group}/{len(schedule["groups"])} {ARM} dot={dot:.6f}', flush=True)
    checkpoint_weights(adapters, root/f'{ARM}.safetensors')
    write_json(root/'waveform-gradients.json', {'scope': 'Actual phonetic-tail and multi-objective gradient projection fitting-only metrics. Independent actual frozen PCM evaluation separate.', 'history': history, 'peak_mib': torch.cuda.max_memory_reserved()/1024**2})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'run'))
    for name in ('root', 'fit', 'targets', 'model', 'audit', 'upstream', 'speaker-teacher', 'speaker-manifest', 'phones'):
        cli.add_argument('--'+name, type=Path)
    cli.add_argument('--gpu')
    cli.add_argument('--memory-mib', type=int)
    args = cli.parse_args()
    register(args) if args.mode == 'register' else run(args)
