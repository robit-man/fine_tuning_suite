"""Matched fitting-only trial of separate phone/speaker balance and stock rehearsal projection."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import os

import torch
from safetensors.torch import load_file
from torch.nn.utils import parametrize

from audit_opening_breath import digest, write_json
from fit_native_e2_acoustic_retention import checkpoint_weights, prepare_case
from fit_native_e2_balanced_retention import actual_losses
from fit_native_e2_gain_rehearsal import rehearsal_order
from fit_native_e2_supervised_flow import SEED, install, load_original
from native_hift_source import prepare_native_source
from native_phone_supervision import phone_teacher
from prepare_native_e2_gain_targets import level_loss
from probe_native_e2_gradient_conflicts import cap
from probe_native_e2_waveform_gradients import load, norm, vector


ARMS = ('matched-control', 'projected-rehearsal')


def register(args):
    source = args.fit
    registration = load(source / 'registration.json')
    contract = load(source / 'fit/contract.json')
    frozen = source / 'fit/update-400.safetensors'
    training = [row for row in registration['rows'] if row['partition'] == 'fit']
    order = rehearsal_order(training, 3, recovery_replay=True)
    # Step 400 leaves the next untouched three-source/one-stock group.
    first = 400
    while order[first]['mode'] != 'same-voice' or order[first-1]['mode'] == 'same-voice':
        first += 1
    selected = order[first:first+4*args.groups]
    groups = [selected[i:i+4] for i in range(0, len(selected), 4)]
    if len(groups) != args.groups or any([row['mode'] == 'same-voice' for row in chunk] != [True, True, True, False] for chunk in groups):
        raise ValueError('Expected matched three-source/one-stock fitting groups')
    args.root.mkdir(exist_ok=True)
    (args.root / 'registration.json').write_bytes((source / 'registration.json').read_bytes())
    (args.root / 'fit').mkdir()
    schedule = {'scope': 'Same previously registered shuffled fitting-only source/rehearsal sequence for both new pilot arms.',
        'first_original_schedule_slot': first+1, 'groups': [[row['id'] for row in chunk] for chunk in groups],
        'warmstart': str(frozen), 'warmstart_sha256': digest(frozen), 'full_registration_sha256': digest(args.root/'registration.json')}
    write_json(args.root/'schedule.json', schedule)
    write_json(args.root/'fit/contract.json', {'scope': 'Matched short pilot, not the full dense curriculum. Identical checkpoint, exposure groups, optimizer, LR and original actual PCM path in both arms.',
        'registration_sha256': digest(args.root/'registration.json'), 'audit_sha256': contract['audit_sha256'],
        'schedule_sha256': digest(args.root/'schedule.json'), 'gain_targets_sha256': contract['gain_targets_sha256'],
        'warmstart_sha256': schedule['warmstart_sha256'], 'arms': list(ARMS), 'learning_rate': args.lr,
        'optimizer_steps_per_arm': len(groups), 'examples_per_update': 4,
        'control': 'Existing separately clipped per-example loss combination, average 3 source and 1 native gradients in one AdamW update.',
        'candidate': 'Cap each true actual speaker and phone gradient at mel norm separately. Project mean source gradient away from conflicting native gradient, then average with native as in control.'})


def combine_gradients(source, native, projected):
    mean = torch.stack(source).mean(0)
    dot = mean @ native
    if projected and dot < 0:
        mean = mean - dot / native.square().sum().clamp_min(1e-12) * native
    return (3. * mean + native) / 4., float(dot)


def example_gradient(core, engine, row, target, anchors, speaker, phones, parameters, independently_balanced):
    feature = Path(target['feature_file'])
    if any(target[key] != row[key] for key in ('source_sha256', 'target_sha256', 'partition', 'mode')) or digest(feature) != target['feature_sha256']:
        raise ValueError('Actual gain target changed')
    with torch.no_grad():
        item = prepare_case(row, core, engine, anchors, speaker, phones)
        values = load_file(feature, device='cuda')
        item['gold'] = values.get('gain_aware_mel', item['gold']).reshape_as(item['gold'])
    mel, transition, cosine, phone, _, emitted = actual_losses(core, engine, item, speaker, phones)
    main = vector(mel + .5 * transition, parameters)
    energy = vector(2. * level_loss(emitted, values['speech_packet_power']), parameters)
    scale = norm(main)
    if independently_balanced:
        speech = vector(6. * (1. - cosine), parameters)
        words = vector(.25 * phone, parameters, retain=False)
        waveform = cap(speech, scale) + cap(words, scale)
    else:
        waveform = cap(vector(6. * (1. - cosine) + .25 * phone, parameters, retain=False), scale)
    gradient = main + cap(energy, scale) + waveform
    if not torch.isfinite(gradient).all():
        raise ValueError('Non-finite actual native acoustic gradient')
    return cap(gradient * (1. if row['mode'] == 'same-voice' else 2.), 1.), {
        'mel': float(mel.detach()), 'speaker_cosine': float(cosine.detach()), 'phone_kl': float(phone.detach())}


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
    history = []
    for arm in ARMS:
        with torch.no_grad():
            for name, layer in adapters.items():
                layer.down.weight.copy_(frozen_weights[name+'.down'])
                layer.up.weight.copy_(frozen_weights[name+'.up'])
        torch.manual_seed(SEED)
        optimizer = torch.optim.AdamW(parameters, lr=contract['learning_rate'], weight_decay=.0001, foreach=False)
        projected = arm == 'projected-rehearsal'
        for group, ids in enumerate(schedule['groups'], 1):
            optimizer.zero_grad(set_to_none=True)
            data = [example_gradient(core, engine, by_id[identifier], target_by_id[identifier], anchors, speaker, phones, parameters, projected) for identifier in ids]
            direction, dot = combine_gradients([item[0] for item in data[:3]], data[3][0], projected)
            offset = 0
            for parameter in parameters:
                size = parameter.numel()
                parameter.grad = direction[offset:offset+size].reshape_as(parameter).clone()
                offset += size
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            history.append({'arm': arm, 'group': group, 'preprojection_dot': dot, 'rows': [dict(id=identifier, **item[1]) for identifier, item in zip(ids, data)]})
            print(f'group {len(history)}/{2*len(schedule["groups"])} {arm} {group} dot={dot:.6f}', flush=True)
        checkpoint_weights(adapters, root/f'{arm}.safetensors')
        del optimizer
    write_json(root/'waveform-gradients.json', {'scope': 'Actual matched pilot gradients and fitting-only metrics. Independent actual frozen PCM evaluation is separate.', 'history': history, 'peak_mib': torch.cuda.max_memory_reserved()/1024**2})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'run'))
    for name in ('root', 'fit', 'targets', 'model', 'audit', 'upstream', 'speaker-teacher', 'speaker-manifest', 'phones'):
        cli.add_argument('--'+name, type=Path)
    cli.add_argument('--groups', type=int, default=16)
    cli.add_argument('--lr', type=float, default=.000075)
    cli.add_argument('--gpu')
    cli.add_argument('--memory-mib', type=int)
    args = cli.parse_args()
    register(args) if args.mode == 'register' else run(args)
