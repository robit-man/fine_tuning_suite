"""Train native E2 on gain-aware real source mels and actual emitted speech levels."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from random import Random
from types import SimpleNamespace
import json
import os

import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.nn.utils import parametrize

from audit_opening_breath import digest, write_json
from fit_native_e2_acoustic_retention import checkpoint_weights, checked, prepare_case, solve
from fit_native_e2_balanced_retention import actual_losses, gradient_norm, load
from fit_native_e2_supervised_flow import SEED, install, load_original
from native_hift_replay import pcm16_bytes
from native_hift_source import prepare_native_source, render_native_source
from native_phone_supervision import phone_teacher
from prepare_native_e2_gain_targets import NATIVE_GAIN, level_loss, speech_packet_power
from render_native_e2_supervised_flow import render_condition


def speech_delta(signal,target):
    with torch.no_grad():
        actual=speech_packet_power(signal)
        active=target>1e-5
        return float(10.*torch.log10((actual[active].mean()+1e-8)/(target[active].mean()+1e-8)))


def combine_gradients(parameters, primary, level, waveform, level_scale, wave_scale):
    combined = []
    for parameter, direct, energy, actual in zip(parameters, primary, level, waveform, strict=True):
        if direct is None and energy is None and actual is None:
            combined.append(None)
            continue
        gradient = torch.zeros_like(parameter)
        if direct is not None:
            gradient.add_(direct)
        if energy is not None:
            gradient.add_(energy, alpha=level_scale)
        if actual is not None:
            gradient.add_(actual, alpha=wave_scale)
        combined.append(gradient)
    return combined


def protect_paired_gradient(gradients, retention, primary_norm):
    """Remove the first-order component that increases the frozen stock retention loss."""
    retention_norm = gradient_norm(retention)
    if not bool(torch.isfinite(retention_norm)):
        raise ValueError('Non-finite paired native retention gradient')
    if float(retention_norm) <= 1e-12:
        return gradients
    dot = sum((value.detach().float() * anchor.detach().float()).sum()
              for value, anchor in zip(gradients, retention, strict=True)
              if value is not None and anchor is not None)
    conflicting = min(0., float(dot / retention_norm.square().clamp_min(1e-12)))
    scale = min(1., float(primary_norm / retention_norm.clamp_min(1e-12)))
    result = []
    for value, anchor in zip(gradients, retention, strict=True):
        if anchor is None:
            result.append(value)
        elif value is None:
            result.append(anchor * (scale - conflicting))
        else:
            result.append(value + anchor * (scale - conflicting))
    return result


def joint_backward(primary,level,waveform,parameters,multiplier,*,paired=None):
    """Balance each true forward parameter derivative independently against mel."""
    main=torch.autograd.grad(primary,parameters,retain_graph=True,allow_unused=True)
    loud=torch.autograd.grad(level,parameters,retain_graph=True,allow_unused=True)
    wave=torch.autograd.grad(waveform,parameters,retain_graph=paired is not None,allow_unused=True)
    main_norm=gradient_norm(main);level_norm=gradient_norm(loud);wave_norm=gradient_norm(wave)
    if not all(bool(torch.isfinite(value)) for value in (main_norm,level_norm,wave_norm)):
        raise ValueError('Non-finite actual acoustic target gradient')
    level_scale=min(1.,float(main_norm/level_norm.clamp_min(1e-12)))
    wave_scale=min(1.,float(main_norm/wave_norm.clamp_min(1e-12)))
    gradients = combine_gradients(parameters, main, loud, wave, level_scale, wave_scale)
    if paired is not None:
        retention = torch.autograd.grad(paired, parameters, allow_unused=True)
        gradients = protect_paired_gradient(gradients, retention, main_norm)
    for parameter, gradient in zip(parameters, gradients, strict=True):
        if gradient is not None:
            parameter.grad = gradient.mul_(multiplier)
    return float(main_norm),float(level_norm),float(wave_norm),level_scale,wave_scale


def fit(args):
    from speechbrain.inference.classifiers import EncoderClassifier

    registration_path = args.root / 'registration.json'
    registration = load(registration_path)
    target_path = args.targets / 'summary.json'
    targets = load(target_path)
    if targets['registration_sha256'] != digest(registration_path):
        raise ValueError('Gain-aware target preparation changed the fitting registration')
    target_by_id = {row['id']: row for row in targets['rows']}
    if len(target_by_id) != len(registration['rows']) or set(target_by_id) != {row['id'] for row in registration['rows']}:
        raise ValueError('Incomplete gain-aware speech targets')
    args.out.mkdir(mode=0o700, exist_ok=args.resume)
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
    manifest = load(args.speaker_manifest)
    for name, checksum in manifest['files'].items():
        checked(args.speaker_teacher / name, checksum)
    speaker = EncoderClassifier.from_hparams(source=str(args.speaker_teacher), savedir=str(args.out / 'speaker'),
        overrides={'pretrained_path': str(args.speaker_teacher)}, run_opts={'device': 'cuda'}).eval().requires_grad_(False)
    phones = phone_teacher(args.phones, load(args.phones)).cuda().eval().requires_grad_(False)
    anchors = {'default': (core.prompts['en'], core.spk['en'])}
    training = [row for row in registration['rows'] if row['partition'] == 'fit']
    monitor = [row for row in registration['rows'] if row['id'] in registration['monitoring_ids']]
    if not training or not monitor or any(row['partition'] != 'internal-calibration' for row in monitor):
        raise ValueError('Independent acoustic monitor must remain outside optimization')
    def prepared(row):
        item = prepare_case(row, core, engine, anchors, speaker, phones)
        specification = target_by_id[row['id']]
        if any(specification[key] != row[key] for key in ('source_sha256','target_sha256','partition','mode')):
            raise ValueError('Prepared gain target no longer matches original source')
        features = load_file(checked(specification['feature_file'], specification['feature_sha256']), device='cuda')
        item['original_gold'] = item['gold']
        item['gold'] = features.get('gain_aware_mel', item['gold']).reshape_as(item['gold'])
        item['target_power'] = features['speech_packet_power'].float()
        return item

    with torch.no_grad():
        trial = prepared(training[0])
        core.prompts['en'], core.spk['en'] = trial['prompt'], trial['spk']
        original_pcm, original_mel, _ = render_condition(engine, core, trial['mu'])
        original_mel = original_mel.cuda()[None]
        original_replay = render_native_source(hift, original_mel, trial['windows'])
        if pcm16_bytes(original_replay) != original_pcm:
            raise ValueError('Native source renderer did not reproduce the original causal PCM')
        _, _, _, _, pcm, mel = solve(core, engine, trial, speaker, phones, gradient=False)
        current = render_native_source(hift, mel, trial['windows'], pitch_reference=mel.detach())
        if pcm16_bytes(pcm) != pcm16_bytes(current):
            raise ValueError('Holding pitch by value changed the original full forward PCM')
        sanity = {'id': training[0]['id'], 'identical_forward_pcm': True, 'samples': pcm.numel(),
                  'exact_original_vocoder_pcm': True,
                  'eager_native_mel_mae': float((original_mel-mel).abs().mean())}
    del trial, current, pcm, mel, original_mel, original_replay, original_pcm
    patches = install(decoder.estimator)
    parameters = [parameter for layer in patches.values() for parameter in (layer.down.weight, layer.up.weight)]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=.0001, foreach=False)
    contract = {'registration_sha256': digest(registration_path), 'audit_sha256': digest(args.audit),
        'speaker_manifest_sha256': digest(args.speaker_manifest), 'phone_teacher_sha256': digest(args.phones),
        'layers': list(patches), 'learning_rate': args.lr, 'epochs': 1, 'seed': SEED,
        'loss_weights': {'mel': 1., 'transition': .5, 'speaker': 6., 'phone': .25, 'default_rehearsal_multiplier': 2.},
        'waveform_gradient_cap_relative_to_mel': 1., 'source_pitch_derivative': 'held-by-value',
        'gain_targets_sha256': digest(target_path), 'same_voice_measured_input_gain': 1./NATIVE_GAIN,
        'native_output_gain': NATIVE_GAIN, 'actual_log_speech_level_weight': 2.,
        'level_gradient_cap_relative_to_mel': 1.}
    state_path = args.out / 'resume.pt'
    history = []
    if args.resume:
        if load(args.out / 'contract.json') != contract or load(args.out / 'renderer-check.json') != sanity:
            raise ValueError('Resume would change the native balanced fitting contract')
        saved = torch.load(state_path, map_location='cuda', weights_only=True)
        for name, layer in patches.items():
            layer.down.weight.data.copy_(saved['factors'][name]['down'])
            layer.up.weight.data.copy_(saved['factors'][name]['up'])
        optimizer.load_state_dict(saved['optimizer'])
        history = saved['history']
        del saved
    else:
        write_json(args.out / 'contract.json', contract)
        write_json(args.out / 'renderer-check.json', sanity)
    write_json(args.out / 'ready.json', {'pid': os.getpid(), 'gpu': args.gpu, 'updates': len(training)})

    def save():
        temporary = args.out / 'resume.tmp'
        factors = {name: {'down': layer.down.weight.detach().cpu(), 'up': layer.up.weight.detach().cpu()} for name, layer in patches.items()}
        torch.save({'factors': factors, 'optimizer': optimizer.state_dict(), 'history': history}, temporary)
        temporary.replace(state_path)

    def summarize(item, losses):
        return {'id': item['row']['id'], 'kind': item['row']['kind'], 'mel': float(losses[0].detach()),
                'transition': float(losses[1].detach()), 'speaker_cosine': float(losses[2].detach()),
                'phone_kl': float(losses[3].detach()),
                'original_raw_mel_mse': float(F.mse_loss(losses[5], item['original_gold']).detach()),
                'actual_speech_level_loss': float(level_loss(losses[4], item['target_power']).detach()),
                'actual_speech_level_delta_db': speech_delta(losses[4],item['target_power'])}

    @torch.no_grad()
    def validate(label):
        results = []
        for row in monitor:
            example = prepared(row)
            results.append(summarize(example, solve(core, engine, example, speaker, phones, gradient=False)))
        groups = defaultdict(list)
        for result in results:
            groups[result['kind']].append(result)
        summary = {kind: {metric: sum(row[metric] for row in values)/len(values)
                   for metric in ('mel', 'transition', 'speaker_cosine', 'phone_kl', 'original_raw_mel_mse', 'actual_speech_level_loss', 'actual_speech_level_delta_db')} | {'cases': len(values)}
                   for kind, values in groups.items()}
        write_json(args.out / f'validation-{label}.json', {'label': label, 'summary': summary, 'rows': results})
        print('validation ' + label + ' ' + json.dumps(summary), flush=True)

    if not (args.out / 'validation-base.json').exists():
        validate('base')
        save()
    if len(history) in (100,400) and not (args.out / f'validation-{len(history)}.json').exists():
        validate(str(len(history)))
    order = training.copy()
    Random(SEED + 1).shuffle(order)
    for slot, row in enumerate(order):
        if slot < len(history):
            continue
        with torch.no_grad():
            example = prepared(row)
        optimizer.zero_grad(set_to_none=True)
        losses = actual_losses(core, engine, example, speaker, phones)
        mel, transition, cosine, phone, features, emitted = losses
        primary = mel + .5 * transition
        waveform = 6. * (1. - cosine) + .25 * phone
        own = 2. if row['mode'] != 'same-voice' else 1.
        actual_level = level_loss(emitted,example['target_power'])
        direct_norm, level_norm, waveform_norm, level_scale, scale = joint_backward(primary, 2.*actual_level, waveform, parameters, own)
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        if not history:
            if not 0. < direct_norm or not 0. < waveform_norm or not 0. < level_norm:
                raise ValueError('No finite actual mel or waveform training gradient')
            write_json(args.out / 'waveform-gradients.json', {'id': row['id'], 'mel_norm': direct_norm, 'waveform_norm': waveform_norm, 'waveform_scale': scale,
                'level_norm':level_norm,'level_scale':level_scale})
        optimizer.step()
        result = {**summarize(example, (mel,transition,cosine,phone,emitted,features)), 'update': slot+1, 'epoch': 1, 'mel_gradient_norm': direct_norm,
            'waveform_gradient_norm': waveform_norm, 'waveform_scale': scale, 'level_gradient_norm':level_norm,
            'level_gradient_scale':level_scale, 'gradient_norm': float(norm)}
        history.append(result)
        print(f'update {slot+1}/{len(training)} ' + json.dumps(result), flush=True)
        del losses, example, primary, waveform, actual_level, mel, transition, cosine, phone, features, emitted
        if len(history) % 100 == 0:
            checkpoint_weights(patches, args.out / f'update-{len(history)}.safetensors')
            save()
        if len(history) in (100,400):
            validate(str(len(history)))
    checkpoint_weights(patches, args.out / 'epoch-1.safetensors')
    if not (args.out / 'validation-1.json').exists():
        validate('1')
    save()
    write_json(args.out / 'summary.json', {'contract_sha256': digest(args.out / 'contract.json'), 'history': history,
        'peak_mib': torch.cuda.max_memory_reserved()/1024**2,
        'checkpoints': [{'epoch': 1, 'file': 'epoch-1.safetensors', 'sha256': digest(args.out / 'epoch-1.safetensors')}]})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('fit',))
    for name in ('root','out','targets','audit','model','upstream','speaker-teacher','speaker-manifest','phones'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--gpu',required=True)
    cli.add_argument('--memory-mib',type=int,required=True)
    cli.add_argument('--lr',type=float,default=.00015)
    cli.add_argument('--resume',action='store_true')
    fit(cli.parse_args())
