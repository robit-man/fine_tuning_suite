"""Balance native mel supervision and actual waveform gradients with phase held by value."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from types import SimpleNamespace
import json
import os

import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint

from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_native_waveform_projection import native_mels
from fit_native_e2_acoustic_retention import (
    checkpoint_weights, checked, identity, prepare_case, solve,
)
from fit_native_e2_supervised_flow import SEED, install, load_original
from native_hift_replay import pcm16_bytes
from native_hift_source import prepare_native_source, render_native_source
from native_phone_supervision import phone_teacher, posterior, retention_kl
from render_native_e2_supervised_flow import render_condition


def load(path):
    return read_pinned(path, digest(path))


def register(previous, supplement, out):
    old = load(previous / 'registration.json')
    data = load(supplement / 'dataset/summary.json')
    known = {row['id']: row for row in old['rows']}
    existing_sources = {row['source_sha256'] for row in old['rows']}
    rows = list(old['rows'])
    added = []
    for row in data['rows']:
        if row['id'] in known:
            original = known[row['id']]
            if any(row[key] != original[key] for key in row):
                raise ValueError('Expanded dataset changed a previously registered input')
            continue
        if row['partition'] != 'fit' or row['source_sha256'] in existing_sources:
            raise ValueError('New acoustic sources must be unique fitting-only recordings')
        added.append(row['id'])
        rows.append({**row, 'mode': 'same-voice'})
        existing_sources.add(row['source_sha256'])
    if not added:
        raise ValueError('No admitted extra expressive training recordings')
    out.mkdir(exist_ok=True)
    write_json(out / 'registration.json', {
        **old, 'scope': 'Original pinned evaluation registration plus all newly admitted fitting-only expressive sources. Independent waveform and mel gradient balancing; no held optimization.',
        'previous_registration_sha256': digest(previous / 'registration.json'),
        'supplement_sha256': digest(supplement / 'dataset/summary.json'),
        'supplement_ids': added,
        'rows': rows, 'counts': dict(Counter(row['partition'] + '/' + row['kind'] for row in rows)),
    })


def gradient_norm(gradients):
    return torch.stack([value.detach().float().square().sum() for value in gradients if value is not None]).sum().sqrt()


def balanced_backward(primary, waveform, parameters, multiplier):
    """Use the measured parameter-gradient ratio to cap waveform influence at primary scale."""
    main = torch.autograd.grad(primary, parameters, retain_graph=True, allow_unused=True)
    wave = torch.autograd.grad(waveform, parameters, allow_unused=True)
    main_norm = gradient_norm(main)
    wave_norm = gradient_norm(wave)
    if not torch.isfinite(main_norm) or not torch.isfinite(wave_norm):
        raise ValueError('Non-finite native acoustic gradient')
    scale = min(1., float(main_norm / wave_norm.clamp_min(1e-12)))
    for parameter, direct, actual in zip(parameters, main, wave):
        if direct is None and actual is None:
            continue
        if direct is None:
            parameter.grad = actual * (multiplier * scale)
        elif actual is None:
            parameter.grad = direct * multiplier
        else:
            parameter.grad = (direct + actual * scale) * multiplier
    return float(main_norm), float(wave_norm), scale


def actual_losses(core, engine, item, speaker, phones, *, include_observations=False):
    core.prompts['en'], core.spk['en'] = item['prompt'], item['spk']
    mel = native_mels(engine, core, 'en', item['mu'], gradient=True)
    pcm = render_native_source(core.hift, mel, item['windows'], recompute=True, pitch_reference=mel.detach())
    embedding = checkpoint(identity, speaker, pcm, use_reentrant=False)
    phone = checkpoint(posterior, phones, pcm, use_reentrant=False)
    if pcm.numel() != item['mu'].shape[-1] * 480 or phone.shape != item['phones'].shape:
        raise ValueError('Actual waveform or phone clock changed')
    losses = (F.mse_loss(mel, item['gold']), F.l1_loss(torch.diff(mel, dim=-1), torch.diff(item['gold'], dim=-1)),
              embedding @ item['identity'], retention_kl(phone, item['phones']), mel, pcm)
    return (*losses, embedding, phone) if include_observations else losses


def fit(args):
    from speechbrain.inference.classifiers import EncoderClassifier

    registration_path = args.root / 'registration.json'
    registration = load(registration_path)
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
    with torch.no_grad():
        trial = prepare_case(training[0], core, engine, anchors, speaker, phones)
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
        'waveform_gradient_cap_relative_to_mel': 1., 'source_pitch_derivative': 'held-by-value'}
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
                'phone_kl': float(losses[3].detach())}

    @torch.no_grad()
    def validate(label):
        results = []
        for row in monitor:
            example = prepare_case(row, core, engine, anchors, speaker, phones)
            results.append(summarize(example, solve(core, engine, example, speaker, phones, gradient=False)))
        groups = defaultdict(list)
        for result in results:
            groups[result['kind']].append(result)
        summary = {kind: {metric: sum(row[metric] for row in values)/len(values)
                   for metric in ('mel', 'transition', 'speaker_cosine', 'phone_kl')} | {'cases': len(values)}
                   for kind, values in groups.items()}
        write_json(args.out / f'validation-{label}.json', {'label': label, 'summary': summary, 'rows': results})
        print('validation ' + label + ' ' + json.dumps(summary), flush=True)

    if not (args.out / 'validation-base.json').exists():
        validate('base')
        save()
    if len(history) == 400 and not (args.out / 'validation-400.json').exists():
        validate('400')
    order = training.copy()
    Random(SEED + 1).shuffle(order)
    for slot, row in enumerate(order):
        if slot < len(history):
            continue
        with torch.no_grad():
            example = prepare_case(row, core, engine, anchors, speaker, phones)
        optimizer.zero_grad(set_to_none=True)
        losses = actual_losses(core, engine, example, speaker, phones)
        mel, transition, cosine, phone, features, emitted = losses
        primary = mel + .5 * transition
        waveform = 6. * (1. - cosine) + .25 * phone
        own = 2. if row['mode'] != 'same-voice' else 1.
        direct_norm, waveform_norm, scale = balanced_backward(primary, waveform, parameters, own)
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        if not history:
            if not 0. < direct_norm or not 0. < waveform_norm:
                raise ValueError('No finite actual mel or waveform training gradient')
            write_json(args.out / 'waveform-gradients.json', {'id': row['id'], 'mel_norm': direct_norm, 'waveform_norm': waveform_norm, 'waveform_scale': scale})
        optimizer.step()
        result = {**summarize(example, losses), 'update': slot+1, 'epoch': 1, 'mel_gradient_norm': direct_norm,
            'waveform_gradient_norm': waveform_norm, 'waveform_scale': scale, 'gradient_norm': float(norm)}
        history.append(result)
        print(f'update {slot+1}/{len(training)} ' + json.dumps(result), flush=True)
        del losses, example, primary, waveform, mel, transition, cosine, phone, features, emitted
        if len(history) % 100 == 0:
            checkpoint_weights(patches, args.out / f'update-{len(history)}.safetensors')
            save()
        if len(history) == 400:
            validate('400')
    checkpoint_weights(patches, args.out / 'epoch-1.safetensors')
    if not (args.out / 'validation-1.json').exists():
        validate('1')
    save()
    write_json(args.out / 'summary.json', {'contract_sha256': digest(args.out / 'contract.json'), 'history': history,
        'peak_mib': torch.cuda.max_memory_reserved()/1024**2,
        'checkpoints': [{'epoch': 1, 'file': 'epoch-1.safetensors', 'sha256': digest(args.out / 'epoch-1.safetensors')}]})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'fit'))
    for name in ('previous', 'supplement', 'root', 'out', 'audit', 'model', 'upstream', 'speaker-teacher', 'speaker-manifest', 'phones'):
        cli.add_argument('--'+name, type=Path)
    cli.add_argument('--gpu')
    cli.add_argument('--memory-mib', type=int)
    cli.add_argument('--lr', type=float, default=.00015)
    cli.add_argument('--resume', action='store_true')
    args = cli.parse_args()
    if args.mode == 'register':
        register(args.previous, args.supplement, args.out)
    else:
        fit(args)
