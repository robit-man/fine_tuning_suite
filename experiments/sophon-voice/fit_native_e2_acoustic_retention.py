"""Joint measured-mel, emitted speaker and phone supervision on the native two-step E2 path."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file, save_file
from torchaudio.functional import resample

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_native_waveform_projection import native_mels
from fit_native_e2_supervised_flow import SEED, install, load_original
from native_hift_replay import DecodeWindow, pcm16_bytes
from native_hift_source import prepare_native_source, render_native_source
from native_phone_supervision import phone_teacher, posterior, retention_kl
from probe_committed_native_codes import components
from render_native_e2_supervised_flow import render_condition

RATE = 24000
HOP = 480
PACKET = 16
PROMPT_CODES = 50


def checked(path, checksum):
    path = Path(path)
    if digest(path) != checksum:
        raise ValueError(f'Acoustic retention input changed: {path}')
    return path


def register(args):
    measured_path = args.dataset / 'summary.json'
    measured = read_pinned(measured_path, digest(measured_path))
    rows = [{**row, 'mode': 'same-voice'} for row in measured['rows']]
    teacher_path = args.teacher / 'capture/summary.json'
    teachers = read_pinned(teacher_path, digest(teacher_path))
    for row in teachers['rows']:
        if row['status'] != 'captured' or row['partition'] not in ('fit', 'internal-calibration'):
            continue
        rows.append({'id': 'default-' + row['id'], 'kind': 'default-code', 'mode': 'default-code',
                     'speaker': 'default-native', 'partition': row['partition'], 'text': row['text'],
                     'source': row['file'], 'source_sha256': row['pcm_sha256'],
                     'target_file': row['feature_file'], 'target_sha256': row['feature_sha256'],
                     'style': row['requested_style']})
    base_path = args.baseline / 'base/summary.json'
    base = read_pinned(base_path, digest(base_path))
    for row in base['rows']:
        if row['mode'] == 'native-history':
            rows.append({**row, 'kind': 'default-history', 'source': row['file'],
                         'source_sha256': row['sha256'], 'target_file': row['mel_file'],
                         'target_sha256': row['mel_sha256']})
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Joint acoustic split contains duplicate target IDs')
    counts = defaultdict(int)
    for row in rows:
        counts[row['partition'] + '/' + row['kind']] += 1
    # Use the entire fitting partition. Fix a smaller monitoring subset of the
    # internal panel before fitting; full independent PCM qualification follows.
    internal = defaultdict(list)
    for row in rows:
        if row['partition'] == 'internal-calibration':
            internal[row['kind']].append(row)
    monitoring = [row['id'] for kind, group in internal.items()
                  for row in sorted(group, key=lambda item: sha256(item['id'].encode()).digest())[:12 if kind == 'human' else 8]]
    args.out.mkdir(exist_ok=True)
    write_json(args.out / 'registration.json', {
        'scope': 'All admitted measured clean same-voice fitting targets plus original default-voice fitting rehearsal, preserving every internal split. Two-step native output and causal HiFT supervision with fixed source acoustic, identity and phone teachers.',
        'dataset_sha256': digest(measured_path), 'provider_capture_sha256': digest(teacher_path),
        'original_baseline_sha256': digest(base_path), 'counts': dict(counts),
        'monitoring_ids': monitoring, 'rows': rows,
    })


def waveform_windows(hift, frames, device):
    """Original 16-frame renderer and 40-frame HiFT context with exact emitted slices."""
    lookahead = hift.f0_predictor.condnet[0].causal_padding
    future = hift.conv_pre_look_right
    emitted = 0
    batches = []
    for first in range(0, frames, PACKET):
        prefix = min(first + PACKET, frames)
        final = prefix == frames
        start = max(0, first - 40)
        stop = prefix if final else prefix - lookahead
        length = (stop - start - (0 if final else future + 1)) * HOP
        skip = max(0, emitted - start * HOP)
        count = max(0, length - skip)
        if length < 0:
            raise ValueError('Unexpected original HiFT lookahead geometry')
        shape = torch.empty((1, 1, (stop - start) * HOP), device=device)
        batches.append([DecodeWindow(start, stop, shape, final, ((0, skip, count),))])
        emitted += count
    if emitted != frames * HOP:
        raise ValueError('Causal HiFT window schedule does not cover the complete speech')
    return batches


def identity(model, signal):
    return F.normalize(model.encode_batch(resample(signal.float()[None], RATE, 16000)).flatten(), dim=0)


def exact_clock(signal, samples):
    return F.pad(signal, (0, max(0, samples - signal.numel())))[:samples]


def prepare_case(row, core, engine, anchors, speaker, phones):
    device = 'cuda'
    record = load_file(checked(row['target_file'], row['target_sha256']), device=device)
    gold = record['mel'].float().reshape(1, 80, -1)
    if row['mode'] == 'same-voice':
        ref = row['prompt']
        if ref['sha256'] not in anchors:
            data = load_file(checked(ref['file'], ref['sha256']), device=device)
            count = min(PROMPT_CODES, data['codes'].shape[-1])
            prompt = core.m2.pla(core.m2.emb(data['codes'][..., :count].long()))
            prompt = prompt.repeat_interleave(2, dim=1).transpose(1, 2).float()
            anchors[ref['sha256']] = ((prompt, data['mel'][..., :count*2].float()), data['embedding'].float())
        prompt, spk = anchors[ref['sha256']]
        codes = record['codes'].long()
        mu = core.m2.pla(core.m2.emb(codes)).repeat_interleave(2, dim=1).transpose(1, 2).float()
    else:
        prompt, spk = anchors['default']
        if row['mode'] == 'native-history':
            frames = load_file(checked(row['frames'], row['frames_sha256']), device=device)['frames']
            _, mu, _ = components(engine, core, frames, row['adapter_plans'])
        else:
            codes = record['speech_token'].long()
            mu = core.m2.pla(core.m2.emb(codes)).repeat_interleave(2, dim=1).transpose(1, 2).float()
    if gold.shape != mu.shape:
        raise ValueError('Native measured target and committed decoder clock differ')
    audio = torch.from_numpy(pcm16(checked(row['source'], row['source_sha256']), row['source_sha256']).copy()).float().cuda()
    aligned = exact_clock(audio, mu.shape[-1] * HOP)
    windows = waveform_windows(core.hift, mu.shape[-1], mu.device)
    return {'row': row, 'gold': gold, 'mu': mu, 'prompt': prompt, 'spk': spk,
            'windows': windows, 'identity': identity(speaker, audio), 'phones': posterior(phones, aligned)}


def solve(core, engine, example, speaker, phones, *, gradient):
    core.prompts['en'] = example['prompt']
    core.spk['en'] = example['spk']
    mel = native_mels(engine, core, 'en', example['mu'], gradient=gradient)
    pcm = render_native_source(core.hift, mel, example['windows'], recompute=gradient)
    if pcm.numel() != example['mu'].shape[-1] * HOP:
        raise ValueError('Native emitted speech lost its registered sample clock')
    if gradient:
        embedding = checkpoint(identity, speaker, pcm, use_reentrant=False)
        phone = checkpoint(posterior, phones, pcm, use_reentrant=False)
    else:
        embedding = identity(speaker, pcm)
        phone = posterior(phones, pcm)
    if phone.shape != example['phones'].shape:
        raise ValueError('Source and generated native phone clocks disagree')
    mel_loss = F.mse_loss(mel, example['gold'])
    transition = F.l1_loss(torch.diff(mel, dim=-1), torch.diff(example['gold'], dim=-1))
    source_identity = embedding @ example['identity']
    phone_loss = retention_kl(phone, example['phones'])
    return mel_loss, transition, source_identity, phone_loss, pcm, mel


def checkpoint_weights(adapters, path):
    save_file({name + '.' + factor: tensor.detach().cpu().contiguous()
               for name, layer in adapters.items()
               for factor, tensor in (('down', layer.down.weight), ('up', layer.up.weight))}, str(path))


def fit(args):
    from speechbrain.inference.classifiers import EncoderClassifier
    from torch.nn.utils import parametrize
    registration_path = args.root / 'registration.json'
    registration = read_pinned(registration_path, digest(registration_path))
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
    manifest = read_pinned(args.speaker_manifest, digest(args.speaker_manifest))
    for name, checksum in manifest['files'].items():
        checked(args.speaker_teacher / name, checksum)
    speaker = EncoderClassifier.from_hparams(source=str(args.speaker_teacher), savedir=str(args.out / 'speaker'),
        overrides={'pretrained_path': str(args.speaker_teacher)}, run_opts={'device': 'cuda'}).eval().requires_grad_(False)
    phones = phone_teacher(args.phones, read_pinned(args.phones, digest(args.phones))).cuda().eval().requires_grad_(False)
    anchors = {'default': (core.prompts['en'], core.spk['en'])}
    training = [row for row in registration['rows'] if row['partition'] == 'fit']
    monitor = [row for row in registration['rows'] if row['id'] in registration['monitoring_ids']]
    if not training or not monitor or any(row['partition'] != 'internal-calibration' for row in monitor):
        raise ValueError('Use only the admitted fitting partition for optimization')
    # A prospective fitting control verifies the actual native vocoder schedule
    # and the differentiable solver against the genuine unmodified renderer.
    control = min(training, key=lambda row: sha256(row['id'].encode()).digest())
    with torch.no_grad():
        trial = prepare_case(control, core, engine, anchors, speaker, phones)
        core.prompts['en'], core.spk['en'] = trial['prompt'], trial['spk']
        pcm, actual_mel, _ = render_condition(engine, core, trial['mu'])
        actual_mel = actual_mel.cuda()[None]
        recreated = render_native_source(hift, actual_mel, trial['windows'])
        _, _, _, _, _, eager = solve(core, engine, trial, speaker, phones, gradient=False)
        if pcm16_bytes(recreated) != pcm:
            raise ValueError('Differentiable HiFT schedule failed original exact PCM replay')
        sanity = {'id': control['id'], 'source_pcm_bytes': len(pcm), 'exact_original_vocoder_pcm': True,
                  'eager_native_mel_mae': float((actual_mel - eager).abs().mean()),
                  'eager_native_mel_max_error': float((actual_mel - eager).abs().max())}
    if args.resume:
        stored = read_pinned(args.out / 'renderer-check.json', digest(args.out / 'renderer-check.json'))
        if stored != sanity:
            raise ValueError('Resumed native renderer no longer matches its original check')
    else:
        write_json(args.out / 'renderer-check.json', sanity)
    del trial, recreated, actual_mel, eager
    # Independent heads are frozen and the optimizer owns only the original
    # estimator's final four block projections and output low-rank factors.
    adapters = install(decoder.estimator)
    parameters = [p for unit in adapters.values() for p in (unit.down.weight, unit.up.weight)]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=.0001)
    contract = {'registration_sha256': digest(registration_path), 'audit_sha256': digest(args.audit),
                'speaker_manifest_sha256': digest(args.speaker_manifest), 'phone_teacher_sha256': digest(args.phones),
                'layers': list(adapters), 'learning_rate': args.lr, 'epochs': args.epochs,
                'loss_weights': {'mel': 1., 'transition': .5, 'speaker': 6., 'phone': .25,
                                 'default_rehearsal_multiplier': 2.}, 'seed': SEED}
    state_path = args.out / 'resume.pt'
    history = []
    if args.resume:
        if read_pinned(args.out / 'contract.json', digest(args.out / 'contract.json')) != contract:
            raise ValueError('Resume would change the acoustic fitting contract')
        state = torch.load(state_path, map_location='cuda', weights_only=True)
        for name, unit in adapters.items():
            unit.down.weight.data.copy_(state['factors'][name]['down'])
            unit.up.weight.data.copy_(state['factors'][name]['up'])
        optimizer.load_state_dict(state['optimizer'])
        history = state['history']
        del state
    else:
        write_json(args.out / 'contract.json', contract)
    ready = args.out / 'ready.json'
    ready.unlink(missing_ok=True)
    write_json(ready, {'pid': os.getpid(), 'gpu': args.gpu, 'updates': len(training)*args.epochs})

    def save_state():
        temporary = args.out / 'resume.tmp'
        factors = {name: {'down': unit.down.weight.detach().cpu(), 'up': unit.up.weight.detach().cpu()}
                   for name, unit in adapters.items()}
        torch.save({'factors': factors, 'optimizer': optimizer.state_dict(), 'history': history}, temporary)
        temporary.replace(state_path)
    def summarize(example, losses):
        return dict(id=example['row']['id'], kind=example['row']['kind'], mel=float(losses[0]),
                    transition=float(losses[1]), speaker_cosine=float(losses[2]), phone_kl=float(losses[3]))
    @torch.no_grad()
    def validate(label):
        results = []
        for row in monitor:
            example = prepare_case(row, core, engine, anchors, speaker, phones)
            losses = solve(core, engine, example, speaker, phones, gradient=False)
            results.append(summarize(example, losses))
        groups = defaultdict(list)
        for row in results:
            groups[row['kind']].append(row)
        summary = {kind: {metric: sum(row[metric] for row in values)/len(values)
                   for metric in ('mel', 'transition', 'speaker_cosine', 'phone_kl')} | {'cases': len(values)}
                   for kind, values in groups.items()}
        write_json(args.out / f'validation-{label}.json', {'label': label, 'summary': summary, 'rows': results})
        print('validation ' + label + ' ' + json.dumps(summary), flush=True)
    if not (args.out / 'validation-base.json').exists():
        validate('base')
        save_state()
    for epoch in range(1, args.epochs + 1):
        order = training.copy()
        Random(SEED + epoch).shuffle(order)
        for slot, row in enumerate(order):
            if (epoch-1)*len(training)+slot < len(history):
                continue
            with torch.no_grad():
                example = prepare_case(row, core, engine, anchors, speaker, phones)
            optimizer.zero_grad(set_to_none=True)
            losses = solve(core, engine, example, speaker, phones, gradient=True)
            mel, transition, cosine, phone, _, _ = losses
            own = 2. if row['mode'] != 'same-voice' else 1.
            objective = own * (mel + .5 * transition + 6. * (1. - cosine) + .25 * phone)
            if not torch.isfinite(objective):
                raise ValueError('Non-finite actual acoustic objective')
            gradient_receipt = args.out / 'waveform-gradients.json'
            if row['mode'] == 'same-voice' and not gradient_receipt.exists():
                norms = {}
                for name, term in [('speaker', 1.-cosine), ('phone', phone)]:
                    directions = torch.autograd.grad(term, parameters, retain_graph=True, allow_unused=True)
                    norm = sum(float(grad.detach().square().sum()) for grad in directions if grad is not None)**.5
                    if not 0 < norm < float('inf'):
                        raise ValueError(f'Actual waveform {name} training objective has no finite gradient')
                    norms[name] = norm
                write_json(gradient_receipt, {'id': row['id'], 'norms': norms})
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            if not history and float(norm) <= 0.:
                raise ValueError('No gradient from actual mel/waveform objectives')
            optimizer.step()
            result = {**summarize(example, losses), 'update': len(history)+1, 'epoch': epoch,
                      'objective': float(objective.detach()), 'gradient_norm': float(norm)}
            history.append(result)
            print('update ' + str(len(history)) + '/' + str(len(training)*args.epochs) + ' ' + json.dumps(result), flush=True)
            if len(history) % 100 == 0:
                checkpoint_weights(adapters, args.out / f'update-{len(history)}.safetensors')
                save_state()
            del example, losses, objective
        checkpoint_weights(adapters, args.out / f'epoch-{epoch}.safetensors')
        if not (args.out / f'validation-{epoch}.json').exists():
            validate(str(epoch))
        save_state()
    write_json(args.out / 'summary.json', {'contract_sha256': digest(args.out / 'contract.json'),
               'history': history, 'peak_mib': torch.cuda.max_memory_reserved()/1024**2,
               'checkpoints': [{'epoch': epoch, 'file': f'epoch-{epoch}.safetensors',
                                'sha256': digest(args.out / f'epoch-{epoch}.safetensors')}
                               for epoch in range(1, args.epochs+1)]})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'fit'))
    for name in ('dataset','teacher','baseline','root','out','audit','model','upstream','speaker-teacher','speaker-manifest','phones'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--gpu')
    cli.add_argument('--memory-mib',type=int)
    cli.add_argument('--lr',type=float,default=.00005)
    cli.add_argument('--epochs',type=int,default=1)
    cli.add_argument('--resume',action='store_true')
    args = cli.parse_args()
    register(args) if args.mode == 'register' else fit(args)
