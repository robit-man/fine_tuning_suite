"""Continue native gain-aware optimization with dense independent stock replay."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
from types import SimpleNamespace
import json
import os
import wave

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from torch.nn.utils import parametrize

from audit_opening_breath import digest, write_json
from fit_native_e2_acoustic_retention import checkpoint_weights, checked, identity, prepare_case, solve
from fit_native_e2_balanced_retention import actual_losses, load
from fit_native_e2_gain_retention import joint_backward, speech_delta
from fit_native_e2_supervised_flow import SEED, install, load_original, replace_linear
from native_hift_replay import pcm16_bytes
from native_hift_source import prepare_native_source, render_native_source
from native_phone_supervision import phone_teacher, posterior, retention_kl
from prepare_native_e2_gain_targets import NATIVE_GAIN, level_loss
from render_native_e2_supervised_flow import render_condition


def rehearsal_order(training,interval,recovery_replay=False):
    """Every measured source once; independently reshuffle complete stock replay cycles."""
    source=[row for row in training if row['mode']=='same-voice']
    rehearsal=[row for row in training if row['mode']!='same-voice']
    if interval<1 or not source or not rehearsal:
        raise ValueError('Both real source fitting and stock rehearsal are required')
    rng=Random(SEED+1)
    rng.shuffle(source)
    rng.shuffle(rehearsal)
    order=rehearsal.copy() if recovery_replay else []
    position=0
    for first in range(0,len(source),interval):
        order.extend(source[first:first+interval])
        if position==len(rehearsal):
            rng.shuffle(rehearsal)
            position=0
        order.append(rehearsal[position]);position+=1
    while len({row['id'] for row in order if row['mode']!='same-voice'})<len(rehearsal):
        order.append(rehearsal[position]);position+=1
    if {row['id'] for row in order}!={row['id'] for row in training}:
        raise ValueError('Dense replay schedule changed the admitted fitting source set')
    return order


def schedule_digest(order):
    return sha256(json.dumps([row['id'] for row in order],separators=(',',':')).encode()).hexdigest()



def paired_stock_terms(embedding, predicted, stock_identity, stock_phones, measured_phones):
    """Protect stock speaker identity and the phone frames supported by both original and measured speech."""
    if predicted.shape != stock_phones.shape or predicted.shape != measured_phones.shape:
        raise ValueError('Paired original and measured phone clocks differ')
    agreed = stock_phones.argmax(dim=-1) == measured_phones.argmax(dim=-1)
    phonetic = retention_kl(predicted[agreed], stock_phones[agreed]) if bool(agreed.any()) else predicted.sum() * 0.
    return embedding @ stock_identity, phonetic, agreed.float().mean()


@torch.no_grad()
def stock_teacher(item, core, engine, speaker, phones, patches, cache, contract_pin, baseline=None):
    """Cache the actual unmodified native PCM teacher, including its same-voice conditioning."""
    row = item['row']
    key = sha256(row['id'].encode()).hexdigest()
    data = cache / (key + '.safetensors')
    receipt = cache / (key + '.json')
    identity_fields = {'id': row['id'], 'source_sha256': row['source_sha256'],
                       'target_sha256': row['target_sha256'], 'contract_sha256': contract_pin,
                       'archived_baseline_sha256': baseline['sha256'] if baseline else None}
    if receipt.exists():
        record = load(receipt)
        if any(record[name] != value for name, value in identity_fields.items()):
            raise ValueError('Frozen paired stock teacher registration changed')
        tensors = load_file(checked(data, record['feature_sha256']), device='cuda')
        return tensors['identity'], tensors['phones']
    if baseline is not None:
        path = checked(baseline['file'], baseline['sha256'])
        with wave.open(str(path), 'rb') as handle:
            if (handle.getframerate(), handle.getnchannels(), handle.getsampwidth()) != (24_000, 1, 2):
                raise ValueError('Archived paired stock teacher must be original 24 kHz mono PCM16')
            raw = handle.readframes(handle.getnframes())
    else:
        import e2v2_stream as original
        import e2v2_kvc as kvc

        core.prompts['en'], core.spk['en'] = item['prompt'], item['spk']
        original._PS.clear()
        kvc._PKV.clear()
        for name, layer in patches.items():
            replace_linear(core.dec.estimator, name, layer.original)
        try:
            raw, _, _ = render_condition(engine, core, item['mu'])
        finally:
            for name, layer in patches.items():
                replace_linear(core.dec.estimator, name, layer)
            original._PS.clear()
            kvc._PKV.clear()
    audio = torch.frombuffer(bytearray(raw), dtype=torch.int16).float().cuda() / 32767.
    expected = item['mu'].shape[-1] * 480
    if audio.numel() != expected:
        raise ValueError('Paired stock teacher violated the native speech sample clock')
    voice, phonetic = identity(speaker, audio), posterior(phones, audio)
    if phonetic.shape != item['phones'].shape:
        raise ValueError('Paired stock teacher and measured phonetic clocks differ')
    temporary = data.with_suffix('.pending')
    save_file({'identity': voice.cpu().contiguous(), 'phones': phonetic.cpu().contiguous()}, temporary)
    temporary.replace(data)
    record = dict(identity_fields, stock_pcm_sha256=sha256(raw).hexdigest(), feature_sha256=digest(data), samples=expected)
    temporary = receipt.with_suffix('.pending')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(receipt)
    return voice, phonetic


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
    order = rehearsal_order(training,args.rehearsal_interval,args.recovery_replay)
    scheduled=load(args.root/'schedule.json')
    if (scheduled['registration_sha256']!=digest(registration_path)
            or scheduled['schedule_sha256']!=schedule_digest(order)
            or scheduled['total_updates']!=len(order)
            or scheduled['rehearsal_interval']!=args.rehearsal_interval
            or scheduled['recovery_replay']!=args.recovery_replay):
        raise ValueError('Dense replay schedule differs from prospective registration')
    monitor = [row for row in registration['rows'] if row['id'] in registration['monitoring_ids']]
    if not training or not monitor or any(row['partition'] != 'internal-calibration' for row in monitor):
        raise ValueError('Independent acoustic monitor must remain outside optimization')
    paired_monitor = {}
    if args.paired_stock_retention:
        if not args.paired_monitor_baseline or not args.paired_monitor_baseline_sha256:
            raise ValueError('Paired retention requires the prospectively pinned original monitor PCM receipt')
        paired_monitor = {row['id']: row for row in load(checked(args.paired_monitor_baseline, args.paired_monitor_baseline_sha256))['rows']}
        if set(paired_monitor) != {row['id'] for row in monitor}:
            raise ValueError('Paired original monitor coverage differs')
        for row in monitor:
            original = paired_monitor[row['id']]
            if any(original[key] != row[key] for key in ('partition', 'mode', 'text', 'source_sha256')):
                raise ValueError('Paired original monitor lineage changed')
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
    if digest(args.start_checkpoint)!=args.start_checkpoint_sha256:
        raise ValueError('Frozen warm-start checkpoint changed')
    starting=load_file(args.start_checkpoint,device='cuda')
    with torch.no_grad():
        for name,layer in patches.items():
            layer.down.weight.copy_(starting[name+'.down'])
            layer.up.weight.copy_(starting[name+'.up'])
    del starting
    parameters = [parameter for layer in patches.values() for parameter in (layer.down.weight, layer.up.weight)]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=.0001, foreach=False)
    contract = {'registration_sha256': digest(registration_path), 'audit_sha256': digest(args.audit),
        'speaker_manifest_sha256': digest(args.speaker_manifest), 'phone_teacher_sha256': digest(args.phones),
        'layers': list(patches), 'learning_rate': args.lr, 'epochs': 1, 'seed': SEED,
        'loss_weights': {'mel': 1., 'transition': .5, 'speaker': 6., 'phone': .25, 'default_rehearsal_multiplier': 2.},
        'waveform_gradient_cap_relative_to_mel': 1., 'source_pitch_derivative': 'held-by-value',
        'gain_targets_sha256': digest(target_path), 'same_voice_measured_input_gain': 1./NATIVE_GAIN,
        'native_output_gain': NATIVE_GAIN, 'actual_log_speech_level_weight': 2.,
        'level_gradient_cap_relative_to_mel': 1.,
        'start_checkpoint_sha256':args.start_checkpoint_sha256,'rehearsal_interval':args.rehearsal_interval,
        'unique_fitting_sources':len(training),'total_updates':len(order),'recovery_replay':args.recovery_replay,
        'schedule_sha256':schedule_digest(order)}
    if args.paired_stock_retention:
        contract['paired_stock_retention'] = {
            'teacher': 'actual unmodified native PCM, same acoustic input and conditioning',
            'speaker_weight': 6., 'consensus_phone_weight': .25,
            'phone_mask': 'original and measured teacher frame argmax agreement',
            'gradient': 'project conflicting source correction off retention gradient; independent cap at primary norm',
            'monitor_baseline_sha256': args.paired_monitor_baseline_sha256,
        }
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
    write_json(args.out / 'ready.json', {'pid': os.getpid(), 'gpu': args.gpu, 'updates': len(order)})
    paired_cache = args.out / 'paired-stock'
    if args.paired_stock_retention:
        paired_cache.mkdir(mode=0o700, exist_ok=True)
    contract_pin = digest(args.out / 'contract.json')

    def paired_terms(item, candidate_identity, candidate_phones):
        stock_identity, stock_phones = stock_teacher(item, core, engine, speaker, phones, patches, paired_cache, contract_pin,
                                                       paired_monitor[item['row']['id']])
        return paired_stock_terms(candidate_identity, candidate_phones, stock_identity, stock_phones, item['phones'])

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
            solved = solve(core, engine, example, speaker, phones, gradient=False)
            result = summarize(example, solved)
            if args.paired_stock_retention:
                paired = paired_terms(example, identity(speaker, solved[4]), posterior(phones, solved[4]))
                result.update(paired_stock_cosine=float(paired[0]), paired_stock_phone_kl=float(paired[1]),
                              paired_stock_agreed_fraction=float(paired[2]))
            results.append(result)
        groups = defaultdict(list)
        for result in results:
            groups[result['kind']].append(result)
        metrics = ('mel', 'transition', 'speaker_cosine', 'phone_kl', 'original_raw_mel_mse', 'actual_speech_level_loss', 'actual_speech_level_delta_db')
        if args.paired_stock_retention:
            metrics += ('paired_stock_cosine', 'paired_stock_phone_kl', 'paired_stock_agreed_fraction')
        summary = {kind: {metric: sum(row[metric] for row in values)/len(values) for metric in metrics} | {'cases': len(values)}
                   for kind, values in groups.items()}
        write_json(args.out / f'validation-{label}.json', {'label': label, 'summary': summary, 'rows': results})
        print('validation ' + label + ' ' + json.dumps(summary), flush=True)

    if not (args.out / 'validation-base.json').exists():
        validate('base')
        save()
    if len(history) in (100,400) and not (args.out / f'validation-{len(history)}.json').exists():
        validate(str(len(history)))
    for slot, row in enumerate(order):
        if slot < len(history):
            continue
        with torch.no_grad():
            example = prepared(row)
            stock = stock_teacher(example, core, engine, speaker, phones, patches, paired_cache, contract_pin) if args.paired_stock_retention else None
        optimizer.zero_grad(set_to_none=True)
        losses = actual_losses(core, engine, example, speaker, phones, include_observations=args.paired_stock_retention)
        mel, transition, cosine, phone, features, emitted = losses[:6]
        primary = mel + .5 * transition
        waveform = 6. * (1. - cosine) + .25 * phone
        own = 2. if row['mode'] != 'same-voice' else 1.
        actual_level = level_loss(emitted,example['target_power'])
        paired_loss = None
        paired = None
        if stock is not None:
            paired = paired_stock_terms(losses[6], losses[7], stock[0], stock[1], example['phones'])
            paired_loss = 6. * (1. - paired[0]) + .25 * paired[1]
        direct_norm, level_norm, waveform_norm, level_scale, scale = joint_backward(primary, 2.*actual_level, waveform, parameters, own, paired=paired_loss)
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
        if paired is not None:
            result.update(paired_stock_cosine=float(paired[0].detach()), paired_stock_phone_kl=float(paired[1].detach()),
                          paired_stock_agreed_fraction=float(paired[2].detach()))
        history.append(result)
        print(f'update {slot+1}/{len(order)} ' + json.dumps(result), flush=True)
        del losses, example, primary, waveform, actual_level, mel, transition, cosine, phone, features, emitted, stock, paired, paired_loss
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
    cli.add_argument('mode',choices=('fit','schedule'))
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--rehearsal-interval',type=int,default=3)
    cli.add_argument('--recovery-replay',action='store_true')
    cli.add_argument('--paired-stock-retention',action='store_true')
    cli.add_argument('--paired-monitor-baseline',type=Path)
    cli.add_argument('--paired-monitor-baseline-sha256')
    for name in ('out','targets','audit','model','upstream','speaker-teacher','speaker-manifest','phones','start-checkpoint'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--start-checkpoint-sha256')
    cli.add_argument('--gpu')
    cli.add_argument('--memory-mib',type=int)
    cli.add_argument('--lr',type=float,default=.000075)
    cli.add_argument('--resume',action='store_true')
    args=cli.parse_args()
    if args.mode=='schedule':
        registration=load(args.root/'registration.json')
        training=[row for row in registration['rows'] if row['partition']=='fit']
        order=rehearsal_order(training,args.rehearsal_interval,args.recovery_replay)
        planned={'registration_sha256':digest(args.root/'registration.json'),'unique_fitting_sources':len(training),
            'measured_source_updates':sum(row['mode']=='same-voice' for row in order),
            'native_rehearsal_updates':sum(row['mode']!='same-voice' for row in order),
            'unique_native_rehearsal':len({row['id'] for row in order if row['mode']!='same-voice'}),
            'total_updates':len(order),'rehearsal_interval':args.rehearsal_interval,'recovery_replay':args.recovery_replay,
            'schedule_sha256':schedule_digest(order)}
        write_json(args.root/'schedule.json',planned)
        print(json.dumps(planned))
    else:
        fit(args)
