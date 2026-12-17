"""Matched actual PCM fitting pilot for alignment-invariant source phoneme retention."""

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
from fit_native_e2_gain_rehearsal import rehearsal_order
from fit_native_e2_supervised_flow import SEED, install, load_original
from native_hift_source import prepare_native_source, render_native_source
from native_phone_supervision import phone_teacher, posterior, retention_kl
from prepare_native_e2_gain_targets import level_loss
from probe_native_e2_gradient_conflicts import cap
from probe_native_e2_waveform_gradients import load, norm, vector


ARMS = ('frame-phone-control', 'phone-sequence')


def register(args):
    source = args.fit
    contract = load(source/'fit/contract.json')
    registration = load(source/'registration.json')
    fitting = [row for row in registration['rows'] if row['partition']=='fit']
    order = rehearsal_order(fitting, contract['rehearsal_interval'], contract['recovery_replay'])
    warmstart = source/'fit/update-100.safetensors'
    # Use the exact already registered subsequent fitting sequence, starting
    # at the first full source/rehearsal group after the warm-start update.
    first = 100
    while order[first]['mode'] != 'same-voice' or order[first-1]['mode'] == 'same-voice':
        first += 1
    selected = order[first:first+args.examples]
    if len(selected)!=args.examples or not any(row['kind']=='provider' for row in selected):
        raise ValueError('Expected complete provider-rich fitting pilot exposures')
    args.root.mkdir(exist_ok=True)
    (args.root / 'registration.json').write_bytes((source / 'registration.json').read_bytes())
    (args.root / 'fit').mkdir()
    schedule={'scope':'Matched existing provider-rich fitting-only exposure sequence. Neither internal nor external held sources are optimized.',
              'first_original_schedule_slot':first+1,'examples':[row['id'] for row in selected],
              'warmstart':str(warmstart),'warmstart_sha256':digest(warmstart)}
    write_json(args.root/'schedule.json',schedule)
    write_json(args.root/'fit/contract.json', {'scope': 'Two matched short sequential optimizer pilots. Identical provider-rich update100 weights, fitting exposure sequence, optimizer, actual native forward and LR.',
        'registration_sha256': digest(args.root/'registration.json'), 'audit_sha256': contract['audit_sha256'],
        'schedule_sha256': digest(args.root/'schedule.json'), 'gain_targets_sha256': contract['gain_targets_sha256'],
        'warmstart_sha256': schedule['warmstart_sha256'], 'arms': list(ARMS), 'learning_rate': contract['learning_rate'],
        'optimizer_steps_per_arm': len(selected), 'examples_per_update': 1,
        'control': 'Existing actual mel, level, speaker, averaged frame phone KL with independent true phonetic/speaker derivative caps.',
        'candidate': 'Add alignment-invariant CTC cost for collapsed nonblank phoneme sequence independently derived from original matching source waveform, combined under same true phonetic derivative cap.'})


def source_sequence(log_probs, blank):
    tokens = torch.unique_consecutive(log_probs.argmax(-1))
    return tokens[tokens != blank]


def sequence_loss(predicted, target, blank):
    if target.numel()==0:
        return predicted.sum()*0.
    lengths = target.numel() + int((target[1:]==target[:-1]).sum())
    if lengths > predicted.shape[0]:
        raise ValueError('Source CTC phoneme sequence cannot fit original native frame clock')
    return F.ctc_loss(predicted[:,None], target[None], (len(predicted),), (target.numel(),), blank=blank, reduction='mean')


def example_gradient(core, engine, row, target, anchors, speaker, phones, parameters, phoneme_sequence):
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
    sequence = source_sequence(item['phones'], phones.config.pad_token_id)
    phonetic_ctc = sequence_loss(predicted, sequence, phones.config.pad_token_id)
    if not torch.isfinite(phonetic_ctc):
        raise ValueError('Non-finite original-source phoneme sequence loss')
    main = vector(mel + .5*transition, parameters)
    energy = vector(2.*level_loss(emitted, values['speech_packet_power']), parameters)
    scale = norm(main)
    speech = cap(vector(6.*(1.-cosine), parameters), scale)
    words = cap(vector(.25*phone, parameters, retain=phoneme_sequence), scale)
    if phoneme_sequence:
        order = cap(vector(.25*phonetic_ctc, parameters, retain=False), scale)
        phonetic = cap(words + order, scale)
    else:
        phonetic = words
    gradient = main + cap(energy,scale) + speech + phonetic
    if not torch.isfinite(gradient).all():
        raise ValueError('Non-finite actual native acoustic gradient')
    return cap(gradient * (1. if row['mode'] == 'same-voice' else 2.), 1.), {
        'mel': float(mel.detach()), 'speaker_cosine': float(cosine.detach()), 'phone_kl': float(phone.detach()),
        'phone_sequence_ctc': float(phonetic_ctc.detach()), 'source_phones': sequence.numel()}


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
    write_json(root/'ready.json', {'gpu': args.gpu, 'pid': os.getpid(), 'examples': len(schedule['examples'])})
    history = []
    for arm in ARMS:
        with torch.no_grad():
            for name, layer in adapters.items():
                layer.down.weight.copy_(frozen_weights[name+'.down'])
                layer.up.weight.copy_(frozen_weights[name+'.up'])
        torch.manual_seed(SEED)
        optimizer = torch.optim.AdamW(parameters, lr=contract['learning_rate'], weight_decay=.0001, foreach=False)
        for step, identifier in enumerate(schedule['examples'], 1):
            optimizer.zero_grad(set_to_none=True)
            direction, data = example_gradient(core, engine, by_id[identifier], target_by_id[identifier], anchors, speaker, phones, parameters, arm=='phone-sequence')
            offset = 0
            for parameter in parameters:
                size = parameter.numel()
                parameter.grad = direction[offset:offset+size].reshape_as(parameter).clone()
                offset += size
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            history.append({'arm': arm,'step':step,'id':identifier,**data})
            print(f'group {len(history)}/{2*len(schedule["examples"])} {arm} {step} CTC={data["phone_sequence_ctc"]:.4f}', flush=True)
        checkpoint_weights(adapters,root/f'{arm}.safetensors')
        del optimizer
    write_json(root/'waveform-gradients.json', {'scope': 'Matched actual frame-phone control and alignment-invariant original-source IPA phoneme sequence fitting. Independent actual frozen PCM evaluation separate.', 'history': history, 'peak_mib': torch.cuda.max_memory_reserved()/1024**2})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'run'))
    for name in ('root', 'fit', 'targets', 'model', 'audit', 'upstream', 'speaker-teacher', 'speaker-manifest', 'phones'):
        cli.add_argument('--'+name, type=Path)
    cli.add_argument('--examples',type=int,default=36)
    cli.add_argument('--gpu')
    cli.add_argument('--memory-mib', type=int)
    args = cli.parse_args()
    register(args) if args.mode == 'register' else run(args)
