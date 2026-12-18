"""Train native E2 on actual source waveform phase while retaining approved speech."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
from types import SimpleNamespace
import wave

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_native_waveform_projection import native_mels
from fit_native_e2_acoustic_retention import checkpoint_weights, exact_clock, identity, prepare_case
from fit_native_e2_local_phone_pilot import project_objectives
from fit_native_e2_projected_rehearsal_pilot import combine_gradients
from fit_native_e2_supervised_flow import SEED, install, load_original
from native_hift_replay import pcm16_bytes
from native_hift_source import prepare_native_source, render_native_source
from native_phone_supervision import phone_teacher, posterior, retention_kl
from prepare_native_e2_gain_targets import level_loss, speech_packet_power
from probe_native_e2_gradient_conflicts import cap
from probe_native_e2_waveform_gradients import load, norm, vector
from training_suite.sophon_affect import STYLES
from training_suite.training.sophon_voice.native_packet_phase_loss import packet_phase_loss


def register(args):
    original=read_pinned(args.registration,args.registration_sha256)
    targets=read_pinned(args.targets,args.targets_sha256)
    if targets['registration_sha256']!=args.registration_sha256:
        raise ValueError('Existing native gain target archive and original fitting registration differ')
    admitted=[]
    for row in original['rows']:
        if row['partition']!='fit':
            continue
        samples=row.get('samples')
        if samples is None:
            source=Path(row['source'])
            if digest(source)!=row['source_sha256']:
                raise ValueError('Original rehearsal PCM changed')
            with wave.open(str(source),'rb') as stream:
                if (stream.getframerate(),stream.getnchannels(),stream.getsampwidth())!=(24000,1,2):
                    raise ValueError('Original rehearsal PCM clock changed')
                samples=stream.getnframes()
        if samples>=15360:
            admitted.append(row)
    target_by_id={row['id']:row for row in targets['rows']}
    chosen=set();voices=Counter()
    def choose(values):
        values=[row for row in values if row['id'] not in chosen]
        if not values:
            raise ValueError('Prospective phase supervision lacks source coverage')
        row=min(values,key=lambda item:(voices[item['speaker']],sha256((str(SEED)+item['source_sha256']).encode()).hexdigest()))
        chosen.add(row['id']);voices[row['speaker']]+=1
        target=target_by_id[row['id']]
        if any(row[key]!=target[key] for key in ('source_sha256','target_sha256','partition','mode')):
            raise ValueError('Original phase fitting source target changed')
        return row
    groups=[];rows=[]
    for index,style in enumerate((*STYLES,'neutral')):
        provider=[row for row in admitted if row['kind']=='provider' and row.get('style')==style]
        grade=.5 if index%2==0 else 1.
        controlled=[row for row in provider if row.get('requested_strength')==grade] or provider
        human=[row for row in admitted if row['kind']=='human']
        expressive=[row for row in admitted if row['kind']==('expressive-human-expresso' if index%2==0 else 'expressive-human')]
        native=[row for row in admitted if row['mode']==('native-history' if index%2==0 else 'default-code')]
        group=[choose(controlled),choose(human),choose(expressive),choose(native)]
        groups.append([row['id'] for row in group]);rows.extend(group)
    args.out.mkdir(mode=0o700,exist_ok=True)
    write_json(args.out/'registration.json',{'scope':'Prospective fitting-only approved E2 packet-phase pilot: every 18 learned provider style plus neutral, balanced actual narration and expressive human sources, alternating original native history and code rehearsal. Original approved waveform teacher regenerated before updates; registered source/target audio unchanged.',
        'source_registration_sha256':args.registration_sha256,'gain_targets_sha256':args.targets_sha256,
        'groups':groups,'rows':rows,'kind_counts':dict(Counter(row['kind'] for row in rows)),
        'provider_styles':dict(Counter(row['style'] for row in rows if row['kind']=='provider'))})
    print({'groups':len(groups),'examples':len(rows),'kind_counts':dict(Counter(row['kind'] for row in rows))},flush=True)


def core_for(args):
    from speechbrain.inference.classifiers import EncoderClassifier
    adapter,decoder,aff,hift,_=load_original(args)
    os.environ.update(S220_NT='2',E2V2_KVC='1',S220_E2B_ALL='1',E2V2_OUT_GAIN='0.5')
    import engine220 as engine
    for module in hift.modules():
        if parametrize.is_parametrized(module,'weight'):
            parametrize.remove_parametrizations(module,'weight')
    prepare_native_source(hift)
    voice=load_file(args.model/'voices/chelsie.safetensors',device='cuda')
    core=SimpleNamespace(m2=adapter,dec=decoder,aff=aff,hift=hift,pool=[],
                        prompts={key:(voice[f'prompt_mu.{key}'],voice[f'prompt_mel.{key}']) for key in ('en','zh','ja')},
                        spk={key:voice[f'spk.{key}'].float() for key in ('en','zh','ja')})
    if not hasattr(engine._ES.Stream,'gen0'):engine._ES.Stream.gen0=engine._ES.Stream.gen
    engine.EN.E2Batch.BK=(1,2,4,8,16)
    core.eb=engine.EN.E2Batch(core)
    for name,pin in load(args.speaker_manifest)['files'].items():
        if digest(args.speaker_teacher/name)!=pin:
            raise ValueError('Original native speaker teacher changed')
    speaker=EncoderClassifier.from_hparams(source=str(args.speaker_teacher),savedir=str(args.out/'speaker'),
        overrides={'pretrained_path':str(args.speaker_teacher)},run_opts={'device':'cuda'}).eval().requires_grad_(False)
    phones=phone_teacher(args.phones,load(args.phones)).cuda().eval().requires_grad_(False)
    return core,engine,speaker,phones,{'default':(core.prompts['en'],core.spk['en'])}


def render(core,engine,item,gradient):
    torch.manual_seed(int(item['row']['source_sha256'][:8],16))
    core.prompts['en'],core.spk['en']=item['prompt'],item['spk']
    mel=native_mels(engine,core,'en',item['mu'],gradient=gradient)
    audio=render_native_source(core.hift,mel,item['windows'],recompute=gradient,pitch_reference=mel.detach())
    if audio.numel()!=item['mu'].shape[-1]*480:
        raise ValueError('Actual native phase fitting sample clock changed')
    return mel,audio


def make_item(row,target,core,engine,anchors,speaker,phones):
    with torch.no_grad():
        item=prepare_case(row,core,engine,anchors,speaker,phones)
        data=load_file(Path(target['feature_file']),device='cuda')
        if digest(Path(target['feature_file']))!=target['feature_sha256']:
            raise ValueError('Gain-aware native target changed')
        item['gold']=data.get('gain_aware_mel',item['gold']).reshape_as(item['gold'])
        item['power']=data['speech_packet_power'].float()
        original=torch.from_numpy(pcm16(Path(row['source']),row['source_sha256']).copy()).float().cuda()
        item['source_wave']=exact_clock(original,item['mu'].shape[-1]*480)
    return item


def save_audio(path,audio):
    pcm=pcm16_bytes(audio)
    with wave.open(str(path),'wb') as stream:
        stream.setnchannels(1);stream.setsampwidth(2);stream.setframerate(24000);stream.writeframes(pcm)
    return digest(path)


def losses(core,engine,item,stock,speaker,phones,gradient):
    mel,audio=render(core,engine,item,gradient)
    if gradient:
        embedding=checkpoint(identity,speaker,audio,use_reentrant=False)
        phone=checkpoint(posterior,phones,audio,use_reentrant=False)
    else:
        embedding=identity(speaker,audio)
        phone=posterior(phones,audio)
    source=item['row']['mode']=='same-voice'
    gold=item['gold'] if source else stock['mel']
    target_power=item['power'] if source else stock['power']
    mel_loss=F.mse_loss(mel,gold)
    transition=F.l1_loss(torch.diff(mel,dim=-1),torch.diff(gold,dim=-1))
    level=level_loss(audio,target_power)
    stock_identity=embedding@stock['identity']
    if source:
        source_identity=embedding@item['identity']
        source_phone=retention_kl(phone,item['phones'])
        agreed=stock['phones'].argmax(-1)==item['phones'].argmax(-1)
        stock_phone=retention_kl(phone[agreed],stock['phones'][agreed]) if agreed.any() else phone.sum()*0.
        phase=packet_phase_loss(audio,item['source_wave'])
    else:
        source_identity=stock_identity
        source_phone=retention_kl(phone,stock['phones'])
        stock_phone=source_phone
        phase=audio.sum()*0.
    values={'mel':mel_loss,'transition':transition,'level':level,'source_identity':source_identity,
            'stock_identity':stock_identity,'source_phone':source_phone,'stock_phone':stock_phone,'phase':phase}
    return values,audio


def gradient(values,parameters,source):
    main=vector(values['mel']+.5*values['transition'],parameters)
    scale=norm(main)
    energy=cap(vector(2.*values['level'],parameters),scale)
    speaker=cap(vector(3.*(2.-values['source_identity']-values['stock_identity']),parameters),scale)
    words=cap(vector(.125*(values['source_phone']+values['stock_phone']),parameters,retain=source),scale)
    pieces=[main,energy,speaker,words]
    if source:
        pieces.append(cap(vector(values['phase'],parameters,retain=False),scale))
    return project_objectives(pieces)


def fit(args):
    report=read_pinned(args.out/'registration.json',args.plan_sha256)
    target_summary=read_pinned(args.targets,report['gain_targets_sha256'])
    if target_summary['registration_sha256']!=report['source_registration_sha256']:
        raise ValueError('Original gain target source registration changed')
    target_by_id={row['id']:row for row in target_summary['rows']}
    core,engine,speaker,phones,anchors=core_for(args)
    write_json(args.out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'groups':len(report['groups']),'stage':'original_models_resident'})
    items={};stock={}
    (args.out/'before').mkdir()
    (args.out/'after').mkdir()
    for index,row in enumerate(report['rows'],1):
        if row['partition']!='fit':
            raise ValueError('Held source entered phase fitting')
        item=make_item(row,target_by_id[row['id']],core,engine,anchors,speaker,phones)
        with torch.no_grad():
            mel,audio=render(core,engine,item,False)
            stock[row['id']]={'mel':mel.detach(),'identity':identity(speaker,audio),'phones':posterior(phones,audio),
                              'power':speech_packet_power(audio).detach(),'pcm_sha256':save_audio(args.out/'before'/f'{row["id"]}.wav',audio)}
        items[row['id']]=item
        print(f'prepare {index}/{len(report["rows"])} {row["id"]}',flush=True)
    adapters=install(core.dec.estimator)
    parameters=[p for layer in adapters.values() for p in (layer.down.weight,layer.up.weight)]
    first=report['rows'][0]['id']
    with torch.no_grad():
        mel,audio=render(core,engine,items[first],False)
        zero_exact=torch.equal(mel,stock[first]['mel']) and sha256(pcm16_bytes(audio)).hexdigest()==sha256(wave_payload(args.out/'before'/f'{first}.wav')).hexdigest()
    if not zero_exact:
        raise ValueError('Zero native phase adapter failed exact original PCM/mel replay')
    write_json(args.out/'zero-check.json',{'gpu':args.gpu,'id':first,'zero_exact':zero_exact})
    before=[];after=[]
    with torch.no_grad():
        for row in report['rows']:
            key=row['id'];values,_=losses(core,engine,items[key],stock[key],speaker,phones,False)
            before.append({'id':key,**{name:float(value) for name,value in values.items()}})
    torch.manual_seed(SEED)
    optimizer=torch.optim.AdamW(parameters,lr=args.learning_rate,weight_decay=.0001,foreach=False)
    history=[]
    for index,group in enumerate(report['groups'],1):
        data=[]
        for key in group:
            item=items[key]
            values,_=losses(core,engine,item,stock[key],speaker,phones,True)
            direction,conflicts=gradient(values,parameters,item['row']['mode']=='same-voice')
            data.append((direction,{'id':key,'conflicts':conflicts,**{name:float(value.detach()) for name,value in values.items()}}))
        direction,dot=combine_gradients([item[0] for item in data[:3]],data[3][0],True)
        optimizer.zero_grad(set_to_none=True);offset=0
        for parameter in parameters:
            size=parameter.numel();parameter.grad=direction[offset:offset+size].reshape_as(parameter).clone();offset+=size
        torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        optimizer.step()
        history.append({'group':index,'source_rehearsal_dot':dot,'rows':[row[1] for row in data]})
        print(f'group {index}/{len(report["groups"])} phase_objective={sum(row[1]["phase"] for row in data[:3])/3:.6f}',flush=True)
    with torch.no_grad():
        for index,row in enumerate(report['rows'],1):
            key=row['id'];values,audio=losses(core,engine,items[key],stock[key],speaker,phones,False)
            after.append({'id':key,'pcm_sha256':save_audio(args.out/'after'/f'{key}.wav',audio),
                          **{name:float(value) for name,value in values.items()}})
            print(f'evaluate {index}/{len(report["rows"])} {key}',flush=True)
    checkpoint_path=args.out/'phase-retention.safetensors'
    checkpoint_weights(adapters,checkpoint_path)
    write_json(args.out/'fit.json',{'scope':'Actual approved E2 original-native-source waveform phase matching with native decoder LoRA. Source waveform phase/level, original and source identity/phone, original mel, protected native rehearsal and projected per-objective gradients. Actual fitting PCM receipts, independent held qualification separate.',
        'plan_sha256':args.plan_sha256,'audit_sha256':digest(args.audit),'checkpoint_sha256':digest(checkpoint_path),
        'zero_exact':zero_exact,'groups':len(report['groups']),'before':before,'after':after,'history':history})
    print({'groups':len(history),'zero_exact':zero_exact,'source_phase_before':sum(row['phase'] for row in before),
           'source_phase_after':sum(row['phase'] for row in after)},flush=True)


def wave_payload(path):
    with wave.open(str(path),'rb') as stream:return stream.readframes(stream.getnframes())


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('register','fit'))
    for name in ('registration','targets','out','model','audit','upstream','speaker-teacher','speaker-manifest','phones'):
        parser.add_argument('--'+name,type=Path,required=name in ('targets','out'))
    for name in ('registration-sha256','targets-sha256','plan-sha256','gpu'):
        parser.add_argument('--'+name)
    parser.add_argument('--memory-mib',type=int)
    parser.add_argument('--learning-rate',type=float,default=5e-5)
    args=parser.parse_args()
    {'register':register,'fit':fit}[args.mode](args)
