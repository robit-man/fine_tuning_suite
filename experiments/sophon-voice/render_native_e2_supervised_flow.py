"""Render fixed native E2 flow checkpoints with genuine held codes and native Talker histories."""

from argparse import ArgumentParser
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file
import torch.nn.utils.parametrize as parametrize

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_e2_supervised_flow import merge
from fit_opening_codes import reserve_device
from probe_committed_native_codes import components
from probe_native_causal_decoder_batches import read_pcm
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav

SEED=20261217
PROMPT_CODES=50


def register(data, teacher, native, out):
    dataset=read_pinned(data/'summary.json',digest(data/'summary.json'))
    provider=read_pinned(teacher/'capture/summary.json',digest(teacher/'capture/summary.json'))
    stock=read_pinned(native/'capture/summary.json',digest(native/'capture/summary.json'))
    rows=[]
    for row in dataset['rows']:
        if row['partition']!='internal-calibration':continue
        if row['prompt']['codes']<PROMPT_CODES:
            raise ValueError('Matching held enrollment shorter than fixed native prompt length')
        rows.append({**row,'mode':'same-voice','group':row['kind']+'-same-voice'})
    for row in provider['rows']:
        if row['partition']=='internal-calibration' and row['status']=='captured':
            rows.append({'id':'default-'+row['id'],'partition':row['partition'],'mode':'default-code','group':'provider-default-voice',
                         'text':row['text'],'speaker':'default-native','family':row['family'],'style':row['requested_style'],
                         'source':row['file'],'source_sha256':row['pcm_sha256'],'samples':row['pcm_samples'],
                         'feature':row['feature_file'],'feature_sha256':row['feature_sha256']})
    for row in stock['rows']:
        if row['group']=='stock' and row['partition'] in ('fit','internal-calibration'):
            rows.append({**row,'id':'native-'+row['id'],'mode':'native-history','group':'native-default-voice','speaker':'default-native'})
    write_json(out/'registration.json',{'scope':'All 202 registered internal same-speaker clean mel/code targets, all 41 native-default provider-code internal endpoints, and all 37 previous actual native default Talker stock histories. Fixed base and epoch1/2 original E2 weight paths at two causal steps, 2 s native cross-text prompt for same-speaker controls, full baked native prompt for default voice. Distinct actual reference/control cohorts. No separate validation source opened.',
               'dataset_sha256':digest(data/'summary.json'),'teacher_capture_sha256':digest(teacher/'capture/summary.json'),
               'native_capture_sha256':digest(native/'capture/summary.json'),'prompt_codes':PROMPT_CODES,'rows':rows})


def render_condition(engine, core, conditioning):
    native=engine.Render(core,'en');native.pend=conditioning;native.u=1
    pieces=[];mels=[];batches=[]
    while (block:=native.take(True,1)) is not None:
        features,final=block
        mel,=engine.e2b_all(core.eb,[(native.v2,features)])
        mels.append(mel[0].detach().float().cpu())
        offset,done=native.after_mel(mel,final)
        waveform,=engine.EN._hift_batch(core.hift,[(native,offset,done)])
        pieces.append(native.after_wav(waveform,offset))
        batches.append([{'prefix_frames':native.mel_cum.shape[-1],'start_frame':offset,'final':done}])
    output=np.concatenate(pieces)
    if len(output)!=conditioning.shape[-1]*480 or not np.isfinite(output).all():
        raise ValueError('Native E2 adaptation changed the committed decoder sample clock')
    return (np.clip(output,-1,1)*32767).astype('<i2').tobytes(),torch.cat(mels,dim=1),batches


def capture(args):
    registration=read_pinned(args.root/'registration.json',digest(args.root/'registration.json'))
    summary=read_pinned(args.fit/'fit/summary.json',digest(args.fit/'fit/summary.json'))
    contract=read_pinned(args.fit/'fit/contract.json',summary['contract_sha256'])
    if contract['dataset_sha256']!=registration['dataset_sha256']:
        raise ValueError('Checkpoint and actual rendered calibration registration differ')
    audit=read_pinned(args.audit,contract['audit_sha256']);
    if _verified_sources(args.upstream,audit['source_revision'])!=audit['upstream_sources']:
        raise ValueError('Original E2 upstream changed')
    verify_speech_assets(args.model,audit);reserve_device(args.gpu,args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model),S220_NT='2',S220_HIFT_FOLD='1',S220_E2B_ALL='1',E2V2_KVC='1',E2V2_CFG='0',E2V2_OUT_GAIN='0.5',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    torch.manual_seed(SEED)
    sys.path.insert(0,str(args.upstream));sys.path.insert(0,str(args.upstream/'sophon_expressive'))
    import engine220 as engine
    from sophon_expressive.e2_model import load_all
    adapter,decoder,aff,hift,config=load_all('cuda')
    if config['soft_g']!=0:raise ValueError('Actual original hard speech-code path required')
    decoder.inference_cfg_rate=0.
    for module in hift.modules():
        if parametrize.is_parametrized(module,'weight'):parametrize.remove_parametrizations(module,'weight')
    checkpoint=None
    if args.arm!='base':
        epoch=int(args.arm.removeprefix('epoch-'))
        record=next(item for item in summary['checkpoints'] if item['epoch']==epoch)
        checkpoint=args.fit/'fit'/record['file']
        if digest(checkpoint)!=record['sha256']:raise ValueError('Shared E2 checkpoint changed')
        merge(decoder.estimator,checkpoint)
    prompt=load_file(str(args.model/'voices/chelsie.safetensors'),device='cuda')
    default_prompt=(prompt['prompt_mu.en'],prompt['prompt_mel.en']);default_speaker=prompt['spk.en'].float()
    core=SimpleNamespace(m2=adapter,dec=decoder,aff=aff,hift=hift,pool=[],
        prompts={lang:(prompt[f'prompt_mu.{lang}'],prompt[f'prompt_mel.{lang}']) for lang in ('zh','en','ja')},
        spk={lang:prompt[f'spk.{lang}'].float() for lang in ('zh','en','ja')})
    if not hasattr(engine._ES.Stream,'gen0'):engine._ES.Stream.gen0=engine._ES.Stream.gen
    engine.EN.E2Batch.BK=(1,2,4,8,16);core.eb=engine.EN.E2Batch(core)
    args.out.mkdir(mode=0o700);(args.out/'audio').mkdir(mode=0o700);(args.out/'features').mkdir(mode=0o700)
    write_json(args.out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'memory_mib':args.memory_mib})
    prompts={};rows=[]
    for row in registration['rows']:
        source=Path(row['source'])
        if digest(source)!=row['source_sha256']:raise ValueError('Original calibration waveform changed')
        core.prompts['en']=default_prompt;core.spk['en']=default_speaker
        if row['mode']=='same-voice':
            target=Path(row['target_file']);ref=Path(row['prompt']['file'])
            if digest(target)!=row['target_sha256'] or digest(ref)!=row['prompt']['sha256']:
                raise ValueError('Actual held target/prompt features changed')
            if row['prompt']['sha256'] not in prompts:
                data=load_file(ref,device='cuda')
                pm=adapter.pla(adapter.emb(data['codes'][...,:PROMPT_CODES].long())).repeat_interleave(2,dim=1).transpose(1,2).float().contiguous()
                prompts[row['prompt']['sha256']]=((pm,data['mel'][...,:PROMPT_CODES*2].float().contiguous()),data['embedding'].float())
            core.prompts['en'],core.spk['en']=prompts[row['prompt']['sha256']]
            codes=load_file(target,device='cuda')['codes'].long()
            condition=adapter.pla(adapter.emb(codes)).repeat_interleave(2,dim=1).transpose(1,2).float()
        elif row['mode']=='default-code':
            path=Path(row['feature'])
            if digest(path)!=row['feature_sha256']:raise ValueError('Actual held native speech-code teacher features changed')
            codes=load_file(path,device='cuda')['speech_token'].long()
            condition=adapter.pla(adapter.emb(codes)).repeat_interleave(2,dim=1).transpose(1,2).float()
        else:
            path=Path(row['frames'])
            if digest(path)!=row['frames_sha256']:raise ValueError('Original native Talker frame record changed')
            frames=load_file(path,device='cuda')['frames']
            codes,condition,_=components(engine,core,frames,row['adapter_plans'])
        torch.cuda.synchronize();start=perf_counter()
        pcm,mel,batches=render_condition(engine,core,condition)
        torch.cuda.synchronize();elapsed=perf_counter()-start
        exact=args.arm=='base' and row['mode']!='same-voice' and pcm==read_pcm(source)
        dest=source if exact else args.out/'audio'/f'{row["id"]}.wav'
        if not exact:_wav(dest,pcm)
        feat=args.out/'features'/f'{row["id"]}.safetensors'
        save_file({'mel':mel.contiguous(),'codes':codes.cpu().contiguous()},str(feat))
        rows.append({**row,'arm':args.arm,'file':str(dest),'sha256':digest(dest),'samples':len(pcm)//2,'mel_file':str(feat),'mel_sha256':digest(feat),
                     'vocoder_batches':batches,'original_source_pcm_exact':exact,'render_s':elapsed})
        print(f'render {len(rows)}/{len(registration["rows"])} {row["group"]} {row["id"]}',flush=True)
    write_json(args.out/'summary.json',{'scope':'Actual original native committed speech codes or fixed original Talker conditioning replay on exactly one frozen E2 weight arm, with original causal PCM clock and HiFT. Same-speaker held source reconstruction and native-default speech separate.',
               'registration_sha256':digest(args.root/'registration.json'),'checkpoint_sha256':digest(checkpoint) if checkpoint else None,'arm':args.arm,'rows':rows})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','capture'));cli.add_argument('--out',required=True,type=Path)
    for name in ('root','fit','data','teacher','native','model','audit','upstream'):cli.add_argument('--'+name,type=Path)
    cli.add_argument('--arm',choices=('base','epoch-1','epoch-2'));cli.add_argument('--gpu');cli.add_argument('--memory-mib',type=int)
    args=cli.parse_args()
    if args.mode=='register':register(args.data,args.teacher,args.native,args.out)
    else:
        with torch.inference_mode():capture(args)
