"""Compare actual acoustic optimizer directions with and without backpropagation through phase."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_native_waveform_projection import native_mels
from fit_native_e2_acoustic_retention import prepare_case, identity
from fit_native_e2_supervised_flow import install, load_original
from native_hift_replay import pcm16_bytes
from native_hift_source import prepare_native_source, render_native_source
from native_phone_supervision import phone_teacher, posterior, retention_kl


def load(path):
    return read_pinned(path,digest(path))


def register(fit,midpoint,out):
    registration=load(fit/'registration.json')
    selection=load(midpoint/'qualification-contract.json')
    contract=read_pinned(fit/'fit/contract.json',selection['fit_contract_sha256'])
    checkpoint=fit/'fit'/selection['checkpoint_file']
    if selection['update']!=400 or contract['registration_sha256']!=digest(fit/'registration.json'):
        raise ValueError('Expected the prospectively frozen actual acoustic midpoint')
    groups=defaultdict(list)
    for row in registration['rows']:
        if row['partition']=='fit':
            groups[row['kind']].append(row)
    # Sample the actual fitting distribution before inspecting gradients.
    # Select different actors/styles where possible, using source digest order.
    rows=[]
    for kind,values in sorted(groups.items()):
        ordered=sorted(values,key=lambda row:sha256(row['source_sha256'].encode()).digest())
        used=set();limit=2 if kind.startswith('default-') else 3
        for row in ordered:
            key=(row['speaker'],row.get('style',row.get('family',row['id'])))
            if key in used:
                continue
            rows.append(row);used.add(key)
            if len(used)==limit:
                break
    out.mkdir(exist_ok=True)
    write_json(out/'registration.json',{'scope':'Fixed fitting-only waveform gradient attribution at actual shared E2 midpoint update 400. Compare identical actual PCM with full source phase derivative and with same forward phase carried by value. No new checkpoint optimizer update.',
        'fit_registration_sha256':digest(fit/'registration.json'),'fit_contract_sha256':digest(fit/'fit/contract.json'),
        'checkpoint':str(checkpoint),'checkpoint_sha256':digest(checkpoint),'rows':rows})


def vector(loss,parameters,retain=True):
    results=torch.autograd.grad(loss,parameters,retain_graph=retain,allow_unused=True)
    return torch.cat([(torch.zeros_like(param) if grad is None else grad).reshape(-1).detach()
                      for param,grad in zip(parameters,results,strict=True)])


def norm(v):
    return float(torch.linalg.vector_norm(v))


def similarity(a,b):
    return float(F.cosine_similarity(a,b,dim=0)) if norm(a)>0 and norm(b)>0 else None


def run(args):
    from speechbrain.inference.classifiers import EncoderClassifier
    registration=load(args.root/'registration.json')
    checkpoint_path=Path(registration['checkpoint'])
    if digest(checkpoint_path)!=registration['checkpoint_sha256']:
        raise ValueError('Frozen actual optimization midpoint changed')
    args.out.mkdir(mode=0o700)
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
    if not hasattr(engine._ES.Stream,'gen0'):
        engine._ES.Stream.gen0=engine._ES.Stream.gen
    engine.EN.E2Batch.BK=(1,2,4,8,16)
    core.eb=engine.EN.E2Batch(core)
    manifest=load(args.speaker_manifest)
    for name,pin in manifest['files'].items():
        if digest(args.speaker_teacher/name)!=pin:
            raise ValueError('Frozen ECAPA training speaker teacher changed')
    speaker=EncoderClassifier.from_hparams(source=str(args.speaker_teacher),savedir=str(args.out/'speaker'),
        overrides={'pretrained_path':str(args.speaker_teacher)},run_opts={'device':'cuda'}).eval().requires_grad_(False)
    phones=phone_teacher(args.phones,load(args.phones)).cuda().eval().requires_grad_(False)
    anchors={'default':(core.prompts['en'],core.spk['en'])}
    adapters=install(decoder.estimator)
    factors=load_file(checkpoint_path,device='cuda')
    with torch.no_grad():
        for name,module in adapters.items():
            module.down.weight.copy_(factors[name+'.down'])
            module.up.weight.copy_(factors[name+'.up'])
    parameters=[p for unit in adapters.values() for p in (unit.down.weight,unit.up.weight)]
    write_json(args.out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'cases':len(registration['rows'])})
    rows=[]
    for row in registration['rows']:
        if row['partition']!='fit':
            raise ValueError('Gradient attribution cannot use a held example')
        with torch.no_grad():
            item=prepare_case(row,core,engine,anchors,speaker,phones)
        core.prompts['en'],core.spk['en']=item['prompt'],item['spk']
        mel=native_mels(engine,core,'en',item['mu'],gradient=True)
        mel_loss=F.mse_loss(mel,item['gold'])+.5*F.l1_loss(torch.diff(mel,dim=-1),torch.diff(item['gold'],dim=-1))
        mel_grad=vector(mel_loss,parameters)
        same_pcm=None;routes={}
        for route in ('full-phase-gradient','fixed-phase-gradient'):
            pitch_ref=mel.detach() if route=='fixed-phase-gradient' else None
            audio=render_native_source(hift,mel,item['windows'],recompute=True,pitch_reference=pitch_ref)
            pcm=pcm16_bytes(audio)
            if same_pcm is not None and pcm!=same_pcm:
                raise ValueError('Detaching the pitch derivative changed the actual forward waveform')
            same_pcm=pcm
            embedding=checkpoint(identity,speaker,audio,use_reentrant=False)
            phone=checkpoint(posterior,phones,audio,use_reentrant=False)
            cosine=embedding@item['identity']
            phone_kl=retention_kl(phone,item['phones'])
            wave_loss=6.*(1.-cosine)+.25*phone_kl
            wave_grad=vector(wave_loss,parameters,retain=True)
            also=mel_grad+wave_grad
            if not torch.isfinite(also).all():
                raise ValueError('Non-finite actual waveform gradient')
            routes[route]={'pcm_sha256':sha256(pcm).hexdigest(),'speaker_cosine':float(cosine.detach()),
                'phone_kl':float(phone_kl.detach()),'weighted_waveform_gradient_norm':norm(wave_grad),
                'combined_gradient_norm':norm(also),'waveform_mel_gradient_cosine':similarity(wave_grad,mel_grad),
                'waveform_fraction':norm(wave_grad)/max(norm(mel_grad),1e-12)}
            del audio,phone,embedding,cosine,phone_kl,wave_loss,wave_grad,also
        result={'id':row['id'],'kind':row['kind'],'style':row.get('style','native-history'),'mel_objective':float(mel_loss.detach()),
                'mel_gradient_norm':norm(mel_grad),'same_forward_pcm':True,'routes':routes}
        rows.append(result)
        print(f'gradient {len(rows)}/{len(registration["rows"])} {row["kind"]} full {routes["full-phase-gradient"]["weighted_waveform_gradient_norm"]:.3f} fixed {routes["fixed-phase-gradient"]["weighted_waveform_gradient_norm"]:.3f}',flush=True)
        del item,mel,mel_loss,mel_grad
    write_json(args.out/'summary.json',{'scope':'Actual fitting-only native E2 and HiFT waveform derivative attribution. Identical forward original-level candidate PCM in both source-gradient variants; no optimizer update. Independent PCM and speaker acceptance remain unchanged.',
        'registration_sha256':digest(args.root/'registration.json'),'rows':rows,
        'peak_mib':torch.cuda.max_memory_reserved()/1024**2})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','run'))
    for name in ('fit','midpoint','root','out','model','audit','upstream','speaker-teacher','speaker-manifest','phones'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--gpu');cli.add_argument('--memory-mib',type=int)
    args=cli.parse_args()
    register(args.fit,args.midpoint,args.out) if args.mode=='register' else run(args)
