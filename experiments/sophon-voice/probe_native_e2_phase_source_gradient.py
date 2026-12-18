"""Compare actual local coherent phase updates through E2 pitch and native HiFT."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import median
import os

import numpy as np
import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from compare_provider_packet_phase import BANDS
from fit_e2_native_waveform_projection import native_mels
from fit_native_e2_acoustic_retention import identity
from fit_native_e2_packet_phase_retention import core_for, make_item, save_audio
from fit_native_e2_supervised_flow import SEED, install
from native_hift_replay import pcm16_bytes
from native_hift_source import render_native_source
from native_phone_supervision import posterior, retention_kl
from probe_native_e2_waveform_gradients import vector
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.native_packet_phase_loss import packet_phase_vector


ROUTES=('e2-fixed-pitch','e2-own-pitch','hift-output')


def register(args):
    prior=args.source_fit
    verify_manifest(prior/'evidence.sha256')
    previous=read_pinned(prior/'fit.json',digest(prior/'fit.json'))
    original=read_pinned(prior/'registration.json',previous['plan_sha256'])
    audit=read_pinned(args.coherent_audit,args.coherent_audit_sha256)
    if audit['registration_sha256']!=previous['plan_sha256'] or audit['fit_evidence_sha256']!=digest(prior/'evidence.sha256'):
        raise ValueError('Measured common phase target describes a different actual native source fit')
    rows=[row for row in original['rows'] if row['kind']=='provider']
    if len(rows)!=len(original['groups']) or len({row['style'] for row in rows})!=len(rows) or any(row['partition']!='fit' for row in rows):
        raise ValueError('Expected every prospectively registered original provider style and neutral source')
    by_id={row['id']:row for row in audit['rows']}
    for row in rows:
        if row['source_sha256']!=by_id[row['id']]['source_sha256'] or digest(prior/'before'/f'{row["id"]}.wav')!=by_id[row['id']]['approved_pcm_sha256']:
            raise ValueError('Original coherent phase provider PCM changed')
    args.out.mkdir(mode=0o700,exist_ok=True)
    write_json(args.out/'registration.json',{'scope':'Prospective local acoustic gradient intervention, one provider fitting source for every original canonical style and neutral. Compare zero-initialized E2 LoRA with pitch derivative detached or active, plus direct native HiFT final convolution. Exact same forward approved waveform, identical one-step optimizer settings; restore weights after each case/route. No held source or releasable checkpoint.',
        'source_fit':str(prior),'source_fit_evidence_sha256':digest(prior/'evidence.sha256'),
        'source_registration_sha256':previous['plan_sha256'],'gain_targets_sha256':original['gain_targets_sha256'],
        'coherent_audit':str(args.coherent_audit),'coherent_audit_sha256':args.coherent_audit_sha256,
        'routes':list(ROUTES),'learning_rate':args.learning_rate,'rows':rows})
    print({'sources':len(rows),'interventions':len(rows)*len(ROUTES),'styles':sorted(row['style'] for row in rows)},flush=True)


def render_route(core,engine,item,route,gradient):
    torch.manual_seed(int(item['row']['source_sha256'][:8],16))
    core.prompts['en'],core.spk['en']=item['prompt'],item['spk']
    if route=='hift-output' and gradient:
        with torch.no_grad():
            mel=native_mels(engine,core,'en',item['mu'],gradient=False)
    else:
        mel=native_mels(engine,core,'en',item['mu'],gradient=gradient)
    pitch=None if route=='e2-own-pitch' else mel.detach()
    audio=render_native_source(core.hift,mel,item['windows'],recompute=gradient,pitch_reference=pitch)
    if audio.numel()!=item['mu'].shape[-1]*480:
        raise ValueError('Actual native gradient comparison changed the output clock')
    return audio


def phase(audio):
    result={}
    for name,limits in BANDS.items():
        value=packet_phase_vector(audio,limits)
        if value is not None:
            result[name]=value
    return result


def objective(vectors,target):
    return torch.stack([F.smooth_l1_loss(vectors[name],value) for name,value in target.items()]).mean()


def serial_vectors(values):
    return {name:value.detach().cpu().tolist() for name,value in values.items()}


def summarize(rows):
    summary={}
    for route in ROUTES:
        subset=[row['routes'][route] for row in rows]
        values={'cases':len(subset),'target_loss_improved':sum(row['after_loss']<row['before_loss'] for row in subset),
            'median_before_loss':median(row['before_loss'] for row in subset),'median_after_loss':median(row['after_loss'] for row in subset),
            'median_gradient_norm':median(row['gradient_norm'] for row in subset),'max_gradient_norm':max(row['gradient_norm'] for row in subset),
            'stock_speaker_ge_98':sum(row['speaker_cosine']>=.98 for row in subset),'median_stock_phone_kl':median(row['stock_phone'] for row in subset),'bands':{}}
        for name in BANDS:
            before=[];after=[]
            for row in subset:
                if name in row['source_phase']:
                    before.append(np.subtract(row['before_phase'][name],row['source_phase'][name]));after.append(np.subtract(row['after_phase'][name],row['source_phase'][name]))
            if before:
                values['bands'][name]={'cases':len(before),'coherent_residual_before_db':float(2*np.linalg.norm(np.mean(before,axis=0))),
                    'coherent_residual_after_db':float(2*np.linalg.norm(np.mean(after,axis=0)))}
        summary[route]=values
    return summary


def run(args):
    plan=read_pinned(args.root/'registration.json',args.plan_sha256)
    prior=Path(plan['source_fit']);verify_manifest(prior/'evidence.sha256')
    if digest(prior/'evidence.sha256')!=plan['source_fit_evidence_sha256'] or args.learning_rate!=plan['learning_rate']:
        raise ValueError('Source or matched optimizer settings changed')
    audit=read_pinned(Path(plan['coherent_audit']),plan['coherent_audit_sha256'])
    target_summary=read_pinned(args.targets,plan['gain_targets_sha256'])
    targets={row['id']:row for row in target_summary['rows']}
    core,engine,speaker,phones,anchors=core_for(args)
    residuals={name:torch.tensor(value['mean_approved_minus_source_db'],device='cuda') for name,value in audit['prospective_differentiable_residual'].items()}
    torch.manual_seed(SEED)
    adapters=install(core.dec.estimator)
    e2_parameters=[p for module in adapters.values() for p in (module.down.weight,module.up.weight)]
    # The native causal waveform decoder's existing spectral projection. No
    # additional waveform filter or position-dependent correction is applied.
    hift_parameters=list(core.hift.conv_post.parameters())
    originals={route:[p.detach().clone() for p in params] for route,params in (('e2',e2_parameters),('hift',hift_parameters))}
    (args.root/'pcm').mkdir()
    write_json(args.root/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'cases':len(plan['rows']),'routes':list(ROUTES),'hift_parameters':sum(p.numel() for p in hift_parameters)})
    results=[]
    for row in plan['rows']:
        item=make_item(row,targets[row['id']],core,engine,anchors,speaker,phones)
        key=row['id'];base_path=args.root/'pcm'/f'{key}-base.wav'
        with torch.no_grad():
            base=render_route(core,engine,item,'e2-fixed-pitch',False)
            base_pin=save_audio(base_path,base)
            if base_pin!=digest(prior/'before'/f'{key}.wav'):
                raise ValueError(f'Native zero projection did not reproduce approved PCM {key}')
            base_phase=phase(base);source_phase=phase(item['source_wave'])
            target={name:base_phase[name]-residuals[name] for name in base_phase if name in source_phase}
            if not target:
                raise ValueError('Original phase target lacks registered waveform support')
            reference_identity=identity(speaker,base);reference_phone=posterior(phones,base)
        routes={}
        for route in ROUTES:
            params=hift_parameters if route=='hift-output' else e2_parameters
            arm='hift' if route=='hift-output' else 'e2'
            for group in (e2_parameters,hift_parameters):
                for parameter in group:parameter.requires_grad_(group is params)
            # Fresh optimizer state and identical initialized parameters for all
            # three local interventions, independent of previous cases.
            optim=torch.optim.AdamW(params,lr=plan['learning_rate'],weight_decay=0.,foreach=False)
            audio=render_route(core,engine,item,route,True)
            if pcm16_bytes(audio)!=pcm16_bytes(base):
                raise ValueError(f'Gradient route changed approved PCM before update: {key} {route}')
            loss=objective(phase(audio),target)
            grad=vector(loss,params,retain=False)
            if not torch.isfinite(grad).all():
                raise ValueError(f'Nonfinite actual {route} phase derivative')
            offset=0
            for parameter in params:
                size=parameter.numel();parameter.grad=grad[offset:offset+size].reshape_as(parameter).clone();offset+=size
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optim.step()
            with torch.no_grad():
                changed=render_route(core,engine,item,route,False);after=phase(changed)
                pin=save_audio(args.root/'pcm'/f'{key}-{route}.wav',changed)
                routes[route]={'before_pcm_sha256':base_pin,'after_pcm_sha256':pin,'before_loss':float(loss.detach()),'after_loss':float(objective(after,target)),
                    'gradient_norm':float(torch.linalg.vector_norm(grad)),
                    'parameter_update_norm':float(torch.stack([(p-initial).square().sum() for p,initial in zip(params,originals[arm],strict=True)]).sum().sqrt()),
                    'speaker_cosine':float(identity(speaker,changed)@reference_identity),
                    'stock_phone':float(retention_kl(posterior(phones,changed),reference_phone)),
                    'before_phase':serial_vectors(base_phase),'after_phase':serial_vectors(after),'source_phase':serial_vectors(source_phase)}
                for parameter,initial in zip(params,originals[arm],strict=True):parameter.copy_(initial)
            optim.zero_grad(set_to_none=True)
            for parameter in hift_parameters:parameter.requires_grad_(False)
            for parameter in e2_parameters:parameter.requires_grad_(True)
            print(f'route {key} {route} {routes[route]["before_loss"]:.6f} -> {routes[route]["after_loss"]:.6f}',flush=True)
        results.append({'id':key,'style':row['style'],'source_sha256':row['source_sha256'],'base_pcm_sha256':base_pin,'routes':routes})
        print(f'case {len(results)}/{len(plan["rows"])} {key}',flush=True)
    write_json(args.root/'result.json',{'scope':'Actual local one-step native waveform phase interventions. Matched original forward PCM and source/clock, identical optimizer settings; every parameter state restored after each measured route. Fitting-only sensitivity, no shared model or held qualification.',
        'registration_sha256':args.plan_sha256,'summary':summarize(results),'rows':results})
    print(summarize(results),flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','run'))
    for name in ('source-fit','coherent-audit','out','root','targets','model','audit','upstream','speaker-teacher','speaker-manifest','phones'):
        cli.add_argument('--'+name,type=Path)
    for name in ('coherent-audit-sha256','plan-sha256','gpu'):
        cli.add_argument('--'+name)
    cli.add_argument('--memory-mib',type=int);cli.add_argument('--learning-rate',type=float,default=5e-5)
    args=cli.parse_args()
    register(args) if args.mode=='register' else run(args)
