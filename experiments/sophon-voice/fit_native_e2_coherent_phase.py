"""Fit the measured common native packet phase while retaining approved speech."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from audit_opening_breath import digest, read_pinned, write_json
from compare_provider_packet_phase import BANDS
from fit_native_e2_acoustic_retention import checkpoint_weights, identity
from fit_native_e2_packet_phase_retention import core_for, make_item, render, save_audio, wave_payload
from fit_native_e2_projected_rehearsal_pilot import combine_gradients
from fit_native_e2_supervised_flow import SEED, install
from native_hift_replay import pcm16_bytes
from native_phone_supervision import posterior, retention_kl
from prepare_native_e2_gain_targets import level_loss, speech_packet_power
from probe_native_e2_waveform_gradients import vector
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.native_packet_phase_loss import packet_phase_vector


def losses(core,engine,item,stock,speaker,phones,gradient):
    mel,audio=render(core,engine,item,gradient)
    if gradient:
        embedding=checkpoint(identity,speaker,audio,use_reentrant=False)
        phone=checkpoint(posterior,phones,audio,use_reentrant=False)
    else:
        embedding=identity(speaker,audio);phone=posterior(phones,audio)
    stock_identity=embedding@stock['identity']
    stock_phone=retention_kl(phone,stock['phones'])
    mel_error=F.mse_loss(mel,stock['mel'])
    transition=F.l1_loss(torch.diff(mel,dim=-1),torch.diff(stock['mel'],dim=-1))
    level=level_loss(audio,stock['power'])
    guard=mel_error+.5*transition+2.*level+3.*(1.-stock_identity)+.125*stock_phone
    phase_terms=[];phase_values={}
    for name,limits in BANDS.items():
        if name not in stock['phase_target']:
            continue
        phase=packet_phase_vector(audio,limits)
        if phase is None:
            raise ValueError('Registered actual native phase vector lost support')
        phase_terms.append(F.smooth_l1_loss(phase,stock['phase_target'][name]))
        phase_values[name]=phase
    primary=torch.stack(phase_terms).mean() if phase_terms else audio.sum()*0.
    metrics={'stock_mel':mel_error,'stock_transition':transition,'stock_level':level,'stock_identity':stock_identity,
        'stock_phone':stock_phone,'source_identity':embedding@item['identity'],'source_phone':retention_kl(phone,item['phones']),
        'coherent_target_loss':primary,'guard':guard}
    return primary,guard,metrics,phase_values,audio


def direction(primary,guard,parameters,source):
    if not source:
        return vector(guard,parameters,retain=False),0.
    phase=vector(primary,parameters)
    protected=vector(guard,parameters,retain=False)
    dot=phase@protected;norm=protected.square().sum()
    if dot<0 and norm>0:
        phase=phase-dot/norm*protected
    if norm>0:
        scale=torch.linalg.vector_norm(phase)/norm.sqrt()
        phase=phase+.25*protected*scale.clamp(max=1.)
    return phase,float(dot)


def result_values(key,metrics,vectors,stock):
    return {'id':key,**{name:float(value.detach()) for name,value in metrics.items()},
        'phase_vectors':{name:value.detach().tolist() for name,value in vectors.items()},
        'source_phase_vectors':{name:value.tolist() for name,value in stock['source_phase'].items()}}


def summary(rows):
    result={'cases':len(rows),'stock_identity_ge_98':sum(row['stock_identity']>=.98 for row in rows),
        'mean_stock_identity':float(np.mean([row['stock_identity'] for row in rows])),
        'mean_stock_phone':float(np.mean([row['stock_phone'] for row in rows])),
        'mean_stock_mel':float(np.mean([row['stock_mel'] for row in rows])),'bands':{}}
    source=[row for row in rows if row['phase_vectors']]
    for band in BANDS:
        residual=[np.subtract(row['phase_vectors'][band],row['source_phase_vectors'][band]) for row in source if band in row['phase_vectors']]
        if residual:
            residual=np.array(residual)
            result['bands'][band]={'cases':len(residual),'coherent_residual_amplitude_db':float(2*np.linalg.norm(residual.mean(axis=0))),
                'median_individual_residual_db':float(np.median(np.linalg.norm(residual,axis=1)))}
    return result


def fit(args):
    original=args.source_fit
    verify_manifest(original/'evidence.sha256')
    registration=read_pinned(args.out/'registration.json',args.plan_sha256)
    previous=read_pinned(original/'fit.json',digest(original/'fit.json'))
    audit=read_pinned(args.coherent_audit,args.coherent_audit_sha256)
    if (registration!=read_pinned(original/'registration.json',previous['plan_sha256'])
            or previous['plan_sha256']!=args.plan_sha256 or audit['registration_sha256']!=args.plan_sha256
            or audit['fit_evidence_sha256']!=digest(original/'evidence.sha256') or previous['audit_sha256']!=digest(args.audit)):
        raise ValueError('Coherent phase fit must reuse the exact original approved fitting protocol')
    target_summary=read_pinned(args.targets,registration['gain_targets_sha256'])
    target_by_id={row['id']:row for row in target_summary['rows']}
    source_rows={row['id']:row for row in audit['rows']}
    core,engine,speaker,phones,anchors=core_for(args)
    residual={name:torch.tensor(value['mean_approved_minus_source_db'],device='cuda') for name,value in audit['prospective_differentiable_residual'].items()}
    write_json(args.out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'groups':len(registration['groups']),'stage':'original_models_resident'})
    (args.out/'before').mkdir();(args.out/'after').mkdir()
    items={};stock={}
    for index,row in enumerate(registration['rows'],1):
        key=row['id'];item=make_item(row,target_by_id[key],core,engine,anchors,speaker,phones)
        if row['partition']!='fit':
            raise ValueError('Held source entered pooled coherent phase fit')
        with torch.no_grad():
            mel,audio=render(core,engine,item,False)
            original_pin=save_audio(args.out/'before'/f'{key}.wav',audio)
            if original_pin!=digest(original/'before'/f'{key}.wav'):
                raise ValueError(f'Actual original approved PCM not reproduced: {key}')
            phase_targets={};reference={}
            if row['mode']=='same-voice':
                if source_rows[key]['approved_pcm_sha256']!=original_pin:
                    raise ValueError('Actual measured coherent source PCM changed')
                for name,limits in BANDS.items():
                    approved=packet_phase_vector(audio,limits);source=packet_phase_vector(item['source_wave'],limits)
                    if approved is not None and source is not None:
                        phase_targets[name]=approved-residual[name];reference[name]=source
            stock[key]={'mel':mel.detach(),'identity':identity(speaker,audio),'phones':posterior(phones,audio),'power':speech_packet_power(audio).detach(),
                'phase_target':phase_targets,'source_phase':reference,'pcm_sha256':original_pin}
        items[key]=item
        print(f'prepare {index}/{len(registration["rows"])} {key}',flush=True)
    adapters=install(core.dec.estimator)
    parameters=[p for module in adapters.values() for p in (module.down.weight,module.up.weight)]
    first=registration['rows'][0]['id']
    with torch.no_grad():
        mel,audio=render(core,engine,items[first],False)
        zero_exact=torch.equal(mel,stock[first]['mel']) and sha256(pcm16_bytes(audio)).hexdigest()==sha256(wave_payload(args.out/'before'/f'{first}.wav')).hexdigest()
    if not zero_exact:
        raise ValueError('Zero coherent phase adapter changed exact approved PCM')
    write_json(args.out/'zero-check.json',{'gpu':args.gpu,'id':first,'zero_exact':zero_exact})
    before=[];after=[]
    with torch.no_grad():
        for key in items:
            _,_,metrics,values,_=losses(core,engine,items[key],stock[key],speaker,phones,False)
            before.append(result_values(key,metrics,values,stock[key]))
    torch.manual_seed(SEED);optimizer=torch.optim.AdamW(parameters,lr=args.learning_rate,weight_decay=.0001,foreach=False)
    history=[]
    for index,group in enumerate(registration['groups'],1):
        directions=[];records=[]
        for key in group:
            item=items[key];primary,guard,metrics,values,_=losses(core,engine,item,stock[key],speaker,phones,True)
            gradient,dot=direction(primary,guard,parameters,item['row']['mode']=='same-voice')
            directions.append(gradient);records.append({**result_values(key,metrics,values,stock[key]),'guard_dot':dot})
        combined,rehearsal_dot=combine_gradients(directions[:3],directions[3],True)
        optimizer.zero_grad(set_to_none=True);offset=0
        for parameter in parameters:
            count=parameter.numel();parameter.grad=combined[offset:offset+count].reshape_as(parameter).clone();offset+=count
        torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);optimizer.step()
        history.append({'group':index,'source_rehearsal_dot':rehearsal_dot,'rows':records})
        print(f'group {index}/{len(registration["groups"])} coherent_target={sum(row["coherent_target_loss"] for row in records[:3])/3:.6f}',flush=True)
    with torch.no_grad():
        for index,key in enumerate(items,1):
            _,_,metrics,values,audio=losses(core,engine,items[key],stock[key],speaker,phones,False)
            pin=save_audio(args.out/'after'/f'{key}.wav',audio)
            after.append({**result_values(key,metrics,values,stock[key]),'pcm_sha256':pin})
            print(f'evaluate {index}/{len(items)} {key}',flush=True)
    path=args.out/'phase-retention.safetensors';checkpoint_weights(adapters,path)
    starting,final=summary(before),summary(after)
    gates={'coherent_residual_reduced_both':all(final['bands'][name]['coherent_residual_amplitude_db']<starting['bands'][name]['coherent_residual_amplitude_db'] for name in BANDS),
           'all_stock_identity_retained':final['stock_identity_ge_98']==len(after)}
    write_json(args.out/'fit.json',{'scope':'Actual shared native E2 decoder LoRA. Primary population-aligned systematic phase residual estimated from original authentic source and approved PCM, individual source variation retained, original mel/level/phonetic/voice gradient protected, original paired native rehearsal. One matched 19-group pilot; actual held PCM and independent word/voice gates remain.',
        'plan_sha256':args.plan_sha256,'audit_sha256':digest(args.audit),'coherent_audit_sha256':args.coherent_audit_sha256,
        'checkpoint_sha256':digest(path),'zero_exact':zero_exact,'groups':len(history),'before':before,'after':after,'history':history,
        'summary':{'before':starting,'after':final},'fitting_gates':gates})
    print({'before':starting,'after':final,'fitting_gates':gates},flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for name in ('source-fit','coherent-audit','targets','out','model','audit','upstream','speaker-teacher','speaker-manifest','phones'):
        cli.add_argument('--'+name,type=Path,required=True)
    for name in ('plan-sha256','coherent-audit-sha256','gpu'):
        cli.add_argument('--'+name,required=True)
    cli.add_argument('--memory-mib',type=int,required=True);cli.add_argument('--learning-rate',type=float,default=5e-5)
    fit(cli.parse_args())
