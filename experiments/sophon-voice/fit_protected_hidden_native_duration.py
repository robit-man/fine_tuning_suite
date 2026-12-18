"""Fit shared native duration/acoustic controls with transactional source retention."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import os
from pathlib import Path
from random import Random
from statistics import mean

import torch
from safetensors.torch import load_file, save_file

from audit_opening_breath import digest, read_pinned, write_json
from fit_hidden_native_duration_readout import (
    evaluate, load_acoustic_heads, load_samples, objective, prepare_gpu_reference,
)
from probe_native_e2_waveform_gradients import vector
from training_suite.training.sophon_voice.decoder_alignment import _load_adapter
from training_suite.training.sophon_voice.hidden_duration_readout import HiddenDurationReadout


def protected_gradient(loss, terms, parameters):
    """Keep the shared update from opposing the original acoustic history guard."""
    guard=(terms['rehearsal_margin_loss']+.15*terms['rehearsal_codec_loss']
           +terms['rehearsal_stock_anchor_loss']+.25*terms['rehearsal_stock_kl']
           +.5*terms['source_hidden_retention'])
    direction=vector(loss,parameters)
    source=vector(guard,parameters,retain=False)
    norm=source.square().sum()
    dot=direction@source
    if dot<0 and norm>0:
        direction=direction-dot/norm*source
    if norm>0:
        limit=torch.linalg.vector_norm(direction)/norm.sqrt()
        direction=direction+.25*source*limit.clamp(max=1.)
    if not torch.isfinite(direction).all():
        raise ValueError('Invalid native guarded training direction')
    return direction,float(dot)


def metrics(rows):
    return {'cases':len(rows),'mean_loss':mean(row['loss'] for row in rows),
            'directed_codes':sum(row['directed_code_exact'] for row in rows),
            'directed_total':sum(row['directed_code_total'] for row in rows),
            'rehearsal_codes':sum(row['rehearsal_code_exact'] for row in rows),
            'rehearsal_total':sum(row['rehearsal_code_total'] for row in rows),
            'protected_lost':sum(row['rehearsal_protected_lost'] for row in rows),
            'neutral_exact':sum(row['neutral_native_exact'] for row in rows),
            'directed_voice_proxy_loss':mean(row['directed_speaker_proxy_loss'] for row in rows),
            'source_voice_proxy_loss':mean(row['rehearsal_speaker_proxy_loss'] for row in rows)}


def fit(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=args.gpu or torch.cuda.device_count()!=1:
        raise RuntimeError('Native protected hidden fitting requires the exact scoped GPU')
    torch.cuda.set_per_process_memory_fraction(args.memory_mib*1024**2/torch.cuda.get_device_properties(0).total_memory)
    torch.set_num_threads(2);torch.manual_seed(args.seed)
    panels=[(path,capture,read_pinned(path,pin)) for path,capture,pin in zip(args.feedback,args.capture,args.feedback_sha256,strict=True)]
    feedback=panels[0][2]
    profile=read_pinned(args.profile,feedback['profile_sha256']);audit=read_pinned(args.audit,feedback['audit_sha256'])
    if any(not panel['rows'] or panel['registered']!=len(panel['rows']) or panel['profile_sha256']!=feedback['profile_sha256']
           or panel['audit_sha256']!=feedback['audit_sha256'] for _,_,panel in panels):
        raise ValueError('Admitted source trajectory population or native model changed')
    probe_report=read_pinned(args.speaker_probe,args.speaker_probe_sha256)
    probe_path=args.speaker_probe.with_name('probe.safetensors')
    if probe_report['validation_cases']<1 or digest(probe_path)!=probe_report['checkpoint_sha256']:
        raise ValueError('Native speaker proxy requires its original independent validation')
    probe=load_file(probe_path,device='cuda')
    shapes={'mean':(240,),'scale':(240,),'readout':(240,192),'bias':(192,)}
    if set(probe)!=set(shapes) or any(probe[k].shape!=shape or not torch.isfinite(probe[k]).all() for k,shape in shapes.items()) or (probe['scale']<=0).any():
        raise ValueError('Invalid original native speaker probe checkpoint')
    heads=load_acoustic_heads(args,audit)
    adapter=_load_adapter(args.upstream,args.model/'e2/config.json',args.model/'e2/model.safetensors',audit,torch.device('cuda'))
    samples=[sample for path,capture,panel in panels for sample in load_samples(path,capture,panel,adapter,heads['center'])]
    if len({(row['id'],row['grade']) for row in samples})!=len(samples):
        raise ValueError('Duplicate admitted native hidden fitting trajectory')
    prepare_gpu_reference(heads,adapter,samples)
    styles=sorted(profile['commands'])
    module=HiddenDurationReadout(audit['representation']['talker_hidden_width'],len(styles),args.rank).cuda()
    args.out.mkdir(mode=0o700,parents=True,exist_ok=True)
    write_json(args.out/'ready.json',{'gpu':args.gpu,'memory_mib':args.memory_mib,'cases':len(samples)})
    before=evaluate(module,heads,adapter,probe,samples)
    best=metrics(before)
    if best['protected_lost'] or best['neutral_exact']!=len(samples):
        raise ValueError('Zero native hidden update must preserve original protected codes and neutral behavior')
    optimizer=torch.optim.AdamW(module.parameters(),lr=args.rate,weight_decay=.01)
    parameters=list(module.parameters())
    rng=Random(args.seed); history=[]; exposures=Counter();accepted_exposures=Counter()
    attempts=args.epochs*len(samples);step=0
    for epoch in range(args.epochs):
        order=list(samples);rng.shuffle(order)
        saved_parameters=deepcopy(module.state_dict());saved_optimizer=deepcopy(optimizer.state_dict())
        rate=optimizer.param_groups[0]['lr'];conflicts=0
        for sample in order:
            optimizer.zero_grad(set_to_none=True)
            loss,terms=objective(module,heads,adapter,probe,sample)
            direction,dot=protected_gradient(loss,terms,parameters)
            conflicts+=dot<0; offset=0
            for parameter in parameters:
                size=parameter.numel();parameter.grad=direction[offset:offset+size].reshape_as(parameter).clone();offset+=size
            torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            optimizer.step();step+=1
            exposures[sample['id'],sample['grade']]+=1
            if step==1 or step%5==0:
                print(f'update {step}/{attempts} {sample["id"]} {sample["grade"]} loss={float(loss.detach()):.6f}',flush=True)
        evaluated=evaluate(module,heads,adapter,probe,samples); observed=metrics(evaluated)
        # Every epoch is evaluated on every original fitting history. Rejected
        # parameter and optimizer state cannot affect later accepted updates.
        accepted=(observed['protected_lost']==0 and observed['neutral_exact']==len(samples)
                  and observed['mean_loss']<best['mean_loss'])
        if accepted:
            best=observed
            for sample in samples:accepted_exposures[sample['id'],sample['grade']]+=1
        else:
            module.load_state_dict(saved_parameters);optimizer.load_state_dict(saved_optimizer)
            for group in optimizer.param_groups:group['lr']=max(1e-6,rate*.5)
        history.append({'epoch':epoch+1,'rate':rate,'conflicting_updates':conflicts,'accepted':accepted,'actual':observed})
        print(f'epoch {epoch+1}/{args.epochs} accepted={accepted} protected_lost={observed["protected_lost"]} directed={observed["directed_codes"]}/{observed["directed_total"]}',flush=True)
    after=evaluate(module,heads,adapter,probe,samples)
    checkpoint=args.out/'protected-hidden-readout.safetensors'
    save_file({k:v.detach().cpu().contiguous() for k,v in module.state_dict().items()},str(checkpoint))
    report={'scope':'Actual shared native hidden and duration fit on every admitted fitting trajectory. Project conflicting objective derivative against original acoustic guard; exact original previously correct code positions and neutral behavior constrain each complete fitting epoch. Rejected updates restore original parameters and optimizer state. Independent generated and held voice qualification separate.',
        'feedback_sha256':args.feedback_sha256,'audit_sha256':feedback['audit_sha256'],'profile_sha256':feedback['profile_sha256'],'speaker_probe_sha256':args.speaker_probe_sha256,
        'styles':styles,'rank':args.rank,'epochs':args.epochs,'attempted_updates':step,'accepted_updates':sum(accepted_exposures.values()),
        'coverage':[{'style':style,'grade':grade,'cases':len([row for row in samples if row['style']==style and row['grade']==grade])} for style,grade in sorted({(row['style'],row['grade']) for row in samples})],
        'exposures':[{'id':key,'grade':grade,'attempted':count,'accepted':accepted_exposures[key,grade]} for (key,grade),count in sorted(exposures.items())],
        'before':before,'after':after,'history':history,'checkpoint_sha256':digest(checkpoint)}
    write_json(args.out/'fit.json',report)
    print({'before':metrics(before),'after':metrics(after),'attempted_updates':step,'accepted_updates':report['accepted_updates']},flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for name in ('profile','audit','model','upstream','out','speaker-probe'):cli.add_argument('--'+name,type=Path,required=True)
    for name in ('feedback','capture'):cli.add_argument('--'+name,type=Path,action='append',required=True)
    cli.add_argument('--feedback-sha256',required=True,action='append');cli.add_argument('--speaker-probe-sha256',required=True)
    cli.add_argument('--gpu',required=True);cli.add_argument('--memory-mib',type=int,required=True)
    cli.add_argument('--rank',type=int,default=32);cli.add_argument('--epochs',type=int,default=20)
    cli.add_argument('--rate',type=float,default=.001);cli.add_argument('--seed',type=int,default=20261217)
    fit(cli.parse_args())
