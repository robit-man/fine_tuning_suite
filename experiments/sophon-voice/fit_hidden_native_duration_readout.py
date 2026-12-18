"""Fit source-aligned native hidden states through frozen acoustic and timing heads."""

from argparse import ArgumentParser
from collections import Counter
import importlib
import json
import os
from pathlib import Path
from random import Random
import sys

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file, save_file

from audit_opening_breath import digest, read_pinned, write_json
from fit_joint_native_duration_readout import acoustic_loss, load_samples
from fit_native_duration_readout import objective as timing_objective
from fit_talker_code_targets import code_margins, emit
from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.decoder_alignment import _load_adapter
from training_suite.training.sophon_voice.hidden_duration_readout import HiddenDurationReadout
from training_suite.training.sophon_voice.talker import refine_from_zero


def load_acoustic_heads(args, audit):
    if _verified_sources(args.upstream,audit['source_revision']) != audit['upstream_sources']:
        raise ValueError('Frozen native source changed')
    path = args.model/'talker220/model.safetensors'
    if digest(path) != audit['assets']['talker220/model.safetensors']['sha256']:
        raise ValueError('Native acoustic heads changed')
    source = args.upstream/'sophon_expressive'
    sys.path.insert(0,str(source))
    spec = importlib.import_module('talker220_model')
    if Path(spec.__file__).resolve().parent != source.resolve():
        raise ValueError('Native Talker import changed')
    model = spec.S220(torch.empty(0,spec.D_TXT,dtype=torch.bfloat16))
    incompatible = model.load_state_dict(load_file(path),strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError('Native acoustic head source inventory changed')
    model.eval().requires_grad_(False)
    out, flow = model.out.cuda(), model.fm.cuda()
    center, scale = model.mu.cuda(), model.sd.cuda()
    stop, advance = model.stop.cuda(), model.adv.cuda()
    return {'out':out,'flow':flow,'center':center,'scale':scale,'stop':stop,'advance':advance,'steps':spec.FNSTEP}


def acoustic_frames(heads, hidden):
    def synthesize(value):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            raw = heads['out'](value).float()*heads['scale'] + heads['center']
            return refine_from_zero(heads['flow'],value,raw,steps=heads['steps'])
    return checkpoint(synthesize,hidden,use_reentrant=False) if torch.is_grad_enabled() and hidden.requires_grad else synthesize(hidden)


@torch.no_grad()
def prepare_gpu_reference(heads, adapter, samples):
    for sample in samples:
        for key, history in (('native_frames','hidden'),('source_predicted_frames','source_history_hidden')):
            candidate = acoustic_frames(heads,sample[history][:-1])
            sample[key] = candidate.detach()
        source_logits,_,_ = emit(adapter,sample['source_predicted_frames'],len(sample['source_codes_gpu']))
        sample['source_stock_logprobs'] = source_logits.log_softmax(-1).detach()
        sample['source_protected_codes'] = source_logits.argmax(-1)==sample['source_codes_gpu']
        sample['source_required_margin'] = code_margins(source_logits,sample['source_codes_gpu']).clamp(0.,.5)
        # Compute the original native advance/stop on this actual GPU precision
        # and keep existing continuous target from the qualified source.
        with torch.autocast('cuda',dtype=torch.bfloat16):
            sample['advance'] = heads['advance'](sample['hidden']).float()
            sample['stop'] = heads['stop'](sample['hidden']).squeeze(-1).float()
        from training_suite.training.sophon_voice.duration_readout import duration_distribution
        sample['target_distribution'] = duration_distribution(sample['advance'][:-1],sample['target_advance'])


def objective(module, heads, adapter, probe, sample):
    hidden = module.hidden(sample['hidden'],sample['state'],sample['control'])
    original = module.hidden(sample['source_history_hidden'][:-1],sample['source_state'],sample['source_control'])
    frames = acoustic_frames(heads,hidden[:-1])
    rehearsal_frames = acoustic_frames(heads,original)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        advance = heads['advance'](hidden).float()
        stop = heads['stop'](hidden).squeeze(-1).float()
    timing, timing_terms = timing_objective(module.duration,{**sample,'hidden':hidden,'advance':advance,'stop':stop})
    directed, directed_terms = acoustic_loss(adapter,frames,sample['target_frames'],sample['target_codes'],sample['target_residual'],
                                             sample['scale'],mel=sample['target_mel'],speaker_probe=probe)
    rehearsal, rehearsal_terms = acoustic_loss(adapter,rehearsal_frames,sample['source_emitted_frames'],sample['source_codes_gpu'],
                                                sample['source_detail'],sample['scale'],protected=sample,mel=sample['source_mel'],speaker_probe=probe)
    alignment = F.smooth_l1_loss(hidden,sample['aligned_hidden'])
    original_hidden = F.smooth_l1_loss(original,sample['source_history_hidden'][:-1])
    loss = timing + directed + .25*alignment + 4.*(rehearsal + .5*original_hidden)
    return loss, {'loss':loss,'hidden_alignment_loss':alignment,'source_hidden_retention':original_hidden,
                  **{f'timing_{k}':v for k,v in timing_terms.items()},
                  **{f'directed_{k}':v for k,v in directed_terms.items()},
                  **{f'rehearsal_{k}':v for k,v in rehearsal_terms.items()}}


@torch.no_grad()
def evaluate(module,heads,adapter,probe,samples):
    result=[]
    for sample in samples:
        _,terms=objective(module,heads,adapter,probe,sample)
        zero=torch.zeros_like(sample['control'])
        neutral=module.hidden(sample['hidden'],sample['state'],zero)
        a,s=module.duration(neutral,sample['state'],zero,sample['advance'],sample['stop'])
        exact=torch.equal(neutral,sample['hidden']) and torch.equal(a,sample['advance']) and torch.equal(s,sample['stop'])
        result.append({'id':sample['id'],'style':sample['style'],'grade':sample['grade'],'neutral_native_exact':exact,
                       **{key:float(value) for key,value in terms.items()}})
    return result


def fit(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=args.gpu or torch.cuda.device_count()!=1:
        raise RuntimeError('Actual native hidden fit requires its exact scoped GPU')
    torch.cuda.set_per_process_memory_fraction(args.memory_mib*1024**2/torch.cuda.get_device_properties(0).total_memory)
    torch.set_num_threads(2);torch.manual_seed(args.seed)
    panels=[(path,capture,read_pinned(path,pin)) for path,capture,pin in zip(args.feedback,args.capture,args.feedback_sha256,strict=True)]
    feedback=panels[0][2]
    profile=read_pinned(args.profile,feedback['profile_sha256'])
    audit=read_pinned(args.audit,feedback['audit_sha256'])
    if any(not item['rows'] or item['registered']!=len(item['rows']) or
           item['profile_sha256']!=feedback['profile_sha256'] or item['audit_sha256']!=feedback['audit_sha256'] for _,_,item in panels):
        raise ValueError('Original teacher feedback population or model changed')
    probe_report=read_pinned(args.speaker_probe,args.speaker_probe_sha256)
    probe_path=args.speaker_probe.with_name('probe.safetensors')
    if probe_report['validation_cases']<1 or digest(probe_path)!=probe_report['checkpoint_sha256']:
        raise ValueError('Native speaker proxy needs its original independent validation')
    probe=load_file(probe_path,device='cuda')
    shapes={'mean':(240,),'scale':(240,),'readout':(240,192),'bias':(192,)}
    if set(probe)!=set(shapes) or any(probe[k].shape!=shape or not torch.isfinite(probe[k]).all() for k,shape in shapes.items()) or (probe['scale']<=0).any():
        raise ValueError('Invalid original native speaker probe checkpoint')
    heads=load_acoustic_heads(args,audit)
    adapter=_load_adapter(args.upstream,args.model/'e2/config.json',args.model/'e2/model.safetensors',audit,torch.device('cuda'))
    samples=[sample for path,capture,item in panels for sample in load_samples(path,capture,item,adapter,heads['center'])]
    if len({(row['id'],row['grade']) for row in samples})!=len(samples):
        raise ValueError('Duplicate admitted native hidden target')
    prepare_gpu_reference(heads,adapter,samples)
    styles=sorted(profile['commands'])
    module=HiddenDurationReadout(audit['representation']['talker_hidden_width'],len(styles),args.rank).cuda()
    args.out.mkdir(mode=0o700,parents=True,exist_ok=True)
    write_json(args.out/'ready.json',{'gpu':args.gpu,'memory_mib':args.memory_mib,'cases':len(samples)})
    before=evaluate(module,heads,adapter,probe,samples)
    optimizer=torch.optim.AdamW(module.parameters(),lr=args.rate,weight_decay=.01)
    random=Random(args.seed);exposures=Counter()
    for step in range(args.updates):
        if step%len(samples)==0:random.shuffle(samples)
        sample=samples[step%len(samples)]
        optimizer.zero_grad()
        loss,_=objective(module,heads,adapter,probe,sample)
        if not torch.isfinite(loss):raise ValueError('Nonfinite native hidden objective')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(),1.)
        optimizer.step()
        exposures[(sample['id'],sample['grade'])]+=1
        if step==0 or (step+1)%5==0:
            print(f'update {step+1}/{args.updates} {sample["id"]} {sample["grade"]} loss={float(loss.detach()):.6f}',flush=True)
    after=evaluate(module,heads,adapter,probe,samples)
    checkpoint_path=args.out/'hidden-readout.safetensors'
    save_file({k:v.detach().cpu().contiguous() for k,v in module.state_dict().items()},str(checkpoint_path))
    coverage=Counter((row['style'],row['grade']) for row in samples)
    report={'scope':'Actual fitting-only source-aligned hidden residual through frozen native GPU BF16 Talker output/flow and hard-code E2 adapter; actual target latent/code/conditioning/residual, independently calibrated native speaker proxy, protected original-history logits and source hidden. Free native and perceptual qualification separate.',
            'feedback_sha256':args.feedback_sha256,'audit_sha256':feedback['audit_sha256'],'profile_sha256':feedback['profile_sha256'],
            'speaker_probe_sha256':args.speaker_probe_sha256,'gpu':args.gpu,'memory_mib':args.memory_mib,
            'styles':styles,'rank':args.rank,'updates':args.updates,
            'coverage':[{'style':style,'grade':grade,'cases':n} for (style,grade),n in sorted(coverage.items())],
            'exposures':[{'id':key,'grade':grade,'updates':n} for (key,grade),n in sorted(exposures.items())],
            'before':before,'after':after,'checkpoint_sha256':digest(checkpoint_path)}
    write_json(args.out/'fit.json',report)
    print(json.dumps({label:{'directed_codes':sum(row['directed_code_exact'] for row in rows),
                             'directed_total':sum(row['directed_code_total'] for row in rows),
                             'rehearsal_codes':sum(row['rehearsal_code_exact'] for row in rows),
                             'rehearsal_total':sum(row['rehearsal_code_total'] for row in rows),
                             'protected_lost':sum(row['rehearsal_protected_lost'] for row in rows),
                             'neutral_exact':sum(row['neutral_native_exact'] for row in rows),
                             'mean_directed_speaker_proxy_loss':sum(row['directed_speaker_proxy_loss'] for row in rows)/len(rows)}
                      for label,rows in (('before',before),('after',after))}),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('profile','audit','model','upstream','out','speaker-probe'):parser.add_argument('--'+name,type=Path,required=True)
    for name in ('feedback','capture'):parser.add_argument('--'+name,type=Path,action='append',required=True)
    parser.add_argument('--feedback-sha256',action='append',required=True)
    parser.add_argument('--speaker-probe-sha256',required=True)
    parser.add_argument('--gpu',required=True)
    parser.add_argument('--memory-mib',type=int,required=True)
    parser.add_argument('--rank',type=int,default=32)
    parser.add_argument('--rate',type=float,default=.001)
    parser.add_argument('--updates',type=int,required=True)
    parser.add_argument('--seed',type=int,default=20261217)
    fit(parser.parse_args())
