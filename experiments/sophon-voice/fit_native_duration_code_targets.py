"""Fit and render native latent teachers for independently requested duration changes.

All code edits are based on fitting-only measured timing. The original adapter,
selected E2 estimator and HiFT render each candidate. No PCM stretching is used.
"""
from argparse import ArgumentParser
from collections import defaultdict
import math
from pathlib import Path
import json
import os

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_talker_code_targets import emit, fit, native_windows, warp_frames
from native_duration_code_plan import plan
from prepare_talker_codec_alignment import emitted_codes
from probe_committed_native_codes import components
from training_suite.training.sophon_voice.analysis_encoder import native_scale
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def atomic_json(path, value):
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    temporary.replace(path)


def render(engine, core, frames, geometry, seed):
    torch.manual_seed(seed)
    count = emitted_codes(len(frames))
    batches = [1]*math.ceil(2*count/16)
    pcm = replay_latents(core, engine, 'en', frames, geometry, batches)
    if len(pcm) != count*960*2:
        raise ValueError('Actual native output length differs from the exact code clock')
    return pcm, batches


def capture(args):
    registration = read_pinned(args.root/'registration.json', args.registration_sha256)
    audit = read_pinned(args.audit, args.audit_sha256)
    source_audit = read_pinned(args.original_audit, args.original_audit_sha256)
    package = read_pinned(args.package, args.package_sha256)
    source_e2, selected_e2 = (data['assets']['e2/model.safetensors']['sha256'] for data in (source_audit,audit))
    if (package['original']['sha256'] != source_e2 or package['merged']['sha256'] != selected_e2
            or package['audit_sha256'] != args.original_audit_sha256
            or any(not key.startswith('decoder.estimator.') for key in package['changed_tensors'])):
        raise ValueError('Selected E2 package must preserve the original adapter and native frame interface')
    if any(value != audit['assets'][name] for name,value in source_audit['assets'].items() if name!='e2/model.safetensors'):
        raise ValueError('Selected native renderer changed an unrelated model asset')
    rows = [row for row in registration['fitting_rows'] if row['id'] in registration['pilot_ids']] if not args.all_fit else registration['fitting_rows']
    if not rows or any(row['partition']!='fit' for row in rows):
        raise ValueError('Only original fitting cases can construct native duration targets')
    first = Path(rows[0]['native_wav']).parent/'source.json'
    identity = read_pinned(first,rows[0]['native_source_sha256'])
    if identity['audit_sha256'] != rows[0].get('native_source_audit_sha256', args.original_audit_sha256):
        raise ValueError('Original native duration source audit changed')
    engine, core = load_audited_engine(args, {**identity,'audit_sha256':args.audit_sha256})
    if core.m2.soft_g != 0.:
        raise ValueError('Duration target construction requires the original native hard-code adapter')
    _,scale = native_scale(args.model/'talker220/model.safetensors',audit)
    scale=scale.cuda()
    args.out.mkdir(mode=0o700)
    audio=args.out/'audio'; features=args.out/'features'
    audio.mkdir(mode=0o700); features.mkdir(mode=0o700)
    write_json(args.out/'ready.json',{'pid':os.getpid(),'gpu':args.gpu,'memory_mib':args.memory_mib,'selected_e2_sha256':selected_e2})
    result=[]; base_cache={}
    for index,row in enumerate(rows):
        source=Path(row['native_latent']); native=Path(row['native_wav'])
        source_meta=read_pinned(native.with_suffix('.json'),row['native_meta_sha256'])
        source_contract=read_pinned(native.parent/'source.json',row['native_source_sha256'])
        if (digest(source)!=row['native_latent_sha256'] or digest(native)!=row['native_wav_sha256']
                or source_contract['audit_sha256']!=row.get('native_source_audit_sha256', args.original_audit_sha256)
                or source_contract['audit_sha256'] not in (args.original_audit_sha256,args.audit_sha256)
                or source_contract['voice_sha256']!=identity['voice_sha256']):
            raise ValueError('Original source latent, PCM or voice changed')
        tensors=load_file(source,device='cuda'); frames=tensors['frames'].float()
        if len(frames)!=row['native_frames'] or 'text_memory' not in tensors:
            raise ValueError('Original native frame and compiled text target incomplete')
        source_clock=source_meta['text_alignment']
        source_cursors=source_clock['pre_step_cursors']
        if len(source_cursors)!=len(frames):
            raise ValueError('Original emitted frame cursor clock incomplete')
        geometry=source_meta['native_adapter_plans']
        seed=int(row['native_latent_sha256'][:8],16)
        with torch.no_grad():
            native_codes,mu,detail=components(engine,core,frames,geometry)
            if len(native_codes)!=emitted_codes(len(frames)):
                raise ValueError('Actual source code grid changed')
            conditioning=mu[0].T.contiguous(); residual=detail[0].T.contiguous()
        key=row['native_latent_sha256']
        if key not in base_cache:
            baseline_pcm, batches=render(engine,core,frames,geometry,seed)
            base_file=audio/f'{row["id"]}-baseline.wav';_wav(base_file,baseline_pcm)
            base_cache[key]={'file':str(base_file.relative_to(args.out)), 'sha256':digest(base_file),'samples':len(baseline_pcm)//2,
                             'status':'captured','decoder_batches':batches,'adapter_plans':geometry}
        baseline=base_cache[key]
        record={**row,'baseline':baseline,'grades':{}}
        for grade,observations in row['grade_word_targets'].items():
            name=f'{row["id"]}-{grade}'
            planned=plan(observations,len(frames),conditioning.detach().cpu().numpy(),residual.detach().cpu().numpy())
            outcome={'plan':planned,'status':'unrepresentable' if not planned['edited_cells'] else 'planned'}
            if not planned['edited_cells']:
                outcome.update(file=baseline['file'],sha256=baseline['sha256'],samples=baseline['samples'],
                               exact_codes=len(native_codes),target_codes=len(native_codes))
            else:
                try:
                    mapping=torch.tensor(planned['code_map'],device='cuda',dtype=torch.long)
                    labels=native_codes[mapping].long()
                    target_detail=residual[(2*mapping[:,None]+torch.arange(2,device='cuda')[None,:]).flatten()]
                    anchor=warp_frames(frames,planned['frame_map'],planned['target_frames'])
                    first_fit=fit(core.m2,anchor,scale,labels,None,40,.055,0.,code_margin=.20)
                    fitted=fit(core.m2,anchor,scale,labels,target_detail,64,.035,.35,code_margin=.25,initial=first_fit)
                    if args.refine_residual:
                        fitted=fit(core.m2,anchor,scale,labels,target_detail,128,.025,12.,code_margin=.20,initial=fitted)
                    target_geometry=list(native_windows(len(fitted),core.m2.ad.la))
                    with torch.no_grad():
                        actual_codes,_,observed=components(engine,core,fitted,target_geometry)
                        exact=int((actual_codes==labels).sum())
                        error=float(torch.nn.functional.mse_loss(observed[0].T,target_detail))
                    pcm,batches=render(engine,core,fitted,target_geometry,seed)
                    file=audio/f'{name}.wav';_wav(file,pcm)
                    cursor_index=np.rint(planned['frame_map']).astype(int)
                    target_cursors=torch.tensor([source_cursors[i] for i in cursor_index],dtype=torch.long)
                    if not torch.all(target_cursors[1:]>=target_cursors[:-1]):
                        raise ValueError('Retimed target cursor moved backward')
                    tensor_file=features/f'{name}.safetensors'
                    save_file({'frames':fitted.detach().cpu().contiguous(),'target_codes':labels.cpu().contiguous(),
                               'native_code_map':mapping.cpu().contiguous(),'target_cursors':target_cursors.contiguous(),
                               'target_residual':target_detail.cpu().contiguous()},str(tensor_file))
                    outcome.update(status='captured',file=str(file.relative_to(args.out)),sha256=digest(file),samples=len(pcm)//2,
                                   frame_file=str(tensor_file.relative_to(args.out)),frame_sha256=digest(tensor_file),
                                   exact_codes=exact,target_codes=len(labels),residual_mse=error,
                                   adapter_plans=target_geometry,decoder_batches=batches)
                except (RuntimeError,ValueError) as error:
                    outcome.update(status='failed',error=str(error))
                    torch.cuda.empty_cache()
            record['grades'][grade]=outcome
            print(f'case {index+1}/{len(rows)} {name} {outcome["status"]} '
                  f'code {outcome.get("exact_codes",0)}/{planned["target_codes"]} delta {planned["represented_delta_ms"]:.0f} ms',flush=True)
        result.append(record)
        atomic_json(args.out/'summary.json',{'scope':'Fitting-only native frame duration teacher construction. Protected original code cells, exact representable new code length, independent timing targets, source residual preserved by inverse fit and actual selected E2/HiFT render. Shared model training eligibility requires separate words, timing, speaker, peak and actual code decision.',
                                           'registration_sha256':args.registration_sha256,'original_audit_sha256':args.original_audit_sha256,
                                           'selected_audit_sha256':args.audit_sha256,'selected_e2_sha256':selected_e2,
                                           'refined_residual':args.refine_residual,'rows':result})


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('root','out','audit','original-audit','package','model','upstream'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('registration-sha256','audit-sha256','original-audit-sha256','package-sha256','gpu'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--memory-mib',type=int,required=True)
    parser.add_argument('--all-fit',action='store_true')
    parser.add_argument('--refine-residual',action='store_true')
    capture(parser.parse_args())
