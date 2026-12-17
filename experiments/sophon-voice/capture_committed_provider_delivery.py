"""Autoregressive qualification of fixed graded Talker cue checkpoints and committed-code decoding."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from host_talker_embeddings import keep_graph_weights_in_native_precision, use_host_embeddings
from native_paired_pitch_streaming import strict_control_precision
from probe_committed_native_codes import committed_projection, components, decode
from probe_native_causal_decoder_batches import read_pcm, render as causal_render
from training_suite.training.sophon_voice.affect_strength import apply_strength
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav, capture_targets, delivery_panel_digest


def load(path):
    return read_pinned(path,digest(path))


def register(fit, grades, out):
    trained = load(fit/'registration.json')
    targets = load(grades/'registration.json')
    rows, omitted, neutral = [], [], {}
    for case in targets['rows']:
        if case['partition']=='separate-validation':
            continue
        if case['style'] not in trained['styles']:
            omitted.append({'id':case['id'],'style':case['style'],'partition':case['partition'],'reason':'No qualifying fitting-only supervised cue target'})
            continue
        name=neutral.setdefault(case['source_sha256'],{'id':f'neutral-{len(neutral):03d}','text':case['text'],'family':case['family'],'partition':case['partition'],
                    'source':case['source'],'source_sha256':case['source_sha256'],'seed':20261217+len(neutral),'identity':str(Path(case['native_capture'])/'capture/source.json')})
        if name['text']!=case['text'] or name['partition']!=case['partition']:
            raise ValueError('Matched neutral control crosses script or partition boundary')
        rows.append({**case,'neutral_id':name['id'],'seed':name['seed']})
    write_json(out/'registration.json',{'scope':'Every fitting and internal grade case supported by newly trained styles. Omitted cases preserved, separate-validation scripts sealed. Fixed neutral zero and two strengths at epochs 4 and 8, actual autoregressive frames and both decoder routes.',
               'fit_registration_sha256':digest(fit/'registration.json'),'grade_registration_sha256':digest(grades/'registration.json'),'rows':rows,'neutral':list(neutral.values()),'omitted':omitted})


def capture(args):
    registration=load(args.root/'registration.json')
    fit=load(args.fit/'fit/summary.json')
    if fit['registration_sha256']!=registration['fit_registration_sha256']:
        raise ValueError('Generated control weights do not match registered targets')
    audit=load(args.audit)
    source=load(Path(registration['neutral'][0]['identity']))
    if (source['audit_sha256']!=digest(args.audit) or source['voice_sha256']!=audit['conditioning']['sha256']
            or _verified_sources(args.upstream,audit['source_revision'])!=audit['upstream_sources']):
        raise ValueError('Original native source and voice changed')
    verify_speech_assets(args.model,audit)
    sys.path.insert(0,str(args.upstream/'sophon_expressive'))
    spec=importlib.import_module('talker220_model')
    use_host_embeddings(spec)
    keep_graph_weights_in_native_precision(spec,decoder=True)
    weights={}
    for checkpoint in fit['checkpoints']:
        path=args.fit/'fit'/checkpoint['file']
        if digest(path)!=checkpoint['sha256']:
            raise ValueError('Changed fixed graded cue checkpoint')
        weights[checkpoint['epoch']]=load_file(path)
    panel, conditions, seeds=[],{},{}
    def enroll(name,text,seed,condition):
        panel.append((name,'en',text));conditions[name]=condition;seeds[name]=seed
    for row in registration['neutral']:
        enroll(row['id'],row['text'],row['seed'],None)
    for case in registration['rows']:
        style=fit['styles'].index(case['style'])
        for epoch,weight in weights.items():
            for grade,strength in (('light',.5),('strong',1.5)):
                condition=apply_strength(weight['global_condition'][style],strength,weight['strength_curvature'][style])
                enroll(f'{case["id"]}-epoch-{epoch}-{grade}',case['text'],case['seed'],condition.float().contiguous())
    identity={key:source[key] for key in ('audit_sha256','voice_sha256','upstream_commit','model','weight_storage')}
    identity.update({'arm':'registered-shared-cue-control','registration_sha256':digest(args.root/'registration.json'),
                     'fit_sha256':digest(args.fit/'fit/summary.json'),'panel_sha256':sha256(json.dumps(panel,ensure_ascii=False).encode()).hexdigest(),
                     'delivery_panel_sha256':delivery_panel_digest(conditions,seeds)})
    result=capture_targets(upstream=args.upstream,model_dir=args.model,output=args.out,panel=panel,seed=20261217,lease_gpu=args.gpu,
                          memory_mib=args.memory_mib,identity=identity,max_audio_hours=1.,track_cursors=True,track_text_memory=True,
                          independent_render_phase=True,delivery_conditions=conditions,case_seeds=seeds,track_advance=True)
    if result['completed']!=len(panel) or result['replay_exact']!=len(panel):
        raise ValueError('Actual native generated history replay did not complete')


def project(args):
    registration=load(args.root/'registration.json')
    archive=args.root/'generated'
    summary=load(archive/'summary.json')
    identity=load(archive/'source.json')
    if identity['registration_sha256']!=digest(args.root/'registration.json'):
        raise ValueError('Actual generated panel registration changed')
    engine,core=load_audited_engine(args,identity)
    projector=deepcopy(core.m2.pla).float().eval()
    args.out.mkdir(mode=0o700)
    (args.out/'audio').mkdir(mode=0o700)
    write_json(args.out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'memory_mib':args.memory_mib})
    measured={row['id']:row for row in summary['rows']}
    def native(name):
        row=measured[name];latent=archive/f'{name}.safetensors';wav=archive/f'{name}.wav'
        if digest(latent)!=row['latent_sha256'] or digest(wav)!=row['waveform_sha256']:
            raise ValueError('Actual generated native audio or frames changed')
        frames=load_file(latent,device='cuda')['frames']
        return row,frames,read_pcm(wav)
    def store(name,pcm):
        path=args.out/'audio'/f'{name}.wav';_wav(path,pcm)
        return {'file':str(path),'sha256':digest(path),'samples':len(pcm)//2}
    neutral={}
    for row in registration['neutral']:
        source,frames,pcm=native(row['id'])
        if causal_render(engine,core,frames,source,'stock')!=pcm:
            raise ValueError('Generated stock replay is not exact')
        result=causal_render(engine,core,frames,source,'causal-both')
        neutral[row['id']]=store(row['id'],result)
        print(f'render {row["id"]} stock',flush=True)
    output=[]
    for case in registration['rows']:
        takes={}
        for epoch in (4,8):
            for grade in ('light','strong'):
                name=f'{case["id"]}-epoch-{epoch}-{grade}'
                row,frames,pcm=native(name)
                if causal_render(engine,core,frames,row,'stock')!=pcm:
                    raise ValueError('Generated cue replay is not exact')
                original=causal_render(engine,core,frames,row,'causal-both')
                codes,window,_=components(engine,core,frames,row['native_adapter_plans'])
                if decode(engine,core,row['language'],window)!=original:
                    raise ValueError('Actual generated native window comparison changed')
                with strict_control_precision():
                    projection=committed_projection(projector,core.m2.emb(codes[None]).float())
                committed=decode(engine,core,row['language'],projection.repeat_interleave(2,dim=1).transpose(1,2).float())
                if len(committed)!=len(original):
                    raise ValueError('Committed path changed actual generated duration')
                for route,wav in (('native',original),('committed',committed)):
                    arm=f'epoch-{epoch}-{grade}-{route}'
                    takes[arm]=store(f'{case["id"]}-{arm}',wav)
                    print(f'render {case["id"]} {arm}',flush=True)
        stock=neutral[case['neutral_id']]
        output.append({**case,'source':stock['file'],'source_sha256':stock['sha256'],'takes':takes})
    write_json(args.out/'summary.json',{'scope':'Actual independent autoregressive generated histories at fixed cue weights, original chronological native and original actual committed speech codes with zero continuous residual. No per-utterance target frames or teacher codes used at inference.',
               'registration_sha256':digest(args.root/'registration.json'),'generated_sha256':digest(archive/'summary.json'),'rows':output})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('register','capture','project'))
    cli.add_argument('--out',required=True,type=Path)
    for name in ('root','fit','grades','audit','model','upstream'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--gpu');cli.add_argument('--memory-mib',type=int)
    args=cli.parse_args()
    if args.mode=='register':register(args.fit,args.grades,args.out)
    elif args.mode=='capture':capture(args)
    else:
        with torch.inference_mode():project(args)
