"""Test inverse native output gain in measured same-voice mel target preparation."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
import importlib
import json
import os
import sys

import numpy as np
import torch
from torch.nn.utils import parametrize
from safetensors.torch import load_file

from audit_chunk_seams import pcm16
from audit_hift_excitation_seed import deterministic_excitation, excitation_hashes, SEED
from audit_opening_breath import digest, read_pinned, write_json
from fit_opening_codes import reserve_device
from native_hift_excitation import render
from probe_provider_hift_quality import MEL_SOURCE_SHA256, batches
from score_native_e2_level_calibration import profile
from compare_native_expression import verified_word_clocks, word_catalog
from audit_opening_breath import words
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav

NATIVE_GAIN=.5


def load(path):
    return read_pinned(path,digest(path))


def register(oracle,training,out):
    prior=load(oracle/'capture/summary.json')
    data=load(training/'registration.json')
    rows=[]
    for row in prior['rows']:
        if row['partition']=='fit' and row['status']=='captured':
            rows.append({'id':'provider-'+row['id'],'kind':'provider','speaker':row['speaker'],'style':row['requested_style'],
                'text':row['text'],'source':row['source'],'source_sha256':row['sha256'],'partition':'fit'})
    groups=defaultdict(list)
    for row in data['rows']:
        if row['partition']!='fit' or row['mode']!='same-voice' or row['kind']=='provider':
            continue
        group=(row['kind'],row['style'] if row['kind']=='expressive-human-expresso' else row['speaker'])
        groups[group].append(row)
    for group,values in sorted(groups.items()):
        chosen=sorted(values,key=lambda item:sha256(item['source_sha256'].encode()).digest())[:2]
        for row in chosen:
            rows.append({key:row[key] for key in ('id','kind','speaker','style','text','source','source_sha256','partition')})
    if len({row['id'] for row in rows})!=len(rows) or len({row['source_sha256'] for row in rows})!=len(rows):
        raise ValueError('Gain-target fitting diagnostic requires distinct fitting-only sources')
    out.mkdir(exist_ok=True)
    write_json(out/'registration.json',{'scope':'Prospective fitting-only source-level calibration across all prior provider fit oracles and digest-selected human speakers and expressive styles. Compare raw measured mel to mel computed from PCM divided by fixed native output gain; actual output gain and model weights remain original. No held source or optimizer adjustment.',
        'oracle_sha256':digest(oracle/'capture/summary.json'),'training_registration_sha256':digest(training/'registration.json'),
        'native_output_gain':NATIVE_GAIN,'input_gain_arms':{'raw-mel':1.,'gain-aware-mel':1./NATIVE_GAIN},
        'mel_source_sha256':MEL_SOURCE_SHA256,'rows':rows})


def extract(frontend,signal):
    return frontend.mel_spectrogram(signal,n_fft=1920,num_mels=80,sampling_rate=24000,hop_size=480,
        win_size=1920,fmin=0,fmax=None,center=False)


def capture(args):
    registration=load(args.root/'registration.json')
    audit=load(args.audit)
    if _verified_sources(args.upstream,audit['source_revision'])!=audit['upstream_sources']:
        raise ValueError('Original native HiFT source changed')
    verify_speech_assets(args.model,audit)
    reserve_device(args.gpu,args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model),S220_HIFT_FOLD='1',E2V2_OUT_GAIN=str(NATIVE_GAIN),
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0,str(args.upstream/'sophon_expressive'))
    import engine220 as engine
    from sophon_expressive.e2_model import build_hift
    torch.manual_seed(SEED)
    hift=build_hift()
    hift.load_state_dict(load_file(args.model/'e2/hift.safetensors',device='cpu'),strict=True)
    hift=hift.cuda().eval().requires_grad_(False)
    for module in hift.modules():
        if parametrize.is_parametrized(module,'weight'):
            parametrize.remove_parametrizations(module,'weight')
    deterministic_excitation(hift,SEED)
    excitation=excitation_hashes(hift)
    frontend=importlib.import_module('vllm_omni.model_executor.models.cosyvoice3.utils')
    if digest(Path(frontend.__file__))!=registration['mel_source_sha256']:
        raise ValueError('Original measured native mel extractor changed')
    out=args.root/'capture';out.mkdir(mode=0o700);(out/'audio').mkdir()
    write_json(out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'memory_mib':args.memory_mib})
    rows=[]
    for index,row in enumerate(registration['rows'],1):
        if row['partition']!='fit':
            raise ValueError('Gain target characterization cannot use a held source')
        raw=pcm16(Path(row['source']),row['source_sha256'])
        signal=torch.from_numpy(raw.copy()).float()[None].cuda()
        takes={};mels={}
        for arm,gain in registration['input_gain_arms'].items():
            mel=extract(frontend,signal*gain)
            if mels and mel.shape!=mels['raw-mel'].shape:
                raise ValueError('Gain compensation changed the measured mel clock')
            mels[arm]=mel
            pcm,_=render(engine,hift,mel,batches(mel.shape[-1]),np.zeros((mel.shape[-1],2),dtype=np.float32),strength=0.)
            path=out/'audio'/f'{row["id"]}-{arm}.wav'
            _wav(path,pcm)
            samples=np.frombuffer(pcm,dtype='<i2')
            ceiling=round(.99*NATIVE_GAIN*32767)
            takes[arm]={'file':str(path),'sha256':digest(path),'samples':len(samples),'mel_frames':mel.shape[-1],
                'native_ceiling_samples':int((np.abs(samples.astype(np.int32))>=ceiling-1).sum())}
            if arm=='raw-mel':
                before=pcm
        if index==1:
            repeated,_=render(engine,hift,mels['raw-mel'],batches(mels['raw-mel'].shape[-1]),
                np.zeros((mels['raw-mel'].shape[-1],2),dtype=np.float32),strength=0.)
            if repeated!=before:
                raise ValueError('Matching original source-mel repeat changed native PCM')
        if excitation_hashes(hift)!=excitation:
            raise ValueError('Paired native source excitation tables changed')
        rows.append({**row,'source_samples':len(raw),'takes':takes,'mel_mean_change':float((mels['gain-aware-mel']-mels['raw-mel']).mean())})
        print(f'render {index}/{len(registration["rows"])} {row["kind"]} {row["style"]}',flush=True)
    write_json(out/'summary.json',{'scope':'Actual source-mel reconstruction through fixed original causal native HiFT and unchanged output gain .5, two prospectively specified measured input amplitude targets. Matched deterministic excitation tables and repeat control, no post-render normalization.',
        'registration_sha256':digest(args.root/'registration.json'),'excitation_seed':SEED,'excitation_tables':excitation,'rows':rows})


def catalog(root):
    registration=load(root/'registration.json')
    data=load(root/'capture/summary.json')
    if data['registration_sha256']!=digest(root/'registration.json') or len(data['rows'])!=len(registration['rows']):
        raise ValueError('Incomplete actual gain-target source capture')
    lex=root/'lexical';lex.mkdir();(lex/'audio').mkdir()
    clips=[]
    for row in data['rows']:
        for arm,take in row['takes'].items():
            path=Path(take['file']);name=f'{row["id"]}-{arm}';dst=lex/'audio'/f'{name}.wav'
            if digest(path)!=take['sha256']:
                raise ValueError('Actual gain-target PCM changed')
            dst.hardlink_to(path)
            clips.append({'id':name,'file':str(dst.relative_to(lex)),'waveform_sha256':take['sha256'],'text':row['text'],
                'samples':take['samples'],'language':'en','max_arrival_gap_ms':None})
    write_json(lex/'whisper-input.json',{'cases':clips})
    write_json(lex/'ctc-input.json',{'review':[{'parent':row['id'],'annotation':row['text'],'review_stratum':'fitting','speaker':'source',
        'playback':{'file':row['file'],'sha256':row['waveform_sha256']}} for row in clips]})


def score(root,lexical):
    data=load(root/'capture/summary.json')
    if data['registration_sha256']!=digest(root/'registration.json'):
        raise ValueError('Gain target registration changed during scoring')
    clock={}
    if lexical:
        clock=verified_word_clocks(root/'lexical',word_catalog(root/'lexical'))
    cache={};rows=[];groups=defaultdict(list)
    for row in data['rows']:
        reference=profile(row['source'],row['source_sha256'],cache)
        for arm,take in row['takes'].items():
            actual=profile(take['file'],take['sha256'],cache)
            result={'id':row['id'],'kind':row['kind'],'style':row['style'],'arm':arm,
                'source_sha256':row['source_sha256'],'target_sha256':take['sha256'],
                'source':reference,'actual':actual,'mel_mean_change':row['mel_mean_change'],
                'speech_p75_delta_db':actual['speech_frame_p75_dbfs']-reference['speech_frame_p75_dbfs'],
                'speech_rms_delta_db':actual['speech_rms_dbfs']-reference['speech_rms_dbfs'],
                'native_ceiling_samples':take['native_ceiling_samples'],
                'native_ceiling_fraction':take['native_ceiling_samples']/take['samples']}
            if lexical:
                edits,anchors,*_=clock[f'{row["id"]}-{arm}']
                result.update(ctc_edits=edits[0],whisper_edits=edits[1],final_word_supported=len(words(row['text']))-1 in anchors)
            rows.append(result);groups[row['kind'],arm].append(result)
    summary={}
    for (kind,arm),members in sorted(groups.items()):
        item={'cases':len(members),'median_speech_p75_delta_db':median(row['speech_p75_delta_db'] for row in members),
            'median_speech_rms_delta_db':median(row['speech_rms_delta_db'] for row in members),
            'median_native_ceiling_fraction':median(row['native_ceiling_fraction'] for row in members),
            'native_ceiling_recordings':sum(row['native_ceiling_samples']>0 for row in members)}
        if lexical:
            item.update(ctc_edits=sum(row['ctc_edits'] for row in members),whisper_edits=sum(row['whisper_edits'] for row in members),
                both_exact=sum(row['ctc_edits']==row['whisper_edits']==0 for row in members),
                final_word_supported=sum(row['final_word_supported'] for row in members))
        summary.setdefault(kind,{})[arm]=item
    write_json(root/('word-level-score.json' if lexical else 'physical-score.json'),{
        'scope':'Actual native gain-target fitting-only diagnostic. Source-relative original PCM speech band levels and samples at native decoder ceiling; independent actual word clocks when completed. No deployment or perceptual acceptance claim.',
        'capture_sha256':digest(root/'capture/summary.json'),'lexical':lexical,'summary':summary,'rows':rows})


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('register','capture','catalog','physical','words'))
    for name in ('oracle','training','out','root','model','audit','upstream'):
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--gpu');parser.add_argument('--memory-mib',type=int)
    args=parser.parse_args()
    if args.mode=='register':register(args.oracle,args.training,args.out)
    elif args.mode=='catalog':catalog(args.root)
    elif args.mode in ('physical','words'):score(args.root,args.mode=='words')
    else:
        with torch.inference_mode():capture(args)
