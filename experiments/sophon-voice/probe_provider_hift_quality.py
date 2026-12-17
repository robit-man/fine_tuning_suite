"""Separate the original vocoder quality from generated E2 mel quality on provider speech."""

from argparse import ArgumentParser
import importlib
import os
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file
import torch.nn.utils.parametrize as parametrize

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from fit_opening_codes import reserve_device
from native_hift_excitation import render
from probe_native_causal_decoder_batches import read_pcm
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav


MEL_SOURCE_SHA256='c72d2a9bff906887332d4368081948b4646fb4077460162eb7bf73908232f9f0'


def register(teacher,out):
    capture=read_pinned(teacher/'capture/summary.json',digest(teacher/'capture/summary.json'))
    write_json(out/'registration.json',{'scope':'All 217 already registered provider source and native-code reconstructions. Same original 24k PCM and E2 mel. Compare true source mel and actual emitted E2 mel under original causal and whole-mel HiFT schedules at identical runtime gain. Preserve fit/internal/diagnostic partitions; no teacher audio or held data enters an optimizer.',
               'teacher_capture_sha256':digest(teacher/'capture/summary.json'),'rows':capture['rows'],'mel_source_sha256':MEL_SOURCE_SHA256})


def batches(frames):
    result=[];prefix=0
    for stop in list(range(16,frames,16))+[frames]:
        result.append([{'prefix_frames':stop,'start_frame':max(0,prefix-40),'final':stop==frames}])
        prefix=stop
    return result


def capture(args):
    registration=read_pinned(args.root/'registration.json',digest(args.root/'registration.json'))
    audit=read_pinned(args.audit,digest(args.audit))
    if _verified_sources(args.upstream,audit['source_revision'])!=audit['upstream_sources']:
        raise ValueError('Changed original native HiFT source')
    verify_speech_assets(args.model,audit)
    reserve_device(args.gpu,args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model),S220_HIFT_FOLD='1',E2V2_OUT_GAIN='0.5',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0,str(args.upstream/'sophon_expressive'))
    import engine220 as engine
    from sophon_expressive.e2_model import build_hift
    hift=build_hift()
    hift.load_state_dict(load_file(args.model/'e2/hift.safetensors',device='cpu'),strict=True)
    hift=hift.cuda().eval().requires_grad_(False)
    for module in hift.modules():
        if parametrize.is_parametrized(module,'weight'):
            parametrize.remove_parametrizations(module,'weight')
    frontend=importlib.import_module('vllm_omni.model_executor.models.cosyvoice3.utils')
    if digest(Path(frontend.__file__))!=registration['mel_source_sha256']:
        raise ValueError('Changed released HiFT mel front-end source')
    args.out.mkdir(mode=0o700)
    (args.out/'audio').mkdir(mode=0o700)
    write_json(args.out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'memory_mib':args.memory_mib})
    output=[]
    for row in registration['rows']:
        if row['status']!='captured':
            output.append({**row,'status':'teacher-rejected','takes':{}})
            continue
        source=Path(row['source']);teacher=Path(row['file']);feature=Path(row['feature_file'])
        if digest(source)!=row['sha256'] or digest(teacher)!=row['pcm_sha256'] or digest(feature)!=row['feature_sha256']:
            raise ValueError('Changed provider/native code teacher evidence')
        signal=torch.from_numpy(pcm16(source,row['sha256']).copy()).float()[None].cuda()
        actual=frontend.mel_spectrogram(signal,n_fft=1920,num_mels=80,sampling_rate=24000,hop_size=480,win_size=1920,fmin=0,fmax=None,center=False)
        generated=load_file(feature,device='cuda')['mel'][None].float()
        takes={}
        for arm,mel,schedule in (('source-mel-causal',actual,batches(actual.shape[-1])),
                                ('source-mel-full',actual,[[{'prefix_frames':actual.shape[-1],'start_frame':0,'final':True}]]),
                                ('code-mel-causal',generated,row['vocoder_batches']),
                                ('code-mel-full',generated,[[{'prefix_frames':generated.shape[-1],'start_frame':0,'final':True}]])):
            pcm,_=render(engine,hift,mel,schedule,np.zeros((mel.shape[-1],2),dtype=np.float32),strength=0.)
            exact=arm=='code-mel-causal' and pcm==read_pcm(teacher)
            if exact:
                dest=teacher
            else:
                dest=args.out/'audio'/f'{row["id"]}-{arm}.wav';_wav(dest,pcm)
            takes[arm]={'file':str(dest),'sha256':digest(dest),'samples':len(pcm)//2,'mel_frames':mel.shape[-1],
                        'teacher_pcm_exact':exact}
            print(f'render {row["id"]} {arm}',flush=True)
        output.append({**row,'takes':takes})
    write_json(args.out/'summary.json',{'scope':'True measured source mel versus actual code teacher E2 mel through original native whole-mel and causal HiFT. Identical original runtime output gain .5. Oracle source mel retains the original provider voice and serves only as a renderer diagnostic.',
               'registration_sha256':digest(args.root/'registration.json'),'rows':output})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('register','capture'))
    cli.add_argument('--out',type=Path,required=True)
    for name in ('teacher','root','model','audit','upstream'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--gpu');cli.add_argument('--memory-mib',type=int)
    args=cli.parse_args()
    if args.mode=='register':register(args.teacher,args.out)
    else:
        with torch.inference_mode():capture(args)
