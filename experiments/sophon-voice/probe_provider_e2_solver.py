"""Measure native E2 solver resolution on identical committed codes and native voice."""

from argparse import ArgumentParser
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file
import torch.nn.utils.parametrize as parametrize

from audit_opening_breath import digest, read_pinned, write_json
from capture_provider_codec_teachers import render_sequence
from fit_native_e2_supervised_flow import load_original
from probe_native_causal_decoder_batches import read_pcm
from training_suite.training.sophon_voice.latent_targets import _wav


def register(teacher,out):
    capture=read_pinned(teacher/'capture/summary.json',digest(teacher/'capture/summary.json'))
    groups={}
    for row in sorted(capture['rows'],key=lambda r:r['sha256']):
        if row['status']=='captured' and row['partition'] in ('fit','internal-calibration'):
            groups.setdefault((row['partition'],row['requested_style']),row)
    write_json(out/'registration.json',{'scope':'One source per existing fitting/internal style chosen prospectively by source digest. Fixed committed speech codes, original default native voice and excitation initialization. Compare 2, 4, 8 and 16 causal Euler steps; prior two-step audio verified exact. Diagnostic-only provider groups unused.',
               'teacher_capture_sha256':digest(teacher/'capture/summary.json'),'rows':list(groups.values()),'steps':[2,4,8,16]})


def capture(args):
    registration=read_pinned(args.root/'registration.json',digest(args.root/'registration.json'))
    os.environ.update(SOPHON_MODEL_DIR=str(args.model),S220_NT='2',S220_HIFT_FOLD='1',S220_E2B_ALL='1',E2V2_KVC='1',E2V2_CFG='0',E2V2_OUT_GAIN='0.5')
    # Preserve the original teacher module import and initialization order.
    import sys
    sys.path.insert(0,str(args.upstream/'sophon_expressive'))
    torch.manual_seed(20261217)
    import engine220 as engine
    adapter,decoder,aff,hift,_=load_original(args)
    decoder.inference_cfg_rate=0.
    for module in hift.modules():
        if parametrize.is_parametrized(module,'weight'):
            parametrize.remove_parametrizations(module,'weight')
    prompt=load_file(str(args.model/'voices/chelsie.safetensors'),device='cuda')
    core=SimpleNamespace(m2=adapter,dec=decoder,aff=aff,hift=hift,pool=[],
        prompts={lang:(prompt[f'prompt_mu.{lang}'],prompt[f'prompt_mel.{lang}']) for lang in ('zh','en','ja')},
        spk={lang:prompt[f'spk.{lang}'].float() for lang in ('zh','en','ja')})
    if not hasattr(engine._ES.Stream,'gen0'):engine._ES.Stream.gen0=engine._ES.Stream.gen
    engine.EN.E2Batch.BK=(1,2,4,8,16)
    core.eb=engine.EN.E2Batch(core)
    args.out.mkdir(mode=0o700);(args.out/'audio').mkdir(mode=0o700);(args.out/'features').mkdir(mode=0o700)
    write_json(args.out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'memory_mib':args.memory_mib})
    output=[]
    for row in registration['rows']:
        path=Path(row['feature_file']);previous=Path(row['file'])
        if digest(path)!=row['feature_sha256'] or digest(previous)!=row['pcm_sha256']:
            raise ValueError('Original teacher speech-code features changed')
        features=load_file(path,device='cuda');codes=features['speech_token']
        takes={}
        for steps in (2,4,8,16):
            os.environ['S220_NT']=str(steps)
            torch.cuda.synchronize();start=perf_counter()
            pcm,mel,batches=render_sequence(engine,core,codes)
            torch.cuda.synchronize();elapsed=perf_counter()-start
            exact=steps==2 and pcm==read_pcm(previous)
            if steps==2 and not exact:
                raise ValueError('Two-step control failed exact original teacher PCM reproduction')
            name=f'{row["id"]}-steps-{steps}'
            dest=previous if exact else args.out/'audio'/f'{name}.wav'
            feat=path if exact else args.out/'features'/f'{name}.safetensors'
            if not exact:
                _wav(dest,pcm)
                save_file({'speech_token':codes.cpu().contiguous(),'mel':torch.from_numpy(mel).contiguous()},str(feat))
            takes[f'steps-{steps}']={'file':str(dest),'sha256':digest(dest),'samples':len(pcm)//2,'feature_file':str(feat),
                'feature_sha256':digest(feat),'vocoder_batches':batches,'render_s':elapsed,'teacher_pcm_exact':exact}
            print(f'render {name}',flush=True)
        output.append({**row,'takes':takes})
    write_json(args.out/'summary.json',{'scope':'Fixed native code solver resolution at the original default voice, same exact deterministic excitation and output sample clock. Render wall clock per complete utterance, not live latency.',
        'registration_sha256':digest(args.root/'registration.json'),'rows':output})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','capture'));cli.add_argument('--out',required=True,type=Path)
    for name in ('teacher','root','model','audit','upstream'):cli.add_argument('--'+name,type=Path)
    cli.add_argument('--gpu');cli.add_argument('--memory-mib',type=int)
    args=cli.parse_args()
    if args.mode=='register':register(args.teacher,args.out)
    else:
        with torch.inference_mode():capture(args)
