"""Measure original native HiFT seed sensitivity with fixed source mel and complete timing."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.utils.parametrize as parametrize

from audit_opening_breath import digest, read_pinned, write_json
from fit_opening_codes import reserve_device
from native_hift_excitation import render
from probe_native_causal_decoder_batches import read_pcm
from safetensors.torch import load_file
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav


SEED=20261217


def excitation_hashes(hift):
    source=hift.m_source; sine=source.l_sin_gen
    return {name:sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for name,value in (('initial_phase',sine.rand_ini),('source_noise',sine.sine_waves),('auxiliary_noise',source.uv))}


def deterministic_excitation(hift,seed):
    source=hift.m_source;sine=source.l_sin_gen
    generator=torch.Generator(device='cpu').manual_seed(seed)
    # Match the released generator's distribution, dtype and original table
    # geometry, with a dedicated stream independent of weight construction.
    sine.rand_ini=torch.rand(sine.rand_ini.shape,generator=generator,dtype=sine.rand_ini.dtype)
    sine.rand_ini[:,0]=0.
    sine.sine_waves=torch.rand(sine.sine_waves.shape,generator=generator,dtype=sine.sine_waves.dtype)
    source.uv=torch.rand(source.uv.shape,generator=generator,dtype=source.uv.dtype)
    sine._swg=None


def capture(args):
    teacher=read_pinned(args.teacher/'capture/summary.json',digest(args.teacher/'capture/summary.json'))
    audit=read_pinned(args.audit,digest(args.audit))
    if _verified_sources(args.upstream,audit['source_revision'])!=audit['upstream_sources']:
        raise ValueError('Changed original HiFT source')
    verify_speech_assets(args.model,audit)
    reserve_device(args.gpu,args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model),S220_NT='2',S220_HIFT_FOLD='1',S220_E2B_ALL='1',E2V2_KVC='1',E2V2_CFG='0',E2V2_OUT_GAIN='0.5',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    torch.manual_seed(SEED)
    sys.path.insert(0,str(args.upstream/'sophon_expressive'))
    import engine220 as engine
    from sophon_expressive.e2_model import load_all
    adapter,decoder,aff,hift,config=load_all('cuda')
    # Use the exact original provider teacher initialization order before the
    # independent seed experiment. Release unused model components.
    del adapter,decoder,aff,config
    for module in hift.modules():
        if parametrize.is_parametrized(module,'weight'):
            parametrize.remove_parametrizations(module,'weight')
    eligible=[row for row in teacher['rows'] if row['partition']=='fit' and row['status']=='captured']
    by_style={}
    for row in sorted(eligible,key=lambda row:row['sha256']):
        by_style.setdefault(row['requested_style'],row)
    cases=list(by_style.values())
    args.out.mkdir(mode=0o700)
    write_json(args.out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'memory_mib':args.memory_mib})
    result=[];tables={};repeated={}
    for arm in ('original-init','independent-seed','independent-seed-repeat','alternate-seed'):
        if arm!='original-init':
            deterministic_excitation(hift,SEED+(arm=='alternate-seed'))
        tables[arm]=excitation_hashes(hift)
        if arm=='independent-seed-repeat' and tables[arm]!=tables['independent-seed']:
            raise ValueError('Dedicated excitation seed did not reproduce the table identity')
        for row in cases:
            path=Path(row['feature_file']);original=Path(row['file'])
            if digest(path)!=row['feature_sha256'] or digest(original)!=row['pcm_sha256']:
                raise ValueError('Changed original provider teacher audio or emitted mel')
            mel=load_file(path,device='cuda')['mel'][None].float()
            pcm,_=render(engine,hift,mel,row['vocoder_batches'],np.zeros((mel.shape[-1],2),dtype=np.float32),strength=0.)
            reference=read_pcm(original)
            if len(pcm)!=len(reference):
                raise ValueError('Excitation seed changed the sample clock')
            name=f'{row["id"]}-{arm}';wav=args.out/f'{name}.wav';_wav(wav,pcm)
            exact=pcm==reference
            if arm=='independent-seed':repeated[row['id']]=digest(wav)
            if arm=='independent-seed-repeat' and repeated[row['id']]!=digest(wav):
                raise ValueError('Dedicated excitation seed did not reproduce exact PCM')
            delta=(np.frombuffer(pcm,'<i2').astype(np.float32)-np.frombuffer(reference,'<i2').astype(np.float32))/32768.
            result.append({'id':row['id'],'style':row['requested_style'],'arm':arm,'file':str(wav),'sha256':digest(wav),'samples':len(pcm)//2,
                           'original_teacher_exact':exact,'rms_difference':float(np.sqrt(np.mean(delta**2))),'peak_difference':float(np.abs(delta).max())})
            print(f'render {name} original_exact={exact}',flush=True)
    write_json(args.out/'summary.json',{'scope':'Original teacher model construction seed compared to dedicated excitation generator with same distribution, repeated and alternate seeds. Fixed actual E2 mel and vocoder sample clock on fitting-only styles. Preserve exact identity and waveform variation, no learned change.',
               'teacher_capture_sha256':digest(args.teacher/'capture/summary.json'),'seed':SEED,'excitation_tables':tables,'rows':result})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for name in ('teacher','audit','model','upstream','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--gpu',required=True);cli.add_argument('--memory-mib',type=int,required=True)
    args=cli.parse_args()
    with torch.inference_mode():capture(args)
