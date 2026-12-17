"""Qualify the fitted causal phase amplitude through the original native HiFT source."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os
import sys
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn.utils import parametrize

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_e2_acoustic_retention import waveform_windows
from fit_native_e2_phase_amplitude import amplitudes, center
from fit_opening_codes import reserve_device
from native_hift_replay import pcm16_bytes
from native_hift_source import prepare_native_source, render_native_source
from probe_native_causal_decoder_batches import read_pcm
from render_native_e2_supervised_flow import SEED
from reuse_e2_flow_baseline import reuse
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav

ARM='phase-adaptive-fixed-source'


def load(path):
    return read_pinned(path,digest(path))


def register(previous,fit,out):
    measured=load(fit/'fit/summary.json')
    model=fit/'fit/phase-amplitude.npz'
    if digest(model)!=measured['model_sha256']:
        raise ValueError('Fitting-only phase amplitude weights changed')
    if not all(value['adaptive_mse']<value['fixed_mse'] for value in measured['cross_fitting'].values()):
        raise ValueError('Require better out-of-fitting-speaker measured mel error across all source groups')
    previous_registration=load(previous/'registration.json')
    out.mkdir(exist_ok=True)
    (out/'registration.json').write_bytes((previous/'registration.json').read_bytes())
    reuse(previous,out)
    write_json(out/'qualification-contract.json',{
        'scope':'Fitting-only learned bounded causal low-four-band phase amplitude, original native pitch and excitation held exactly. Whole original registered internal and diagnostic panel; independent dual-ASR, source identity, peak and quality checks unchanged.',
        'arm':ARM,'method':'phase-template','original_source_locked':True,'band_count':4,'adaptive':True,
        'registration_sha256':digest(out/'registration.json'), 'baseline_sha256':digest(out/'base/summary.json'),
        'fit_score_sha256':digest(fit/'fit/summary.json'),'weights_sha256':measured['model_sha256'],
        'cases':len(previous_registration['rows'])})


def correction(mel,model):
    result=mel.clone()
    strengths=[]
    for start in range(0,mel.shape[-1],16):
        packet=mel[...,start:start+16]
        size=packet.shape[-1]
        template=center(model['template'][...,:size])
        if size==1:
            strength=0.
        else:
            local={**model,'template':template}
            strength=float(amplitudes(packet.detach().cpu().numpy().astype(np.float64),local)[0])
        result[:,:4,start:start+size]-=torch.from_numpy(template).to(mel)[None]*strength
        strengths.append(strength)
    if not torch.equal(result[:,4:],mel[:,4:]):
        raise ValueError('Adaptive phase correction touched protected higher mel bands')
    return result,strengths


def capture(args):
    root,fit=args.root,args.fit
    selection=load(root/'qualification-contract.json')
    registration=read_pinned(root/'registration.json',selection['registration_sha256'])
    base=read_pinned(root/'base/summary.json',selection['baseline_sha256'])
    read_pinned(fit/'fit/summary.json',selection['fit_score_sha256'])
    weights=fit/'fit/phase-amplitude.npz'
    if digest(weights)!=selection['weights_sha256']:
        raise ValueError('Adaptive phase checkpoint changed')
    model=dict(np.load(weights))
    if model['template'].shape!=(4,16) or not all(np.isfinite(value).all() for value in model.values()):
        raise ValueError('Adaptive phase model geometry or values changed')
    audit=load(args.audit)
    if _verified_sources(args.upstream,audit['source_revision'])!=audit['upstream_sources']:
        raise ValueError('Original native HiFT sources changed')
    verify_speech_assets(args.model,audit)
    reserve_device(args.gpu,args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model),S220_NT='2',S220_HIFT_FOLD='1',S220_E2B_ALL='1',
        E2V2_KVC='1',E2V2_CFG='0',E2V2_OUT_GAIN='0.5',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    torch.manual_seed(SEED)
    sys.path.insert(0,str(args.upstream));sys.path.insert(0,str(args.upstream/'sophon_expressive'))
    import engine220
    from sophon_expressive.e2_model import load_all
    adapter,decoder,aff,hift,config=load_all('cuda')
    if config['soft_g']!=0:
        raise ValueError('Expected original hard speech-code path')
    del adapter,decoder,aff
    for module in hift.modules():
        if parametrize.is_parametrized(module,'weight'):
            parametrize.remove_parametrizations(module,'weight')
    prepare_native_source(hift)
    out=root/ARM
    out.mkdir(mode=0o700);(out/'audio').mkdir();(out/'features').mkdir()
    write_json(out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'memory_mib':args.memory_mib})
    rows=[]
    def fingerprint(tensor):
        return sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
    for index,row in enumerate(base['rows'],1):
        source,original=Path(row['mel_file']),Path(row['file'])
        if digest(source)!=row['mel_sha256'] or digest(original)!=row['sha256']:
            raise ValueError('Original baseline PCM or mel changed')
        data=load_file(source,device='cuda')
        mel=data['mel'].reshape(1,80,-1)
        windows=waveform_windows(hift,mel.shape[-1],mel.device)
        pitch=[];excitation=[]
        stock=render_native_source(hift,mel,windows,observe_pitch=lambda _,t:pitch.append(fingerprint(t)),
            observe_excitation=lambda _,t:excitation.append(fingerprint(t)))
        if pcm16_bytes(stock)!=read_pcm(original):
            raise ValueError('Original native causal replay differs from baseline PCM')
        candidate,strengths=correction(mel,model)
        actual_pitch=[];actual_excitation=[]
        torch.cuda.synchronize();start=perf_counter()
        audio=render_native_source(hift,candidate,windows,pitch_reference=mel,
            observe_pitch=lambda _,t:actual_pitch.append(fingerprint(t)),
            observe_excitation=lambda _,t:actual_excitation.append(fingerprint(t)))
        torch.cuda.synchronize();elapsed=perf_counter()-start
        pcm=pcm16_bytes(audio)
        if pitch!=actual_pitch or excitation!=actual_excitation or len(pcm)!=row['samples']*2:
            raise ValueError('Adaptive correction changed original pitch, excitation or emitted sample clock')
        dest=out/'audio'/f'{row["id"]}.wav';_wav(dest,pcm)
        features=out/'features'/f'{row["id"]}.safetensors'
        save_file({'mel':candidate[0].cpu().contiguous(),'codes':data['codes'].cpu().contiguous()},str(features))
        rows.append({**row,'arm':ARM,'file':str(dest),'sha256':digest(dest),'mel_file':str(features),'mel_sha256':digest(features),
            'baseline_pcm_reproduced':True,'source_pitch_exact':True,'source_excitation_exact':True,
            'packet_amplitude_mean':float(np.mean(strengths)),'packet_amplitudes':strengths,'render_s':elapsed})
        print(f'render {index}/{len(base["rows"])} {row["group"]} {row["id"]}',flush=True)
    if len(rows)!=len(registration['rows']) or {row['id'] for row in rows}!={row['id'] for row in registration['rows']}:
        raise ValueError('Full adaptive actual multi-voice panel incomplete')
    write_json(out/'summary.json',{'scope':'Actual original-level causal native PCM, fitting-only adaptive phase amplitude and exactly preserved original source under all 280 original registered input conditions.',
        'registration_sha256':digest(root/'registration.json'),'qualification_contract_sha256':digest(root/'qualification-contract.json'),
        'checkpoint_sha256':selection['weights_sha256'],'arm':ARM,'rows':rows})


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('register','capture'))
    for name in ('previous','fit','out','root','audit','model','upstream'):
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--gpu');parser.add_argument('--memory-mib',type=int)
    args=parser.parse_args()
    if args.mode=='register':register(args.previous,args.fit,args.out)
    else:
        with torch.no_grad():capture(args)
