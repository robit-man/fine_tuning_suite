"""Isolate source-pitch and low-mel-band contributions to the fitted phase correction."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn.utils import parametrize

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_e2_acoustic_retention import waveform_windows
from fit_opening_codes import reserve_device
from native_hift_replay import pcm16_bytes
from native_hift_source import prepare_native_source, render_native_source
from probe_native_causal_decoder_batches import read_pcm
from render_native_e2_packet_residual import corrected
from render_native_e2_supervised_flow import SEED
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav

ARMS = ('phase-half-fixed-source','phase-low-four-fixed-source')


def load(path):
    return read_pinned(path,digest(path))


def register(previous,phase,out):
    base=load(previous/'base/summary.json')
    residual=load(phase/'score/phase-residual.json')
    source=load(phase/'capture/summary.json')
    if residual['fitting_capture_sha256']!=digest(phase/'capture/summary.json') or any(
            row['partition']!='fit' for row in source['rows']):
        raise ValueError('Phase template lacks fitting-only provenance')
    rows=[row for row in base['rows'] if 'default-voice' in row['group']]
    if len(rows)!=78:
        raise ValueError('Diagnostic requires all existing 78 default-voice controls')
    out.mkdir(exist_ok=True)
    write_json(out/'registration.json',{'scope':'Fitting-derived common phase feature correction with original pitch/phase source held. Compare half-strength all-band residual and full-strength first-four-mel-band residual on all existing default clone fitting diagnostics and internal cases. Physical, source identity and word gate evaluation remains separate from full multi-voice qualification.',
        'registration_sha256':base['registration_sha256'],'baseline_capture_sha256':digest(previous/'base/summary.json'),
        'phase_score_sha256':digest(phase/'score/phase-residual.json'),'template_sha256':residual['template_sha256'],
        'rows':rows})
    write_json(out/'qualification-contract.json',{'method':'phase-template','arms':ARMS,'scope':'Prospective default-voice source-pitch isolation diagnostic'})


def capture(args):
    root,phase=args.root,args.phase
    registration=load(root/'registration.json')
    score=read_pinned(phase/'score/phase-residual.json',registration['phase_score_sha256'])
    path=phase/'score/fitting-phase-residual.npz'
    if digest(path)!=registration['template_sha256'] or score['template_sha256']!=registration['template_sha256']:
        raise ValueError('Frozen fitting-only template changed')
    audit=load(args.audit)
    if _verified_sources(args.upstream,audit['source_revision'])!=audit['upstream_sources']:
        raise ValueError('Original native runtime source changed')
    verify_speech_assets(args.model,audit)
    reserve_device(args.gpu,args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model),S220_NT='2',S220_HIFT_FOLD='1',
        S220_E2B_ALL='1',E2V2_KVC='1',E2V2_CFG='0',E2V2_OUT_GAIN='0.5',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    torch.manual_seed(SEED)
    sys.path.insert(0,str(args.upstream));sys.path.insert(0,str(args.upstream/'sophon_expressive'))
    import engine220
    from sophon_expressive.e2_model import load_all
    adapter,decoder,aff,hift,config=load_all('cuda')
    if config['soft_g']!=0:
        raise ValueError('Original native hard-code path changed')
    del adapter,decoder,aff
    for module in hift.modules():
        if parametrize.is_parametrized(module,'weight'):
            parametrize.remove_parametrizations(module,'weight')
    prepare_native_source(hift)
    template=torch.from_numpy(np.load(path)['all'].astype(np.float32)).cuda()[None]
    low=template.clone()
    low[:,4:]=0.
    for arm in ARMS:
        (root/arm/'audio').mkdir(parents=True)
        (root/arm/'features').mkdir()
    write_json(root/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'memory_mib':args.memory_mib})
    results={arm:[] for arm in ARMS}
    def fingerprint(value):
        return sha256(value.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
    for row in registration['rows']:
        path=Path(row['mel_file']);original=Path(row['file'])
        if digest(path)!=row['mel_sha256'] or digest(original)!=row['sha256']:
            raise ValueError('Original default-voice control waveform changed')
        data=load_file(path,device='cuda');mel=data['mel'].reshape(1,80,-1)
        windows=waveform_windows(hift,mel.shape[-1],mel.device)
        pitch=[];excitation=[]
        pristine=render_native_source(hift,mel,windows,observe_pitch=lambda _,t:pitch.append(fingerprint(t)),
                                      observe_excitation=lambda _,t:excitation.append(fingerprint(t)))
        if pcm16_bytes(pristine)!=read_pcm(original):
            raise ValueError(f'Original native default wave failed exact binding: {row["id"]}')
        for arm,profile,scale in ((ARMS[0],template,.5),(ARMS[1],low,1.)):
            candidate=corrected(mel,profile,scale)
            actual_pitch=[];actual_source=[]
            audio=render_native_source(hift,candidate,windows,pitch_reference=mel,
                observe_pitch=lambda _,t:actual_pitch.append(fingerprint(t)),
                observe_excitation=lambda _,t:actual_source.append(fingerprint(t)))
            if actual_pitch!=pitch or actual_source!=excitation:
                raise ValueError('Original pitch or absolute phase excitation was not retained exactly')
            pcm=pcm16_bytes(audio)
            if len(pcm)!=row['samples']*2:
                raise ValueError('Source-locked mel correction changed waveform duration')
            dest=root/arm/'audio'/f'{row["id"]}.wav'
            features=root/arm/'features'/f'{row["id"]}.safetensors'
            _wav(dest,pcm)
            save_file({'mel':candidate[0].cpu().contiguous(),'codes':data['codes'].cpu().contiguous()},str(features))
            results[arm].append({**row,'arm':arm,'file':str(dest),'sha256':digest(dest),'mel_file':str(features),
                'mel_sha256':digest(features),'baseline_pcm_reproduced':True,'source_pitch_exact':True,
                'source_excitation_exact':True})
        print(f'render {len(results[ARMS[0]])}/{len(registration["rows"])} {row["group"]} {row["id"]}',flush=True)
    for arm in ARMS:
        write_json(root/arm/'summary.json',{'scope':'Actual original-level default voice PCM, with exact original pitch and excitation in every causal window; baseline reproduced before both corrections.',
            'registration_sha256':digest(root/'registration.json'),'arm':arm,'rows':results[arm]})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','capture'))
    for name in ('previous','phase','out','root','model','audit','upstream'):cli.add_argument('--'+name,type=Path)
    cli.add_argument('--gpu');cli.add_argument('--memory-mib',type=int)
    args=cli.parse_args()
    if args.mode=='register':register(args.previous,args.phase,args.out)
    else:
        with torch.no_grad():capture(args)
