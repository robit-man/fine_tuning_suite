"""Test a fitting-derived, zero-mean native phase residual on actual original HiFT PCM."""

from argparse import ArgumentParser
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
from fit_opening_codes import reserve_device
from native_hift_replay import pcm16_bytes
from native_hift_source import prepare_native_source, render_native_source
from probe_native_causal_decoder_batches import read_pcm
from render_native_e2_supervised_flow import SEED
from reuse_e2_flow_baseline import reuse
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav


def load(path):
    return read_pinned(path,digest(path))


def register(previous, phase, out, arm):
    fit=load(phase/'score/phase-residual.json')
    if fit['fitting_capture_sha256']!=digest(phase/'capture/summary.json'):
        raise ValueError('Phase template does not bind the fitting-only actual mel capture')
    capture=load(phase/'capture/summary.json')
    if any(row['partition']!='fit' for row in capture['rows']):
        raise ValueError('Phase template includes nonfitting audio')
    out.mkdir(exist_ok=True)
    (out/'registration.json').write_bytes((previous/'registration.json').read_bytes())
    reuse(previous,out)
    write_json(out/'qualification-contract.json',{
        'scope':'A prospective fixed common packet-phase feature ablation estimated only on admitted fitting voices, with exact original-level baseline and actual native HiFT source regeneration. Complete per-band mean-preserving phase correction, independent held words, CAM++, ECAPA, causal packet modulation and waveform quality.',
        'arm':arm,'method':'phase-template','scale':{'phase-half':.5,'phase-full':1.}[arm],
        'registration_sha256':digest(out/'registration.json'),'phase_score_sha256':digest(phase/'score/phase-residual.json'),
        'template_sha256':fit['template_sha256'],'previous_render_sha256':digest(previous/'render-evidence.sha256'),
        'baseline_sha256':digest(out/'base/summary.json'),
    })


def corrected(mel,template,scale):
    # Retain every original packet's per-band average including a potentially
    # partial ending packet. The shared relative phase shape is fitting-only.
    parts=[]
    for chunk in mel.split(16,dim=-1):
        bias=template[...,:chunk.shape[-1]]
        bias=bias-bias.mean(-1,keepdim=True)
        parts.append(chunk-scale*bias)
    return torch.cat(parts,dim=-1)


def capture(args):
    root,phase=args.root,args.phase
    selection=load(root/'qualification-contract.json')
    registration=read_pinned(root/'registration.json',selection['registration_sha256'])
    baseline=read_pinned(root/'base/summary.json',selection['baseline_sha256'])
    score=read_pinned(phase/'score/phase-residual.json',selection['phase_score_sha256'])
    template_path=phase/'score/fitting-phase-residual.npz'
    if digest(template_path)!=selection['template_sha256'] or score['template_sha256']!=selection['template_sha256']:
        raise ValueError('Frozen fitting-only phase template changed')
    audit=load(args.audit)
    if _verified_sources(args.upstream,audit['source_revision'])!=audit['upstream_sources']:
        raise ValueError('Original native HiFT/runtime sources changed')
    verify_speech_assets(args.model,audit)
    reserve_device(args.gpu,args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model),S220_NT='2',S220_HIFT_FOLD='1',
        S220_E2B_ALL='1',E2V2_KVC='1',E2V2_CFG='0',E2V2_OUT_GAIN='0.5',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    torch.manual_seed(SEED)
    sys.path.insert(0,str(args.upstream));sys.path.insert(0,str(args.upstream/'sophon_expressive'))
    # Load in exactly the original native renderer order so the frozen
    # random excitation tables reproduce every original baseline PCM.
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
    template=torch.from_numpy(np.load(template_path)['all'].astype(np.float32)).cuda()[None]
    if template.shape!=(1,80,16) or not torch.isfinite(template).all():
        raise ValueError('Incorrect fixed packet-phase mel geometry')
    if {row['id'] for row in baseline['rows']}!={row['id'] for row in registration['rows']}:
        raise ValueError('Original actual baseline comparison incomplete')
    arm=selection['arm'];out=root/arm
    out.mkdir(mode=0o700);(out/'audio').mkdir();(out/'features').mkdir()
    write_json(out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'memory_mib':args.memory_mib})
    rows=[]
    for row in baseline['rows']:
        baseline_mel=Path(row['mel_file']);baseline_wav=Path(row['file'])
        if digest(baseline_mel)!=row['mel_sha256'] or digest(baseline_wav)!=row['sha256']:
            raise ValueError('Original actual baseline mel or PCM changed')
        data=load_file(baseline_mel,device='cuda')
        mel=data['mel'].reshape(1,80,-1)
        windows=waveform_windows(hift,mel.shape[-1],mel.device)
        pristine=render_native_source(hift,mel,windows)
        if pcm16_bytes(pristine)!=read_pcm(baseline_wav):
            raise ValueError(f'Original causal HiFT exact PCM control failed for {row["id"]}')
        updated=corrected(mel,template,selection['scale'])
        torch.cuda.synchronize();start=perf_counter()
        waveform=render_native_source(hift,updated,windows)
        torch.cuda.synchronize();elapsed=perf_counter()-start
        pcm=pcm16_bytes(waveform)
        if len(pcm)!=row['samples']*2 or not torch.isfinite(waveform).all():
            raise ValueError('Fitting-derived phase replay changed the original sample clock')
        dest=out/'audio'/f'{row["id"]}.wav';_wav(dest,pcm)
        features=out/'features'/f'{row["id"]}.safetensors'
        save_file({'mel':updated[0].cpu().contiguous(),'codes':data['codes'].cpu().contiguous()},str(features))
        rows.append({**row,'arm':arm,'file':str(dest),'sha256':digest(dest),'mel_file':str(features),
            'mel_sha256':digest(features),'original_source_pcm_exact':False,'baseline_pcm_reproduced':True,
            'render_s':elapsed})
        print(f'render {len(rows)}/{len(baseline["rows"])} {row["group"]} {row["id"]}',flush=True)
    write_json(out/'summary.json',{'scope':'Actual original causal HiFT replay on shared measured fitting-only mean-preserving packet phase template. Every original baseline PCM independently reproduced before modification.',
        'registration_sha256':digest(root/'registration.json'),'qualification_contract_sha256':digest(root/'qualification-contract.json'),
        'checkpoint_sha256':selection['template_sha256'],'arm':arm,'rows':rows})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','capture'))
    for name in ('previous','phase','out','root','audit','model','upstream'):cli.add_argument('--'+name,type=Path)
    cli.add_argument('--arm',choices=('phase-half','phase-full'))
    cli.add_argument('--gpu');cli.add_argument('--memory-mib',type=int)
    args=cli.parse_args()
    if args.mode=='register':register(args.previous,args.phase,args.out,args.arm)
    else:
        # The original source predictor must be promoted before inference mode
        # creates tensors, as in the verified differentiable native path.
        with torch.no_grad():capture(args)
