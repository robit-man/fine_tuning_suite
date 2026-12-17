"""Complete the full native multi-voice test of the fitted low-band phase correction."""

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
from fit_opening_codes import reserve_device
from native_hift_replay import pcm16_bytes
from native_hift_source import prepare_native_source, render_native_source
from probe_native_causal_decoder_batches import read_pcm
from render_native_e2_packet_residual import corrected
from render_native_e2_supervised_flow import SEED
from reuse_e2_flow_baseline import reuse
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav

ARM='phase-low-four-fixed-source'


def load(path):
    return read_pinned(path,digest(path))


def register(previous,phase,diagnostic,out):
    reg=load(previous/'registration.json')
    base=load(previous/'base/summary.json')
    fit=load(phase/'score/phase-residual.json')
    probe=load(diagnostic/'registration.json')
    if (probe['template_sha256']!=fit['template_sha256']
            or probe['baseline_capture_sha256']!=digest(previous/'base/summary.json')):
        raise ValueError('Fixed source diagnostic inputs changed')
    archived=load(diagnostic/ARM/'summary.json')
    known={row['id']:row for row in base['rows']}
    expected={row['id'] for row in reg['rows'] if 'default-voice' in row['group']}
    if set(row['id'] for row in archived['rows'])!=expected or len(archived['rows'])!=len(expected):
        raise ValueError('All prior default-voice diagnostic render rows must be reused')
    for row in probe['rows']:
        before=known[row['id']]
        if row['sha256']!=before['sha256'] or row['mel_sha256']!=before['mel_sha256']:
            raise ValueError('Original source diagnostic baseline differs from full panel')
    for row in archived['rows']:
        if not all(row[k] for k in ('baseline_pcm_reproduced','source_pitch_exact','source_excitation_exact')):
            raise ValueError('Cannot reuse an unverified original-source correction')
        if digest(Path(row['file']))!=row['sha256'] or digest(Path(row['mel_file']))!=row['mel_sha256']:
            raise ValueError('Previous actual source-lock diagnostic output changed')
    out.mkdir(exist_ok=True)
    (out/'registration.json').write_bytes((previous/'registration.json').read_bytes())
    reuse(previous,out)
    write_json(out/'qualification-contract.json',{'scope':'Expanded actual native low-four-mel-band fitting-derived phase correction with original source F0 and excitation fixed exactly. All 78 already rendered default cases reused; render every remaining 202 held same-voice input. Keep the original strict word and identity qualification unchanged.',
        'arm':ARM,'method':'phase-template','scale':1.,'band_count':4,'original_source_locked':True,
        'registration_sha256':digest(out/'registration.json'),'baseline_sha256':digest(out/'base/summary.json'),
        'phase_score_sha256':digest(phase/'score/phase-residual.json'),'template_sha256':fit['template_sha256'],
        'diagnostic_capture_sha256':digest(diagnostic/ARM/'summary.json'),'reused_candidate_cases':len(archived['rows'])})


def capture(args):
    root,phase=args.root,args.phase
    selection=load(root/'qualification-contract.json')
    registration=read_pinned(root/'registration.json',selection['registration_sha256'])
    base=read_pinned(root/'base/summary.json',selection['baseline_sha256'])
    diagnostic=read_pinned(args.diagnostic/ARM/'summary.json',selection['diagnostic_capture_sha256'])
    reused={row['id']:row for row in diagnostic['rows']}
    read_pinned(phase/'score/phase-residual.json',selection['phase_score_sha256'])
    path=phase/'score/fitting-phase-residual.npz'
    if digest(path)!=selection['template_sha256']:
        raise ValueError('Fitting-only packet phase template changed')
    audit=load(args.audit)
    if _verified_sources(args.upstream,audit['source_revision'])!=audit['upstream_sources']:
        raise ValueError('Original native HiFT sources changed')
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
        raise ValueError('Expected original native hard speech-code path')
    del adapter,decoder,aff
    for module in hift.modules():
        if parametrize.is_parametrized(module,'weight'):
            parametrize.remove_parametrizations(module,'weight')
    prepare_native_source(hift)
    low=torch.from_numpy(np.load(path)['all'].astype(np.float32)).cuda()[None]
    low[:,4:]=0.
    out=root/ARM
    out.mkdir(mode=0o700);(out/'audio').mkdir();(out/'features').mkdir()
    write_json(out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'memory_mib':args.memory_mib})
    rows=[];new_count=0
    def fingerprint(value):
        return sha256(value.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
    for row in base['rows']:
        if row['id'] in reused:
            old=reused[row['id']]
            if (digest(Path(old['file']))!=old['sha256'] or digest(Path(old['mel_file']))!=old['mel_sha256']
                    or not all(old[k] for k in ('baseline_pcm_reproduced','source_pitch_exact','source_excitation_exact'))):
                raise ValueError('Previously verified actual default waveform changed')
            rows.append({**old,'reused_diagnostic_capture':True})
            continue
        source=Path(row['mel_file']);wave=Path(row['file'])
        if digest(source)!=row['mel_sha256'] or digest(wave)!=row['sha256']:
            raise ValueError('Original measured baseline control changed')
        data=load_file(source,device='cuda')
        mel=data['mel'].reshape(1,80,-1)
        windows=waveform_windows(hift,mel.shape[-1],mel.device)
        pitch=[];excitation=[]
        original=render_native_source(hift,mel,windows,observe_pitch=lambda _,t:pitch.append(fingerprint(t)),
                                     observe_excitation=lambda _,t:excitation.append(fingerprint(t)))
        if pcm16_bytes(original)!=read_pcm(wave):
            raise ValueError(f'Original causal native PCM control failed: {row["id"]}')
        candidate=corrected(mel,low,1.)
        actual_pitch=[];actual_source=[]
        torch.cuda.synchronize();start=perf_counter()
        audio=render_native_source(hift,candidate,windows,pitch_reference=mel,
            observe_pitch=lambda _,t:actual_pitch.append(fingerprint(t)),
            observe_excitation=lambda _,t:actual_source.append(fingerprint(t)))
        torch.cuda.synchronize();elapsed=perf_counter()-start
        pcm=pcm16_bytes(audio)
        if actual_pitch!=pitch or actual_source!=excitation or len(pcm)!=row['samples']*2:
            raise ValueError('Fixed original source or native PCM sample clock changed')
        dest=out/'audio'/f'{row["id"]}.wav';_wav(dest,pcm)
        features=out/'features'/f'{row["id"]}.safetensors'
        save_file({'mel':candidate[0].cpu().contiguous(),'codes':data['codes'].cpu().contiguous()},str(features))
        rows.append({**row,'arm':ARM,'file':str(dest),'sha256':digest(dest),'mel_file':str(features),
            'mel_sha256':digest(features),'baseline_pcm_reproduced':True,'source_pitch_exact':True,
            'source_excitation_exact':True,'render_s':elapsed})
        new_count+=1
        print(f'render {new_count}/{len(base["rows"])-len(reused)} {row["group"]} {row["id"]}',flush=True)
    if {row['id'] for row in rows}!={row['id'] for row in registration['rows']} or len(rows)!=len(registration['rows']):
        raise ValueError('Full source-lock multi-voice panel is incomplete')
    write_json(out/'summary.json',{'scope':'Actual original-level native causal HiFT full evaluation panel, fitting-derived low-four phase residual with identical original pitch/excitation in every causal window. Prior exact default diagnostic controls reused.',
        'registration_sha256':digest(root/'registration.json'),'qualification_contract_sha256':digest(root/'qualification-contract.json'),
        'checkpoint_sha256':selection['template_sha256'],'arm':ARM,'reused_cases':len(reused),'new_cases':new_count,'rows':rows})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','capture'))
    for name in ('previous','phase','diagnostic','out','root','model','audit','upstream'):cli.add_argument('--'+name,type=Path)
    cli.add_argument('--gpu');cli.add_argument('--memory-mib',type=int)
    args=cli.parse_args()
    if args.mode=='register':register(args.previous,args.phase,args.diagnostic,args.out)
    else:
        with torch.no_grad():capture(args)
