"""Build realizable, word- and identity-preserving native stock rehearsal targets."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys
import wave

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn.utils import parametrize

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from fit_native_e2_acoustic_retention import waveform_windows
from fit_opening_codes import reserve_device
from native_hift_replay import pcm16_bytes
from native_hift_source import prepare_native_source, render_native_source
from probe_native_causal_decoder_batches import read_pcm
from render_native_e2_adaptive_phase import correction, load
from render_native_e2_supervised_flow import SEED
from score_e2_word_progress import verify_manifest
from score_native_audibility import measures
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav


ARMS = {'phase-native-half': .5, 'phase-native-full': 1.}


def register(args):
    original = load(args.fit/'registration.json')
    measured = load(args.phase/'fit/summary.json')
    weights = args.phase/'fit/phase-amplitude.npz'
    if digest(weights) != measured['model_sha256']:
        raise ValueError('Fitting-derived phase correction weights changed')
    rows = [row for row in original['rows'] if row['partition']=='fit' and row['mode']!='same-voice']
    if not rows or any(row['mode'] not in ('default-code','native-history') for row in rows):
        raise ValueError('Expected original fitting-only native stock sources')
    args.out.mkdir(exist_ok=True)
    (args.out/'base').mkdir()
    register_rows=[]
    for row in rows:
        file = Path(row['source'])
        mel_file = Path(row['target_file'])
        if digest(file)!=row['source_sha256'] or digest(mel_file)!=row['target_sha256']:
            raise ValueError('Native fitting source changed')
        with wave.open(str(file),'rb') as stream:
            if (stream.getframerate(),stream.getnchannels(),stream.getsampwidth())!=(24000,1,2):
                raise ValueError('Expected original native mono PCM16')
            samples=stream.getnframes()
        register_rows.append({**row,'group':'native-default-voice','arm':'base','file':str(file),'sha256':row['source_sha256'],
            'mel_file':str(mel_file),'mel_sha256':row['target_sha256'],'samples':samples})
    write_json(args.out/'registration.json',{'scope':'Fitting-only native stock sources. Test realizable low-band phase amplitude teacher variants on the actual native pitch and causal HiFT path; preserve independent held sets.',
        'original_registration_sha256':digest(args.fit/'registration.json'),'rows':register_rows})
    write_json(args.out/'base/summary.json',{'scope':'Exact existing original fitting-native stock PCM/mel, no new rendering.',
        'registration_sha256':digest(args.out/'registration.json'),'arm':'base','rows':register_rows})
    write_json(args.out/'qualification-contract.json',{'scope':'Fitting target admission only. Retain actual original stock words, final anchors and paired speaker identity, reduce packet modulation, no peaks. Native pitch predictor runs on candidate mel, making accepted targets realizable without source-lock side information.',
        'method':'phase-template','arm':'stock-repair','arms':ARMS,'registration_sha256':digest(args.out/'registration.json'),
        'baseline_sha256':digest(args.out/'base/summary.json'),'fit_score_sha256':digest(args.phase/'fit/summary.json'),'weights_sha256':digest(weights)})


def capture(args):
    root=args.out
    selection=load(root/'qualification-contract.json')
    registration=read_pinned(root/'registration.json',selection['registration_sha256'])
    base=read_pinned(root/'base/summary.json',selection['baseline_sha256'])
    read_pinned(args.phase/'fit/summary.json',selection['fit_score_sha256'])
    weights=args.phase/'fit/phase-amplitude.npz'
    if digest(weights)!=selection['weights_sha256']:
        raise ValueError('Fitting-derived adaptive phase weights changed')
    model=dict(np.load(weights))
    audit=load(args.audit)
    if _verified_sources(args.upstream,audit['source_revision'])!=audit['upstream_sources']:
        raise ValueError('Original native HiFT sources changed')
    verify_speech_assets(args.model,audit)
    reserve_device(args.gpu,args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model),S220_NT='2',S220_HIFT_FOLD='1',S220_E2B_ALL='1',
        E2V2_KVC='1',E2V2_CFG='0',E2V2_OUT_GAIN='0.5',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    torch.manual_seed(SEED)
    sys.path.insert(0,str(args.upstream))
    sys.path.insert(0,str(args.upstream/'sophon_expressive'))
    from sophon_expressive.e2_model import load_all
    adapter,decoder,aff,hift,config=load_all('cuda')
    if config['soft_g']!=0:
        raise ValueError('Expected original hard speech-code path')
    del adapter,decoder,aff
    for module in hift.modules():
        if parametrize.is_parametrized(module,'weight'):
            parametrize.remove_parametrizations(module,'weight')
    prepare_native_source(hift)
    candidates={arm:[] for arm in ARMS}
    for arm in ARMS:
        (root/arm/'audio').mkdir(parents=True)
        (root/arm/'features').mkdir()
    write_json(root/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'cases':len(base['rows'])})
    for index,row in enumerate(base['rows'],1):
        original=Path(row['file']); source=Path(row['mel_file'])
        if digest(original)!=row['sha256'] or digest(source)!=row['mel_sha256']:
            raise ValueError('Original fitting stock waveform or mel changed')
        data=load_file(source,device='cuda'); mel=data['mel'].reshape(1,80,-1)
        windows=waveform_windows(hift,mel.shape[-1],mel.device)
        raw=render_native_source(hift,mel,windows)
        if pcm16_bytes(raw)!=read_pcm(original):
            raise ValueError(f'Original fitting native stock replay does not reproduce PCM: {row["id"]}')
        repaired,_=correction(mel,model)
        for arm,scale in ARMS.items():
            candidate=mel+(repaired-mel)*scale
            # Do not lock the pitch to stock. Candidate mel and output must
            # actually reproduce through the normal native causal vocoder.
            audio=render_native_source(hift,candidate,windows)
            pcm=pcm16_bytes(audio)
            if len(pcm)!=row['samples']*2:
                raise ValueError('Corrected source changed original emission clock')
            dest=root/arm/'audio'/f'{row["id"]}.wav';_wav(dest,pcm)
            feature=root/arm/'features'/f'{row["id"]}.safetensors'
            values={key:value.cpu().contiguous() for key,value in data.items() if key!='mel'}
            values['mel']=candidate[0].cpu().contiguous()
            save_file(values,str(feature))
            candidates[arm].append({**row,'arm':arm,'file':str(dest),'sha256':digest(dest),'mel_file':str(feature),'mel_sha256':digest(feature),
                'baseline_pcm_reproduced':True,'source_pitch_locked':False,'phase_scale':scale})
        print(f'render {index}/{len(base["rows"])} {row["id"]}',flush=True)
    for arm,rows in candidates.items():
        if len(rows)!=len(registration['rows']):
            raise ValueError('Incomplete fitting stock-repair capture')
        write_json(root/arm/'summary.json',{'scope':'Actual realizable original-level native stock phase-corrected fitting target. Original predictor and causal HiFT; no pitch or excitation side information.',
            'registration_sha256':selection['registration_sha256'],'qualification_contract_sha256':digest(root/'qualification-contract.json'),'arm':arm,'rows':rows})


def admit(args):
    root=args.out
    verify_manifest(root/'render-evidence.sha256')
    verify_manifest(root/'lexical/evidence.sha256')
    verify_manifest(root/'speaker-evidence.sha256')
    reg=load(root/'registration.json')
    original_registration=read_pinned(args.fit/'registration.json',reg['original_registration_sha256'])
    original_rows={row['id']:row for row in original_registration['rows']}
    base={r['id']:r for r in load(root/'base/summary.json')['rows']}
    lexical=load(root/'lexical/decision.json')
    speaker=load(root/'speaker.json')
    plan_pin=digest(root/'lexical/plan.json')
    if lexical['plan_sha256']!=plan_pin or speaker['plan_sha256']!=plan_pin:
        raise ValueError('Independent stock repair word or voice evidence changed')
    word_results={(r['id'],r['arm']):r for r in lexical['rows']}
    voices={(r['id'],r['arm']):r for r in speaker['rows'] if r['reference_type']=='paired-base'}
    captures={arm:{r['id']:r for r in load(root/arm/'summary.json')['rows']} for arm in ARMS}
    selected=[]
    attempts=[]
    for row in reg['rows']:
        key=row['id'];before=base[key]
        original=measures(pcm16(Path(before['file']),before['sha256']),{},words(row['text']))
        accepted=[]
        for arm in ARMS:
            candidate=captures[arm][key]
            word=word_results[key,arm];voice=voices[key,arm]
            if word['source']['sha256']!=before['sha256'] or word['target']['sha256']!=candidate['sha256'] or voice['target_sha256']!=candidate['sha256']:
                raise ValueError('Independent stock repair evidence samples disagree')
            physical=measures(pcm16(Path(candidate['file']),candidate['sha256']),{},words(row['text']))
            old,new=original['packet_modulation_db'],physical['packet_modulation_db']
            gates={'words':word['word_retained'],'final':not (word['source_final_word_supported'] and not word['final_word_supported']),
                   'identity':min(voice['cam'],voice['ecapa'])>=.98,'peak':not (physical['full_scale_samples'] or physical['oversampled_peak_dbfs']>0),
                   'packet':old is not None and new is not None and new<old}
            result={'id':key,'arm':arm,'original_sha256':before['sha256'],'candidate_sha256':candidate['sha256'],
                    'cam':voice['cam'],'ecapa':voice['ecapa'],'baseline_packet_db':old,'packet_db':new,'gates':gates,'accepted':all(gates.values())}
            attempts.append(result)
            if result['accepted']:
                accepted.append((new,arm,candidate))
        original_row=dict(original_rows[key])
        if accepted:
            _,arm,chosen=min(accepted,key=lambda item:(item[0],item[1]))
            original_row.update(original_stock_source=row['source'],original_stock_source_sha256=row['source_sha256'],
                original_stock_target_file=row['target_file'],original_stock_target_sha256=row['target_sha256'],
                source=chosen['file'],source_sha256=chosen['sha256'],target_file=chosen['mel_file'],target_sha256=chosen['mel_sha256'],repair_arm=arm)
        else:
            original_row['repair_arm']='base'
        selected.append(original_row)
    write_json(root/'admission.json',{'scope':'Fitting-only realizable native stock rehearsal repair targets. Admit only actual independent word/anchor/speaker-preserving packet improvement and safe peak. Original stock retained when no candidate qualifies. All fixed held qualification and source condition rules unchanged.',
        'registration_sha256':digest(root/'registration.json'),'criteria':'All original stock word anchors, both paired speaker cosines >=.98, lower measured packet modulation, no peaks',
        'selection_counts':dict(Counter(row['repair_arm'] for row in selected)), 'attempts':attempts,'rows':selected})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('register','capture','admit'))
    for name in ('out','fit','phase','audit','model','upstream'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--gpu');cli.add_argument('--memory-mib',type=int)
    args=cli.parse_args()
    if args.mode=='register':register(args)
    elif args.mode=='admit':admit(args)
    else:
        with torch.no_grad():capture(args)
