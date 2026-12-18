"""Independently measure matched source grain and direct native default texture."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from audit_chunk_seams import pcm16
from audit_hift_reference_grain import nearest
from audit_opening_breath import digest,read_pinned,write_json
from audit_voiced_grain import inventory,window
from prepare_native_waveform_texture_targets import stable_voicing
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.native_texture_loss import RATE,HOP,frame_rms,matched_texture_losses,periodic_correlation,spectral_texture


def load(path):return read_pinned(path,digest(path))


def run(root):
    verify_manifest(root/'render-evidence.sha256')
    contract=load(root/'qualification-contract.json');registration=read_pinned(root/'registration.json',contract['evaluation_registration_sha256'])
    original=read_pinned(root/contract['approved_arm']/'summary.json',contract['approved_sha256']);candidate=load(root/contract['arm']/'summary.json')
    before={row['id']:row for row in original['rows']};after={row['id']:row for row in candidate['rows']}
    if before.keys()!=after.keys() or len(before)!=len(registration['rows']):raise ValueError('Incomplete frozen native texture members')
    torch.set_num_threads(2);results=[];groups=defaultdict(list)
    with torch.no_grad():
        for row in registration['rows']:
            name=row['id'];base,new=before[name],after[name];same=row['mode']=='same-voice'
            if not new['original_approved_replay_exact'] or not new['original_pitch_exact']:raise ValueError('Original native production PCM or pitch not verified')
            base_pcm=torch.from_numpy(pcm16(Path(base['file']),base['sha256']).copy()).float()
            target_pcm=torch.from_numpy(pcm16(Path(row['source']),row['source_sha256']).copy()).float() if same else base_pcm
            target_pcm=F.pad(target_pcm,(0,max(0,base_pcm.numel()-target_pcm.numel())))[:base_pcm.numel()]
            base_info=inventory(Path(base['file']),base['sha256']);reference=inventory(Path(row['source']),row['source_sha256']) if same else base_info
            n=(base_pcm.numel()+HOP-1)//HOP;clock=np.arange(n)*HOP/RATE
            a=nearest(base_info['pitch_times'],base_info['pitch'],clock,0.);b=nearest(reference['pitch_times'],reference['pitch'],clock,0.)
            a_level,b_level=frame_rms(base_pcm),frame_rms(target_pcm)
            active=(a_level>=max(1e-5,.015*float(a_level.max())))&(b_level>=max(1e-5,.015*float(b_level.max())))
            voiced=torch.from_numpy(stable_voicing(a)&stable_voicing(b))&active;mask=voiced|(torch.from_numpy((a<75.)&(b<75.))&active)
            pitch=torch.tensor(a,dtype=torch.float32);target_pitch=torch.tensor(b,dtype=torch.float32)
            target_texture=spectral_texture(target_pcm);periodicity=periodic_correlation(target_pcm,target_pitch)
            reference_hnr=window(reference,0.,reference['duration_s']);arms={}
            for arm,item in [('approved',base),('candidate',new)]:
                audio=base_pcm if arm=='approved' else torch.from_numpy(pcm16(Path(item['file']),item['sha256']).copy()).float()
                if audio.numel()!=base_pcm.numel():raise ValueError('Actual candidate PCM clock changed')
                spectral,harmonic=matched_texture_losses(audio,pitch,target_texture,periodicity,mask,voiced)
                actual=base_info if arm=='approved' else inventory(Path(item['file']),item['sha256']);hnr=window(actual,0.,actual['duration_s'])
                arms[arm]={'spectral':float(spectral) if mask.any() else None,'periodicity':float(harmonic) if voiced.any() else None,
                    'hnr_absolute_error_db':abs(hnr['hnr_median_db']-reference_hnr['hnr_median_db']) if hnr and reference_hnr else None}
            result={'id':name,'partition':row['partition'],'group':row['group'],'reference':'same-voice-authentic' if same else 'original-approved',
                'approved_sha256':base['sha256'],'candidate_sha256':new['sha256'],'stable_voiced_frames':int(voiced.sum()),'texture_frames':int(mask.sum()),'arms':arms}
            results.append(result);groups[row['partition']+'/'+row['group']].append(result)
            print(f'texture {len(results)}/{len(registration["rows"])} {name}',flush=True)
    summary={}
    for key,items in groups.items():
        summary[key]={'cases':len(items)}
        for arm in ('approved','candidate'):
            summary[key][arm]={}
            for name in ('spectral','periodicity','hnr_absolute_error_db'):
                values=[row['arms'][arm][name] for row in items if row['arms'][arm][name] is not None]
                summary[key][arm][name]={'cases':len(values),'mean':mean(values) if values else None}
    matched=[value for key,value in summary.items() if key.startswith('internal-calibration/') and key.endswith('same-voice')]
    gates={name+'_source_error_improved':mean(value['candidate'][name]['mean'] for value in matched)<mean(value['approved'][name]['mean'] for value in matched)
           for name in ('spectral','periodicity','hnr_absolute_error_db')}
    write_json(root/'held-texture.json',{'scope':'Independent frozen actual production matched-source waveform spectral texture, supported periodicity and Praat HNR. '
        'Default-voice cases use original approved PCM as their paired protection reference. Historical fitted cases remain separate. Perceptual grain qualification separate.',
        'render_evidence_sha256':digest(root/'render-evidence.sha256'),'summary':summary,'same_voice_texture_gates':gates,'rows':results})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--root',type=Path,required=True);run(cli.parse_args().root)
