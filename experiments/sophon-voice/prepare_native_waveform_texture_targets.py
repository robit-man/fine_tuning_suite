"""Measure matched authentic source texture on every admitted fitting waveform."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from audit_chunk_seams import pcm16
from audit_hift_reference_grain import nearest
from audit_opening_breath import digest, read_pinned, write_json
from audit_voiced_grain import inventory, window
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.native_packet_phase_loss import packet_phase_vector
from training_suite.training.sophon_voice.native_texture_loss import RATE,HOP,frame_rms,periodic_correlation,spectral_texture


BANDS = ((25,110),(110,300))


def register(args):
    verify_manifest(args.capture/'evidence.sha256')
    source = read_pinned(args.capture/'registration.json',digest(args.capture/'registration.json'))
    features = read_pinned(args.capture/'targets.json',digest(args.capture/'targets.json'))
    if features['registration_sha256']!=digest(args.capture/'registration.json'):
        raise ValueError('Original native fitting feature registration changed')
    prepared = {row['id']:row for row in features['rows']}
    if set(prepared)!={row['id'] for row in source['rows']} or any(row['partition']!='fit' for row in source['rows']):
        raise ValueError('Complete fitting-only native source roster required')
    rows=[]
    for row in source['rows']:
        item=prepared[row['id']];original=item['approved_pcm']
        if (item['source_sha256']!=row['source_sha256'] or item['overlap_approved_sha256']!=original['sha256']
                or digest(Path(original['file']))!=original['sha256'] or digest(Path(item['file']))!=item['sha256']):
            raise ValueError('Actual native fitting audio or feature archive changed')
        rows.append({**row,'approved_pcm':original,'mel_file':item['file'],'mel_sha256':item['sha256']})
    args.out.mkdir(mode=0o700,exist_ok=True)
    write_json(args.out/'registration.json',{'scope':'Measure texture and phase on all previously admitted authentic fitting source PCM and exact original native output. '
        'Same-voice source targets use the source waveform, original native rehearsal targets use original approved PCM. '
        'Separate stable jointly voiced and active jointly unvoiced regions, independent pitch/HNR tracker and differentiable matched-source spectral/periodicity targets. '
        'Learn from actual measured population and case residuals, exclude protected sources and operator playback labels from training targets.',
        'capture':str(args.capture),'capture_evidence_sha256':digest(args.capture/'evidence.sha256'),'capture_registration_sha256':digest(args.capture/'registration.json'),
        'counts':dict(Counter(row['kind'] for row in rows)),'rows':rows})
    print({'cases':len(rows),'cohorts':dict(Counter(row['kind'] for row in rows))},flush=True)


def stable_voicing(pitch):
    voiced=pitch>=75.
    steps=np.abs(np.diff(12.*np.log2(np.maximum(pitch,1.))))
    adjacent=voiced[1:]&voiced[:-1]&(steps<=1.5)
    result=np.zeros(len(pitch),dtype=bool)
    if len(pitch)>=5:
        result[2:-2]=adjacent[:-3]&adjacent[1:-2]&adjacent[2:-1]&adjacent[3:]
    return result


def matched_clock(audio,samples):
    return F.pad(audio,(0,max(0,samples-audio.numel())))[:samples]


def phase_features(audio):
    measured=[packet_phase_vector(audio,band) for band in BANDS]
    return torch.stack([value if value is not None else audio.new_zeros(2) for value in measured]),torch.tensor([value is not None for value in measured])


def capture(args):
    import parselmouth
    plan=read_pinned(args.out/'registration.json',args.plan_sha256)
    source=Path(plan['capture']);verify_manifest(source/'evidence.sha256')
    if digest(source/'evidence.sha256')!=plan['capture_evidence_sha256']:
        raise ValueError('Actual native fitting capture changed')
    torch.set_num_threads(args.threads)
    for name in ('features','records'):(args.out/name).mkdir(exist_ok=True)
    results=[];group_phase=defaultdict(list)
    with torch.no_grad():
        for row in plan['rows']:
            name=row['id'];original=row['approved_pcm'];record_path=args.out/'records'/f'{name}.json'
            if row['partition']!='fit':raise ValueError('Protected source entered texture supervision')
            directed=row['mode']=='same-voice'
            target_path=Path(row['source'] if directed else original['file']);target_pin=row['source_sha256'] if directed else original['sha256']
            if record_path.exists():
                record=read_pinned(record_path,digest(record_path))
                if (record['approved_sha256']!=original['sha256'] or record['reference_sha256']!=target_pin
                        or digest(Path(record['feature_file']))!=record['feature_sha256']):
                    raise ValueError('Existing completed texture target changed')
            else:
                original_path=Path(original['file'])
                original_pcm=torch.from_numpy(pcm16(original_path,original['sha256']).copy()).float()
                if original_pcm.numel()!=original['samples']:
                    raise ValueError('Approved texture PCM sample clock changed')
                reference_pcm=matched_clock(torch.from_numpy(pcm16(target_path,target_pin).copy()).float(),original_pcm.numel())
                before=inventory(original_path,original['sha256']);authentic=inventory(target_path,target_pin) if directed else before
                frames=(original_pcm.numel()+HOP-1)//HOP;clock=np.arange(frames)*HOP/RATE
                before_pitch=nearest(before['pitch_times'],before['pitch'],clock,0.)
                reference_pitch=nearest(authentic['pitch_times'],authentic['pitch'],clock,0.)
                amplitude=frame_rms(original_pcm);ref_amplitude=frame_rms(reference_pcm)
                active=(amplitude>=max(1e-5,.015*float(amplitude.max())))&(ref_amplitude>=max(1e-5,.015*float(ref_amplitude.max())))
                voiced=torch.from_numpy(stable_voicing(before_pitch)&stable_voicing(reference_pitch))&active
                unvoiced=torch.from_numpy((before_pitch<75.)&(reference_pitch<75.))&active
                texture_mask=voiced|unvoiced
                before_f0=torch.tensor(before_pitch,dtype=torch.float32);ref_f0=torch.tensor(reference_pitch,dtype=torch.float32)
                original_texture=spectral_texture(original_pcm);target_texture=spectral_texture(reference_pcm)
                original_periodicity=periodic_correlation(original_pcm,before_f0);target_periodicity=periodic_correlation(reference_pcm,ref_f0)
                original_phase,phase_mask=phase_features(original_pcm);target_phase,reference_mask=phase_features(reference_pcm)
                phase_mask=phase_mask&reference_mask
                path=args.out/'features'/f'{name}.safetensors'
                values={'original_pitch':before_f0,'reference_pitch':ref_f0,'voiced_mask':voiced,'texture_mask':texture_mask,
                    'original_texture':original_texture,'reference_texture':target_texture,
                    'original_periodicity':original_periodicity,'reference_periodicity':target_periodicity,
                    'original_phase':original_phase,'reference_phase':target_phase,'phase_mask':phase_mask}
                save_file({key:value.contiguous() for key,value in values.items()},str(path))
                record={'id':name,'kind':row['kind'],'mode':row['mode'],'approved_sha256':original['sha256'],'reference_sha256':target_pin,
                    'feature_file':str(path),'feature_sha256':digest(path),'frames':frames,'stable_voiced_frames':int(voiced.sum()),
                    'active_shared_unvoiced_frames':int(unvoiced.sum()),'original_hnr':window(before,0.,before['duration_s']),
                    'reference_hnr':window(authentic,0.,authentic['duration_s']),'phase_supported':phase_mask.tolist(),
                    'phase_residual':(original_phase-target_phase).tolist(),
                    'matched_texture_mse':float((original_texture[:,texture_mask]-target_texture[:,texture_mask]).square().mean()) if texture_mask.any() else None,
                    'matched_periodicity_mse':float((original_periodicity[voiced]-target_periodicity[voiced]).square().mean()) if voiced.any() else None}
                temporary=record_path.with_suffix('.tmp')
                if temporary.exists():temporary.unlink()
                write_json(temporary,record);temporary.replace(record_path)
            results.append(record)
            if directed:
                for index,residual in enumerate(record['phase_residual']):
                    if record['phase_supported'][index]:group_phase[(record['kind'],index)].append(residual)
            print(f'case {len(results)}/{len(plan["rows"])} {name}',flush=True)
    groups={}
    for kind in plan['counts']:
        records=[row for row in results if row['kind']==kind]
        hnr=[row['original_hnr']['hnr_median_db']-row['reference_hnr']['hnr_median_db'] for row in records if row['original_hnr'] and row['reference_hnr']]
        groups[kind]={'cases':len(records),'stable_voiced_frames':sum(row['stable_voiced_frames'] for row in records),
            'active_shared_unvoiced_frames':sum(row['active_shared_unvoiced_frames'] for row in records),'hnr_pairs':len(hnr),
            'median_original_minus_source_hnr_db':median(hnr) if hnr else None,
            'coherent_phase':{str(index):{'cases':len(group_phase[(kind,index)]),'mean_residual':np.mean(group_phase[(kind,index)],axis=0).tolist()}
                              for index in range(len(BANDS)) if group_phase.get((kind,index))}}
    write_json(args.out/'targets.json',{'scope':plan['scope'],'registration_sha256':args.plan_sha256,'pitch_tracker_version':parselmouth.__version__,
        'bands':BANDS,'groups':groups,'rows':results})
    print(groups,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','capture'))
    cli.add_argument('--capture',type=Path);cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--plan-sha256');cli.add_argument('--threads',type=int,default=2);args=cli.parse_args()
    (register if args.mode=='register' else capture)(args)
