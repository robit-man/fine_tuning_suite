"""Prepare and score the default-voice original-excitation acoustic diagnostic."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from score_native_audibility import measures

ARMS=('phase-half-fixed-source','phase-low-four-fixed-source')


def load(path):
    return read_pinned(path,digest(path))


def prepare(root,previous,half):
    registration=load(root/'registration.json')
    baseline={row['id']:row for row in registration['rows']}
    rows={arm:{row['id']:row for row in load(root/arm/'summary.json')['rows']} for arm in ARMS}
    if any(set(group)!=set(baseline) for group in rows.values()):
        raise ValueError('Incomplete source-locked default speaker diagnostic')
    known={row['id']:row for row in load(previous/'decision.json')['rows'] if row['arm']=='base'}
    old_half={row['id']:row for row in load(half/'physical-screen.json')['rows']}
    members=[];references=[];physical=[]
    for key,base in baseline.items():
        prior=known[key]
        if prior['target']['sha256']!=base['sha256'] or old_half[key]['source_sha256']!=base['sha256']:
            raise ValueError('Previous actual default baseline waveform changed')
        for arm in ('base',*ARMS):
            row=base if arm=='base' else rows[arm][key]
            ref={'id':key,'text':base['text'],'partition':base['partition'],'group':base['group'],
                 'speaker':base['speaker'],'mode':base['mode'],'arm':arm,
                 'source':{'sha256':base['sha256']},'target':{'sha256':row['sha256']},
                 'source_path':base['file'],'target_path':row['file'],'reference_type':'paired-base'}
            members.append(ref)
            references.append({**ref,'source_path':base['source'],'source':{'sha256':base['source_sha256']},
                               'reference_type':'original-source'})
            if arm=='base':
                continue
            if not all(row[field] for field in ('baseline_pcm_reproduced','source_pitch_exact','source_excitation_exact')):
                raise ValueError('Loss of exact original source or PCM')
            audio=pcm16(Path(row['file']),row['sha256'])
            current=measures(audio,{},words(row['text']))
            physical.append({'id':key,'arm':arm,'partition':base['partition'],'group':base['group'],
                             'source_sha256':base['sha256'],'target_sha256':row['sha256'],
                             'base':prior['actual_physical'],'regenerated_half':old_half[key]['actual'],'actual':current})
    (root/'lexical').mkdir()
    write_json(root/'lexical/plan.json',{'scope':'Actual default speaker identity pairs only. No new word qualification has run.',
        'registration_sha256':digest(root/'registration.json'),'members':members,'reference_members':references})
    write_json(root/'physical.json',{'scope':'Original-level actual fixed source phase-correction PCM waveform statistics.',
        'registration_sha256':digest(root/'registration.json'),'rows':physical})


def decision(root,half):
    physical=load(root/'physical.json')
    speaker=load(root/'speaker.json')
    half_identity=load(half/'speaker.json')
    if speaker['plan_sha256']!=digest(root/'lexical/plan.json'):
        raise ValueError('Source-locked speaker receipt has different input conditions')
    identities={(row['id'],row['arm']):row for row in speaker['rows'] if row['reference_type']=='paired-base'}
    old={row['id']:row for row in half_identity['rows'] if row['reference_type']=='paired-base' and row['arm']=='phase-half'}
    groups=defaultdict(list)
    for row in physical['rows']:
        current=identities[row['id'],row['arm']]
        if current['target_sha256']!=row['target_sha256']:
            raise ValueError('Speaker and physical diagnostics refer to different PCM')
        groups[row['partition'],row['group'],row['arm']].append((row,current,old[row['id']]))
    summary={}
    for (partition,group,arm),items in sorted(groups.items()):
        paired=[item for item in items if item[0]['base']['packet_modulation_db'] is not None
                and item[0]['actual']['packet_modulation_db'] is not None]
        result={'cases':len(items),'supported_packet_cases':len(paired),
                'base_packet_db':median(item[0]['base']['packet_modulation_db'] for item in paired),
                'regenerated_half_packet_db':median(item[0]['regenerated_half']['packet_modulation_db'] for item in paired),
                'actual_packet_db':median(item[0]['actual']['packet_modulation_db'] for item in paired),
                'paired_identity_retained':sum(min(item[1]['cam'],item[1]['ecapa'])>=.98 for item in items),
                'regenerated_half_identity_retained':sum(min(item[2]['cam'],item[2]['ecapa'])>=.98 for item in items),
                'median_cam':median(item[1]['cam'] for item in items),'median_ecapa':median(item[1]['ecapa'] for item in items),
                'full_scale_recordings':sum(item[0]['actual']['full_scale_samples']>0 for item in items),
                'oversampled_peak_breaches':sum(item[0]['actual']['oversampled_peak_dbfs']>0 for item in items)}
        summary.setdefault(partition,{}).setdefault(group,{})[arm]=result
    write_json(root/'diagnostic-decision.json',{'scope':'Default-voice packet source isolation on fitting diagnostic and internal-calibration waveforms. Neither variant can be selected for deployment without independent word clocks and full multi-voice and cue qualification.',
        'physical_sha256':digest(root/'physical.json'),'speaker_sha256':digest(root/'speaker.json'),
        'original_regenerated_half_speaker_sha256':digest(half/'speaker.json'),'summary':summary})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('prepare','decision'))
    for name in ('root','previous','half'):cli.add_argument('--'+name,type=Path)
    args=cli.parse_args()
    if args.mode=='prepare':prepare(args.root,args.previous,args.half)
    else:decision(args.root,args.half)
