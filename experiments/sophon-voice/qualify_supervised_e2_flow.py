"""Aggregate actual frozen E2 checkpoints with independent word, voice, and quality evidence."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

from audit_chunk_seams import pcm16
from audit_opening_breath import digest,read_pinned,words,write_json
from score_native_audibility import measures
from score_native_reference_free_quality import METRICS


def load(path):return read_pinned(path,digest(path))


def score(root):
    registration=load(root/'registration.json')
    plan=load(root/'lexical/plan.json');decision=load(root/'lexical/decision.json');speaker=load(root/'speaker.json');quality=load(root/'quality/quality.json')
    pin=digest(root/'lexical/plan.json')
    if decision['plan_sha256']!=pin or speaker['plan_sha256']!=pin or plan['registration_sha256']!=digest(root/'registration.json'):
        raise ValueError('Actual E2 waveform evaluation registration/plan changed')
    pairs={(row['id'],row['arm']):row for row in decision['rows']}
    voices={(row['id'],row['arm'],row['reference_type']):row for row in speaker['rows']}
    estimates={(row['id'],row['arm'],row['reference_type']):row for row in quality['rows']}
    arms=tuple(dict.fromkeys(row['arm'] for row in plan['members']))
    expected={(row['id'],arm) for row in registration['rows'] for arm in arms}
    references={(*key,ref) for key in expected for ref in ('paired-base','original-source')}
    if ('base' not in arms or len(arms)<2 or set(pairs)!=expected or set(voices)!=references
            or set(estimates)!=references or len(decision['rows'])!=len(expected)
            or len(speaker['rows'])!=len(references) or len(quality['rows'])!=len(references)):
        raise ValueError('Actual fixed E2 comparison is incomplete')
    wave_metrics={};rows=[]
    def physical(take,path,text):
        if take['sha256'] not in wave_metrics:
            audio=pcm16(Path(path),take['sha256'])
            wave_metrics[take['sha256']]=measures(audio,{},words(text))
        return wave_metrics[take['sha256']]
    for pair in pairs.values():
        key=(pair['id'],pair['arm']);p=voices[(*key,'paired-base')];ref=voices[(*key,'original-source')]
        raw=estimates[(*key,'original-source')];paired=estimates[(*key,'paired-base')]
        if p['target_sha256']!=pair['target']['sha256'] or ref['target_sha256']!=pair['target']['sha256'] or paired['target']['sha256']!=pair['target']['sha256'] or raw['target']['sha256']!=pair['target']['sha256']:
            raise ValueError('Independent E2 quality and identity receipts refer to different audio')
        rows.append({**pair,'paired_voice':{key:p[key] for key in ('cam','ecapa')},'source_voice':{key:ref[key] for key in ('cam','ecapa')},
                     'baseline_quality':paired['source_quality'],'actual_quality':paired['target_quality'],'reference_quality':raw['source_quality'],
                     'baseline_physical':physical(pair['source'],pair['source_path'],pair['text']),
                     'actual_physical':physical(pair['target'],pair['target_path'],pair['text'])})
    groups=defaultdict(list)
    for row in rows:groups[row['partition'],row['group'],row['arm']].append(row)
    summary={}
    for (partition,group,arm),items in sorted(groups.items()):
        reference=[row for row in items if row['reference_quality']['status']=='scored' and row['actual_quality']['status']=='scored' and row['baseline_quality']['status']=='scored']
        actual=[row['actual_physical']['packet_modulation_db'] for row in items if row['actual_physical']['packet_modulation_db'] is not None]
        guard={'cases':len(items),'word_retained':sum(row['word_retained'] for row in items),'both_exact':sum(row['target_exact'] for row in items),
               'ctc_edits':sum(row['target_edits'][0] for row in items),'whisper_edits':sum(row['target_edits'][1] for row in items),
               'final_word_supported':sum(row['final_word_supported'] for row in items),'lost_final_words':sum(row['source_final_word_supported'] and not row['final_word_supported'] for row in items),
               'oversampled_peak_breaches':sum(row['actual_physical']['oversampled_peak_dbfs']>0. for row in items),
               'full_scale_recordings':sum(row['actual_physical']['full_scale_samples']>0 for row in items),
               'median_packet_db':median(actual) if actual else None,
               'paired_identity_retained':sum(min(row['paired_voice'].values())>=.98 for row in items),
               'paired_voice':{k:median(row['paired_voice'][k] for row in items) for k in ('cam','ecapa')},
               'source_voice':{k:median(row['source_voice'][k] for row in items) for k in ('cam','ecapa')},
               'quality_scored':len(reference),'quality':{metric:{role:median(row[role+'_quality'][metric] for row in reference) for role in ('baseline','actual','reference')} for metric in METRICS} if reference else {}}
        summary.setdefault(partition,{}).setdefault(group,{})[arm]=guard
    decisions={}
    for arm in arms:
        if arm=='base':
            continue
        decisions[arm]={}
        for group,controls in summary['internal-calibration'].items():
            baseline,actual=controls['base'],controls[arm]
            gates={'ctc_nonregression':actual['ctc_edits']<=baseline['ctc_edits'],'whisper_nonregression':actual['whisper_edits']<=baseline['whisper_edits'],
                   'all_words_retained':actual['word_retained']==actual['cases'],'no_final_word_lost':actual['lost_final_words']==0,
                   'no_full_scale':actual['full_scale_recordings']==0 and actual['oversampled_peak_breaches']==0}
            if 'default-voice' in group:
                gates['paired_identity_retained']=actual['paired_identity_retained']==actual['cases']
            else:
                gates['source_identity_nonregression']=all(actual['source_voice'][axis]>=baseline['source_voice'][axis] for axis in ('cam','ecapa'))
            decisions[arm][group]={'gates':gates,'passed':all(gates.values())}
    write_json(root/'decision.json',{'scope':'Actual internal E2 acoustic component qualification, original and frozen checkpoints on the same committed input, matched original baseline and source voice. Strict word/anchor/identity/peak guards; quality prediction ancillary. Actual generated expressiveness, live latency, held separate and perceptual gates require their own evidence.',
               'registration_sha256':digest(root/'registration.json'),'summary':summary,'decisions':decisions,'rows':rows})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--root',required=True,type=Path);args=cli.parse_args();score(args.root)
