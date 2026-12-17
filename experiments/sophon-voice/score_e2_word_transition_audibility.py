"""Attribute paired native word losses to original-clock audibility and terminal activity."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median
import json

import numpy as np
from scipy.signal import butter, sosfiltfilt

from admit_whisper_word_pairs import supported_words
from audit_chunk_seams import pcm16
from audit_final_activity import activity
from audit_opening_breath import digest, words, write_json
from compare_native_expression import read_clocks, word_catalog
from score_e2_word_progress import verify_manifest
from score_native_audibility import level_db

RATE = 24000
SPEECH = butter(3, [300,4000], btype='bandpass', fs=RATE, output='sos')
LOW = butter(3, [25,110], btype='bandpass', fs=RATE, output='sos')


def load(path):
    return json.loads(path.read_bytes())


def signal_bands(audio):
    return {'full':audio,'speech':sosfiltfilt(SPEECH,audio),'low':sosfiltfilt(LOW,audio)}


def levels(bands, anchors):
    result={}
    for index,anchor in anchors.items():
        left=max(0,round(anchor['start_s']*RATE))
        right=min(len(bands['full']),round(anchor['end_s']*RATE))
        if right>left:
            result[index]={name:level_db(signal[left:right]) for name,signal in bands.items()}
    return result


def ending(audio,text,anchors):
    tail=activity(audio,text,anchors)
    if tail is None:
        return None
    return {key:tail[key] for key in ('last_end_s','complete_frames','active_s','peak_dbfs')}


def measure(take,path,text,clocks):
    catalog,ctc,whisper=clocks[take['archive']]
    name=take['name']; case=catalog[name]
    if case['text']!=text or not (case['waveform_sha256']==take['sha256']==ctc[name]['hash']==whisper[name]['input_sha256']):
        raise ValueError('Word clock, original PCM or exact script changed')
    audio=pcm16(Path(path),take['sha256'])
    if len(audio)!=case['samples']:
        raise ValueError('Original actual sample clock changed')
    anchors=supported_words(text,ctc[name],whisper[name])
    bands=signal_bands(audio)
    return {'anchors':anchors,'samples':len(audio),'levels':levels(bands,anchors),
            'ending':ending(audio,text,anchors)},bands


def describe(values):
    if not values:
        return None
    return {'count':len(values),'median':float(median(values)),'p10':float(np.quantile(values,.1)),
            'p90':float(np.quantile(values,.9))}


def summary(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row['partition'],row['group'],row['arm']].append(row)
    result={}
    for (partition,group,arm),members in sorted(groups.items()):
        fixed=[word for row in members for word in row['words']]
        paired_end=[row for row in members if row['source_ending'] is not None and row['target_ending'] is not None]
        group_result={'recordings':len(members),'same_sample_clock':sum(row['same_sample_clock'] for row in members),
            'word_retained_recordings':sum(row['word_retained'] for row in members),
            'final_anchor_losses':sum(row['source_final_word_supported'] and not row['final_word_supported'] for row in members),
            'paired_endings':len(paired_end),
            'active_tail_change_s':describe([row['target_ending']['active_s']-row['source_ending']['active_s'] for row in paired_end]),
            'more_than_250ms_extra_active_tail':sum(row['target_ending']['active_s']-row['source_ending']['active_s']>.25 for row in paired_end),
            'original_clock_word_levels':{}}
        for label in ('retained-anchor','lost-anchor','original-final-word'):
            if label=='original-final-word':
                selected=[word for word in fixed if word['is_final']]
            else:
                selected=[word for word in fixed if word['target_supported']==(label=='retained-anchor')]
            group_result['original_clock_word_levels'][label]={'words':len(selected),
                'full_delta_db':describe([word['delta_db']['full'] for word in selected]),
                'speech_delta_db':describe([word['delta_db']['speech'] for word in selected]),
                'low_delta_db':describe([word['delta_db']['low'] for word in selected]),
                'speech_at_least_6db_lower':sum(word['delta_db']['speech']<=-6. for word in selected)}
        result.setdefault(partition,{}).setdefault(group,{})[arm]=group_result
    return result


def score(root,out):
    lex=root/'lexical'
    verify_manifest(lex/'evidence.sha256')
    plan=load(lex/'plan.json')
    decision=load(lex/'decision.json')
    if (plan['registration_sha256']!=digest(root/'registration.json') or decision['plan_sha256']!=digest(lex/'plan.json')):
        raise ValueError('Word transition evaluation registration or decision changed')
    archives={key:Path(value['root']) for key,value in plan['archives'].items()}
    for key,path in archives.items():
        if digest(path/'clock-evidence.sha256')!=plan['archives'][key]['pin']:
            raise ValueError('Archived word clock evidence changed')
    archives['new']=lex
    clocks={}
    used={take['archive'] for row in decision['rows'] for take in (row['source'],row['target'])}
    for key in sorted(used):
        path=archives[key]
        catalog=word_catalog(path)
        clocks[key]=catalog,*read_clocks(path,catalog)
    expected={(row['id'],row['arm']):row for row in plan['members']}
    rows=[];baseline={};seen=set()
    for row in decision['rows']:
        key=row['id'],row['arm']
        if key in seen or any(row[name]!=expected[key][name] for name in ('text','source','target','source_path','target_path')):
            raise ValueError('Word transition decision changed its exact pair')
        seen.add(key)
        if row['arm']=='base':
            continue
        source=row['source'];target=row['target'];text=row['text']
        cache_key=(source['sha256'],text,source['archive'],source['name'])
        if cache_key not in baseline:
            baseline[cache_key],_=measure(source,row['source_path'],text,clocks)
        before=baseline[cache_key]
        after,bands=measure(target,row['target_path'],text,clocks)
        actual_lost=set(before['anchors'])-set(after['anchors'])
        last=len(words(text))-1
        if (actual_lost!=set(row['lost_anchors']) or (last in before['anchors'])!=row['source_final_word_supported']
                or (last in after['anchors'])!=row['final_word_supported']):
            raise ValueError('Independent registered word anchors differ from frozen lexical decision')
        same=before['samples']==after['samples']
        fixed=[]
        if same:
            original_clock=levels(bands,before['anchors'])
            for index,reference in before['levels'].items():
                observed=original_clock[index]
                fixed.append({'index':index,'word':words(text)[index], 'is_final':index==last,'target_supported':index in after['anchors'],
                    'original_start_s':before['anchors'][index]['start_s'],'original_end_s':before['anchors'][index]['end_s'],
                    'source_db':reference,'candidate_at_original_clock_db':observed,
                    'delta_db':{name:observed[name]-value for name,value in reference.items()}})
        rows.append({**{name:row[name] for name in ('id','partition','group','arm','source','target','word_retained','source_final_word_supported','final_word_supported','lost_anchors')},
            'same_sample_clock':same,'original_samples':before['samples'],'candidate_samples':after['samples'],
            'source_ending':before['ending'],'target_ending':after['ending'],'words':fixed})
        if len(rows)%50==0:
            print(f'paired {len(rows)}/{sum(item["arm"]!="base" for item in decision["rows"])}',flush=True)
    if seen!=set(expected):
        raise ValueError('Missing prospective paired waveforms')
    write_json(out,{'scope':'Completed independent dual-ASR anchors and actual original-level PCM. Measure candidate full/speech/low-band energy in exact original supported word intervals when saved sample clocks match, and active terminal durations after each independently supported final word. A lost recognition anchor need not mean low acoustic level. Tail activity may be intentionally expressive; physical diagnosis only, no naturalness or pass claim.',
        'lexical_evidence_sha256':digest(lex/'evidence.sha256'),'plan_sha256':digest(lex/'plan.json'),'decision_sha256':digest(lex/'decision.json'),
        'summary':summary(rows),'rows':rows})
    print(f'paired {len(rows)}/{len(rows)}',flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args();score(args.root,args.out)
