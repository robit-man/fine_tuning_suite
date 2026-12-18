"""Register a finer native decoder conditioning clock diagnostic from measured words."""

from argparse import ArgumentParser
from collections import Counter
from math import ceil, floor
from pathlib import Path
from statistics import mean

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from native_duration_code_plan import CODE_SECONDS


FRAME_SECONDS=.02


def frame_plan(observations, frames):
    """Keep original 40 ms word-boundary protection and use the native 20 ms clock."""
    intervals=[]
    ownership=Counter()
    for word in observations:
        interval=word['native_overlap_s']
        desired=word['consensus_ms']
        if interval is None or desired is None:
            intervals.append(None)
            continue
        start=max(1,ceil((interval[0]+CODE_SECONDS)/FRAME_SECONDS-1e-9))
        stop=min(frames-1,floor((interval[1]-CODE_SECONDS)/FRAME_SECONDS+1e-9))
        if stop-start<2:
            intervals.append(None)
            continue
        intervals.append((start,stop))
        ownership.update(range(start,stop))
    edits=[]; rows=[]
    for word,interval in zip(observations,intervals,strict=True):
        delta=0
        if interval is not None:
            start,stop=interval
            if any(ownership[i]!=1 for i in range(start,stop)):
                interval=None
            else:
                count=stop-start
                desired=word['consensus_ms']/(FRAME_SECONDS*1000.)
                discrete=round(desired)
                delta=max(-min(count//2,count-2),min(count,discrete))
                if delta:
                    edits.append((start,stop,delta))
        rows.append({'index':word['index'],'word':word['word'],'ctc_ms':word['ctc_ms'],'whisper_ms':word['whisper_ms'],
            'consensus_ms':word['consensus_ms'],'native_overlap_s':word['native_overlap_s'],'interior_frames':interval,
            'prior_allocated_ms':word['allocated_ms'],'allocated_ms':delta*FRAME_SECONDS*1000.,'edited':bool(delta)})
    mapping=[]; cursor=0
    for start,stop,delta in sorted(edits):
        if start<cursor:
            raise ValueError('Fractional native word interiors overlap')
        mapping.extend(range(cursor,start))
        mapping.extend(np.linspace(start,stop-1,stop-start+delta).tolist())
        cursor=stop
    mapping.extend(range(cursor,frames))
    if mapping[0]!=0 or mapping[-1]!=frames-1 or min(np.diff(mapping),default=1.)<=0 or len(mapping)!=frames+sum(delta for _,_,delta in edits):
        raise ValueError('Fractional native feature clock must preserve monotonic endpoints')
    paired=[row for row in rows if row['consensus_ms'] is not None and row['native_overlap_s'] is not None]
    def error(field):
        return mean(abs(row['consensus_ms']-row[field]) for row in paired) if paired else None
    return {'source_frames':frames,'target_frames':len(mapping),'frame_map':mapping,
        'edited_words':len(edits),'represented_delta_ms':(len(mapping)-frames)*FRAME_SECONDS*1000.,
        'consensus_words':len(paired),'prior_allocation_error_ms':error('prior_allocated_ms'),
        'fractional_allocation_error_ms':error('allocated_ms'),'words':rows}


def register(args):
    source=read_pinned(args.source,args.source_sha256)
    rows=[]
    for row in source['rows']:
        if row['partition']!='fit':
            raise ValueError('Held source admitted to native clock diagnostic')
        grades={}
        for grade,take in row['grades'].items():
            original=take['plan']
            plan=frame_plan(original['words'],original['source_codes']*2)
            grades[grade]={'prior_status':take['status'],'prior_plan':original,'plan':plan,
                'status':'planned' if plan['edited_words'] else 'unrepresentable'}
        rows.append({**{key:row[key] for key in ('id','style','text','partition','family','speaker','native_wav','native_wav_sha256','native_latent','native_latent_sha256','native_meta_sha256','native_source_sha256','native_source_audit_sha256')},
            'baseline':row['baseline'],'grades':grades})
    cases=[grade for row in rows for grade in row['grades'].values()]
    counts=Counter((row['prior_status'],row['status']) for row in cases)
    planned=[row['plan'] for row in cases if row['status']=='planned']
    summary={'sources':len(rows),'grades':len(cases),'planned':len(planned),'unrepresentable':len(cases)-len(planned),
        'previously_unrepresentable_now_planned':counts['unrepresentable','planned'],
        'prior_captured_now_planned':counts['captured','planned'],
        'mean_prior_allocation_error_ms':mean(row['prior_allocation_error_ms'] for row in planned),
        'mean_fractional_allocation_error_ms':mean(row['fractional_allocation_error_ms'] for row in planned)}
    write_json(args.out,{'scope':'Prospective fitting-only diagnostic at the original native decoder 20 ms continuous conditioning clock. Protect 40 ms at independently supported word boundaries, interpolate original conditioning within unambiguous word interiors. No PCM edit or deployment; actual native waveform timing/identity qualification required.',
        'source_capture_sha256':args.source_sha256,'source_registration_sha256':source['registration_sha256'],
        'selected_audit_sha256':source['selected_audit_sha256'],'selected_e2_sha256':source['selected_e2_sha256'],
        'source_capture':str(args.source),'summary':summary,'rows':rows})
    print(summary,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,required=True);cli.add_argument('--source-sha256',required=True)
    cli.add_argument('--out',type=Path,required=True)
    register(cli.parse_args())
