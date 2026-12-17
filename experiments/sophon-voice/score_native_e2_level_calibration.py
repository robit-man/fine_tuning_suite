"""Measure original source, source-mel HiFT oracle and native output acoustic levels."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median
import json

import numpy as np
from scipy.signal import butter, sosfiltfilt

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, write_json
from score_e2_word_progress import verify_manifest
from score_native_audibility import level_db

RATE=24000
BAND=butter(3,[300,4000],btype='bandpass',fs=RATE,output='sos')


def load(path):
    return json.loads(path.read_bytes())


def profile(path,pin,cache):
    if pin not in cache:
        pcm=pcm16(Path(path),pin)
        speech=sosfiltfilt(BAND,pcm)
        count=len(speech)//480
        if not count:
            raise ValueError('Level comparison requires original continuous 20ms PCM frames')
        speech_frames=speech[:count*480].reshape(-1,480)
        frame_db=10*np.log10(np.maximum(np.mean(speech_frames**2,axis=1),1e-12))
        cache[pin]={'samples':len(pcm),'rms_dbfs':level_db(pcm),'speech_rms_dbfs':level_db(speech),
            'speech_frame_p75_dbfs':float(np.quantile(frame_db,.75)),'speech_frame_p95_dbfs':float(np.quantile(frame_db,.95)),
            'peak_dbfs':float(20*np.log10(max(float(np.abs(pcm).max()),1e-8)))}
    return cache[pin]


def delta(candidate,source):
    return {name:candidate[name]-source[name] for name in ('rms_dbfs','speech_rms_dbfs','speech_frame_p75_dbfs','speech_frame_p95_dbfs','peak_dbfs')}


def summarize(rows,keys,comparisons):
    grouped=defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    result=[]
    for group,values in sorted(grouped.items()):
        summary={}
        for comparison in comparisons:
            profiles=[row[comparison] for row in values]
            summary[comparison]={key:float(median(profile[key] for profile in profiles)) for key in profiles[0]}
            summary[comparison]['speech_p75_delta_p10']=float(np.quantile([p['speech_frame_p75_dbfs'] for p in profiles],.1))
            summary[comparison]['speech_p75_delta_p90']=float(np.quantile([p['speech_frame_p75_dbfs'] for p in profiles],.9))
        result.append({**dict(zip(keys,group)),'cases':len(values),**summary})
    return result


def evaluate(oracle,roots,out):
    verify_manifest(oracle/'render-evidence.sha256')
    source=load(oracle/'capture/summary.json')
    if source['registration_sha256']!=digest(oracle/'registration.json'):
        raise ValueError('Source-mel oracle registration changed')
    cache={};oracle_rows=[];actual_rows=[];pins={}
    for row in source['rows']:
        raw=profile(row['source'],row['sha256'],cache)
        for name,take in row['takes'].items():
            rendered=profile(take['file'],take['sha256'],cache)
            oracle_rows.append({'id':row['id'],'partition':row['partition'],'arm':name,'style':row['requested_style'],
                'source_sha256':row['sha256'],'target_sha256':take['sha256'],'source':raw,'target':rendered,
                'target_minus_source':delta(rendered,raw)})
    for root in roots:
        verify_manifest(root/'render-evidence.sha256')
        registration=load(root/'registration.json')
        by_id={row['id']:row for row in registration['rows']}
        base=load(root/'base/summary.json')
        if base['registration_sha256']!=digest(root/'registration.json'):
            raise ValueError('Native source comparison registration changed')
        controls={row['id']:row for row in base['rows']}
        if set(controls)!=set(by_id):
            raise ValueError('Incomplete original native source control panel')
        receipts=[path for path in sorted(root.glob('*/summary.json')) if path.parent.name=='base' or path.parent.name.startswith('epoch-') or path.parent.name.startswith('phase-') or path.parent.name in ('midpoint','final','balanced-midpoint','balanced-final')]
        pins[str(root)]={'registration':digest(root/'registration.json'),'render_evidence':digest(root/'render-evidence.sha256'),
                        'captures':{str(path):digest(path) for path in receipts}}
        for path in receipts:
            capture=load(path)
            if capture['registration_sha256']!=digest(root/'registration.json') or {row['id'] for row in capture['rows']}!=set(by_id):
                raise ValueError('Native output capture differs from registered sources')
            arm=path.parent.name
            for row in capture['rows']:
                item=by_id[row['id']];original=controls[row['id']]
                reference=profile(item['source'],item['source_sha256'],cache)
                stock=profile(original['file'],original['sha256'],cache)
                generated=profile(row['file'],row['sha256'],cache)
                actual_rows.append({'capture':root.name,'arm':arm,'id':row['id'],'partition':item['partition'],'group':item['group'],
                    'source_sha256':item['source_sha256'],'baseline_sha256':original['sha256'],'target_sha256':row['sha256'],
                    'source':reference,'baseline':stock,'target':generated,'base_minus_source':delta(stock,reference),
                    'target_minus_source':delta(generated,reference),'target_minus_base':delta(generated,stock)})
    write_json(out,{'scope':'Exact original mono 24 kHz PCM only. Measure source versus native causal and full HiFT source-mel oracle, and paired stock/candidate/reference speech levels. Fixed 20 ms frame percentiles, no level normalization or inference about subjective naturalness.',
        'oracle_capture_sha256':digest(oracle/'capture/summary.json'),'actual_capture_pins':pins,'distinct_pcm':len(cache),
        'oracle_summary':summarize(oracle_rows,('partition','arm'),('target_minus_source',)),
        'actual_summary':summarize(actual_rows,('capture','partition','group','arm'),('base_minus_source','target_minus_source','target_minus_base')),
        'oracle_rows':oracle_rows,'actual_rows':actual_rows})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--oracle',type=Path,required=True)
    cli.add_argument('--root',type=Path,action='append',required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args();evaluate(args.oracle,args.root,args.out)
