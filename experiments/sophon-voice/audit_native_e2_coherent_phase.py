"""Measure the common 320 ms phase residual on actual fitting-source PCM."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from audit_chunk_seams import envelope, pcm16
from audit_opening_breath import digest, read_pinned, write_json
from compare_provider_packet_phase import BANDS, HOP, components
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.native_packet_phase_loss import packet_phase_vector


def vector(waveform, band):
    level=envelope(waveform,band)[HOP//2::HOP]
    value=components(level,np.ones(len(level),dtype=bool))
    if value is None:
        return None
    return np.array([value['cos_db'],value['sin_db']])


def summary(rows, band):
    result={}
    for clock in ('raw_source','matched_source'):
        pairs=[row['bands'][band] for row in rows if row['bands'][band] is not None]
        pairs=[row for row in pairs if row[clock] is not None]
        if not pairs:
            result[clock]={'cases':0};continue
        source=np.array([row[clock] for row in pairs])
        before=np.array([row['before'] for row in pairs]);after=np.array([row['after'] for row in pairs])
        b=before-source;a=after-source
        result[clock]={'cases':len(pairs),'source_mean_vector_db':source.mean(axis=0).tolist(),
            'before_mean_residual_db':b.mean(axis=0).tolist(),'after_mean_residual_db':a.mean(axis=0).tolist(),
            'before_coherent_residual_amplitude_db':float(2*np.linalg.norm(b.mean(axis=0))),
            'after_coherent_residual_amplitude_db':float(2*np.linalg.norm(a.mean(axis=0))),
            'before_median_individual_residual_db':float(np.median(np.linalg.norm(b,axis=1))),
            'after_median_individual_residual_db':float(np.median(np.linalg.norm(a,axis=1))),
            'individual_residual_improved':int((np.linalg.norm(a,axis=1)<np.linalg.norm(b,axis=1)).sum())}
    return result


def audit(args):
    fit=args.fit
    verify_manifest(fit/'evidence.sha256')
    trained=read_pinned(fit/'fit.json',digest(fit/'fit.json'))
    registration=read_pinned(fit/'registration.json',trained['plan_sha256'])
    before={row['id']:row for row in trained['before']};after={row['id']:row for row in trained['after']}
    expected={row['id'] for row in registration['rows']}
    if set(before)!=expected or set(after)!=expected or len(expected)!=len(registration['rows']):
        raise ValueError('Incomplete original native phase fitting PCM')
    torch.set_num_threads(2)
    rows=[];groups=defaultdict(list)
    for row in registration['rows']:
        if row['partition']!='fit':
            raise ValueError('Held source entered coherent phase diagnosis')
        if row['mode']!='same-voice':
            continue
        key=row['id'];first=fit/'before'/f'{key}.wav';last=fit/'after'/f'{key}.wav'
        before_pin=digest(first);after_pin=after[key]['pcm_sha256']
        base=pcm16(first,before_pin);candidate=pcm16(last,after_pin)
        source=pcm16(Path(row['source']),row['source_sha256'])
        if len(base)!=len(candidate):
            raise ValueError('Actual approved and fitted PCM changed their native sample clock')
        aligned=np.pad(source,(0,max(0,len(base)-len(source))))[:len(base)]
        bands={}
        for name,limits in BANDS.items():
            a,b=vector(base,limits),vector(candidate,limits)
            c,d=vector(source,limits),vector(aligned,limits)
            if a is None or b is None:
                bands[name]=None;continue
            with torch.no_grad():
                native=[packet_phase_vector(torch.from_numpy(t.copy()).float(),limits) for t in (base,candidate,aligned)]
            bands[name]={'before':a.tolist(),'after':b.tolist(),'raw_source':None if c is None else c.tolist(),
                'matched_source':None if d is None else d.tolist(),
                'differentiable_before':None if native[0] is None else native[0].tolist(),
                'differentiable_after':None if native[1] is None else native[1].tolist(),
                'differentiable_source':None if native[2] is None else native[2].tolist()}
        record={'id':key,'kind':row['kind'],'style':row.get('style'),'source_sha256':row['source_sha256'],
            'approved_pcm_sha256':before_pin,'fitted_pcm_sha256':after_pin,'original_source_samples':len(source),
            'generated_samples':len(base),'sample_clock_adjustment':len(base)-len(source),'bands':bands,
            'original_training_before_loss':before[key]['phase'],'original_training_after_loss':after[key]['phase']}
        rows.append(record);groups[row['kind']].append(record);groups['all_same_voice'].append(record)
    result={kind:{band:summary(group,band) for band in BANDS} for kind,group in groups.items()}
    target={}
    for band in BANDS:
        values=[row['bands'][band] for row in rows if row['bands'][band] and row['bands'][band]['differentiable_source'] is not None and row['bands'][band]['differentiable_before'] is not None]
        if values:
            residual=np.array([np.subtract(row['differentiable_before'],row['differentiable_source']) for row in values])
            target[band]={'cases':len(values),'mean_approved_minus_source_db':residual.mean(axis=0).tolist(),
                          'coherent_residual_amplitude_db':float(2*np.linalg.norm(residual.mean(axis=0)))}
    write_json(args.out,{'scope':'Actual original source and approved/first phase fit PCM at the registered native clock. Independent zero-phase band envelope and differentiable objective vectors on original-level audio. Estimate pooled coherent residual across real fitting sources separately from individual prosody; no held samples or training update.',
        'fit_evidence_sha256':digest(fit/'evidence.sha256'),'registration_sha256':trained['plan_sha256'],
        'fitting_sources':len(rows),'original_training_phase_loss_before':sum(row['original_training_before_loss'] for row in rows),
        'original_training_phase_loss_after':sum(row['original_training_after_loss'] for row in rows),
        'median_absolute_sample_clock_adjustment':median(abs(row['sample_clock_adjustment']) for row in rows),
        'summary':result,'prospective_differentiable_residual':target,'rows':rows})
    print({'sources':len(rows),'common_residual':target,'independent':result['all_same_voice']},flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--fit',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    audit(parser.parse_args())
