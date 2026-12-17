"""Measure cross-voice packet-phase residuals against actual measured clean source mels."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from audit_opening_breath import digest, read_pinned, write_json

PACKET = 16


def load(path):
    return read_pinned(path, digest(path))


def residual(row):
    source, predicted = Path(row['target_file']), Path(row['mel_file'])
    if digest(source) != row['target_sha256'] or digest(predicted) != row['mel_sha256']:
        raise ValueError('Original measured source or generated mel changed')
    wanted = load_file(source)['mel'].reshape(80,-1)
    real = load_file(predicted)['mel'].reshape(80,-1)
    if real.shape != wanted.shape or not np.isfinite(real).all():
        raise ValueError('Native mel geometry changed')
    complete = wanted.shape[-1] // PACKET
    if complete < 3:
        return None
    # Remove first/last full packets, where onset and terminal silence can
    # dominate the fixed decoder phase even in real recorded speech.
    w = wanted[..., :complete*PACKET].reshape(80,complete,PACKET).transpose(1,0,2)[1:-1]
    v = real[..., :complete*PACKET].reshape(80,complete,PACKET).transpose(1,0,2)[1:-1]
    error = v-w
    # Eliminate the packet's fixed per-band offset to isolate time-varying
    # residual shape. This does not infer a subtractable waveform.
    centered = error-error.mean(axis=-1,keepdims=True)
    level = w.mean(axis=(1,2))
    low = level <= np.quantile(level,.25)
    high = level >= np.quantile(level,.75)
    return centered.astype(np.float64), low, high


def equal_speaker_template(entries, selector):
    members=defaultdict(list)
    for row,data in entries:
        packets,low,high=data
        chosen=packets if selector=='all' else packets[low if selector=='quiet' else high]
        members[row['speaker']].append(chosen.mean(axis=0))
    voices={speaker:np.mean(values,axis=0) for speaker,values in members.items()}
    return np.mean(list(voices.values()),axis=0),voices


def compare(row,data,template, quiet, loud):
    packets,low,high=data
    mean=packets.mean(axis=0)
    def effect(values,profile):
        before=float(np.mean(values**2))
        after=float(np.mean((values-profile)**2))
        return {'packets':len(values),'before_mse':before,'after_mse':after,
                'relative_reduction':(before-after)/before if before>0 else None}
    return {'id':row['id'],'kind':row['kind'],'speaker':row['speaker'],'style':row['style'],
            'source_sha256':row['target_sha256'],'generated_sha256':row['mel_sha256'],
            'all':effect(packets,template),'quiet':effect(packets[low],quiet),'loud':effect(packets[high],loud),
            'observed_phase_rms':float(np.sqrt(np.mean(mean**2)))}


def aggregate(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row['kind']].append(row)
    result={}
    for kind,members in groups.items():
        values={'cases':len(members),'speakers':len({row['speaker'] for row in members}),
                'median_observed_phase_rms':float(np.median([row['observed_phase_rms'] for row in members]))}
        for region in ('all','quiet','loud'):
            prior=sum(row[region]['packets']*row[region]['before_mse'] for row in members)
            after=sum(row[region]['packets']*row[region]['after_mse'] for row in members)
            reductions=[row[region]['relative_reduction'] for row in members if row[region]['relative_reduction'] is not None]
            values[region]={'packets':sum(row[region]['packets'] for row in members),
                'median_relative_reduction':float(np.median(reductions)) if reductions else None,
                'packet_weighted_relative_reduction':(prior-after)/prior if prior>0 else None}
        result[kind]=values
    return result


def score(args):
    registration=load(args.fitting/'registration.json')
    captured=load(args.fitting/'capture/summary.json')
    if captured['registration_sha256']!=digest(args.fitting/'registration.json'):
        raise ValueError('Packet residual fitting registration changed')
    if len(captured['rows'])!=len(registration['rows']) or {r['id'] for r in captured['rows']}!={r['id'] for r in registration['rows']}:
        raise ValueError('Fitting mel capture is incomplete')
    entries=[]; omitted=[]
    for row in captured['rows']:
        if row['partition']!='fit':
            raise ValueError('Only fitting source mels can estimate a common phase residual')
        data=residual(row)
        if data is None:
            omitted.append({'id':row['id'],'reason':'Fewer than three complete native packets'})
        else:
            entries.append((row,data))
    templates={};by_voice={}
    for selector in ('all','quiet','loud'):
        templates[selector],by_voice[selector]=equal_speaker_template(entries,selector)
    # Estimate the common phase pattern with fitting speakers held out one at a
    # time. Separately compare the untouched internal-calibration actual mels.
    cross=[]
    for row,data in entries:
        speaker=row['speaker']
        excl={k:np.mean([v for other,v in by_voice[k].items() if other!=speaker],axis=0)
              for k in templates}
        cross.append(compare(row,data,excl['all'],excl['quiet'],excl['loud']))
    out=args.out
    out.mkdir(exist_ok=True)
    np.savez(out/'fitting-phase-residual.npz',**templates)
    held={}
    for root in args.held:
        group={}
        eval_registration=load(root/'registration.json')
        expected={row['id'] for row in eval_registration['rows'] if row['mode']=='same-voice'}
        for arm in ('base','epoch-1','epoch-2'):
            capture=load(root/arm/'summary.json')
            if capture['registration_sha256']!=digest(root/'registration.json'):
                raise ValueError('Internal-calibration mel receipt changed')
            members=[row for row in capture['rows'] if row['mode']=='same-voice']
            if {row['id'] for row in members}!=expected or len(members)!=len(expected):
                raise ValueError('Incomplete internal-calibration mel cohort')
            results=[];excluded=[]
            for row in members:
                if row['partition']!='internal-calibration':
                    raise ValueError('Unexpected source role on internal phase comparison')
                data=residual(row)
                if data is None:
                    excluded.append(row['id'])
                    continue
                results.append(compare(row,data,templates['all'],templates['quiet'],templates['loud']))
            group[arm]={'capture_sha256':digest(root/arm/'summary.json'),
                        'summary':aggregate(results),'rows':results,'excluded_short':excluded}
        held[root.name]=group
    shape={key:{'rms_by_phase':np.sqrt(np.mean(value**2,axis=0)).tolist(),
                'signed_band_phase_means':[value[low:low+20].mean(axis=0).tolist() for low in range(0,80,20)],
                'rms':float(np.sqrt(np.mean(value**2)))} for key,value in templates.items()}
    write_json(out/'phase-residual.json', {
        'scope':'Actual native generated minus measured clean source mels. Cross-speaker packet-phase template estimated exclusively from fitting voices. Remove per-packet fixed mel offsets; compare held internal phase residual and hypothetical template subtraction in feature space. No waveform modification or deployment decision.',
        'fitting_capture_sha256':digest(args.fitting/'capture/summary.json'),'template_sha256':digest(out/'fitting-phase-residual.npz'),
        'fitting_cases':len(entries),'fitting_speakers':len(by_voice['all']),'omitted_short':omitted,'phase_shape':shape,
        'cross_fitting':aggregate(cross),'cross_fitting_rows':cross,'internal_calibration':held,
    })


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--fitting',type=Path,required=True)
    cli.add_argument('--held',type=Path,action='append',required=True)
    cli.add_argument('--out',type=Path,required=True)
    score(cli.parse_args())
