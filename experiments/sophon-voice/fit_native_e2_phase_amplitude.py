"""Learn a conservative causal packet-phase amplitude from real fitting-source mels."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from audit_opening_breath import digest, read_pinned, write_json

PACKET = 16
BANDS = 4
RIDGE = .05


def load(path):
    return read_pinned(path, digest(path))


def center(values):
    return values-values.mean(axis=-1,keepdims=True)


def packet_features(packets, template):
    """Only the current committed native packet determines its correction strength."""
    low = packets[:,:BANDS]
    low_center = center(low)
    projection = (low_center*template).sum(axis=-1)/np.maximum((template**2).sum(axis=-1),1e-8)
    broad = [packets[:, left:right].mean(axis=(1,2)) for left,right in ((4,20),(20,40),(40,60),(60,80))]
    return np.concatenate((low.mean(axis=-1),low.std(axis=-1),projection,np.stack(broad,axis=1),
                           np.abs(np.diff(packets,axis=-1)).mean(axis=(1,2))[:,None]),axis=1)


def equal_speaker_weights(speakers, counts):
    samples = defaultdict(int)
    for speaker, count in zip(speakers,counts):
        samples[speaker] += 1
    return np.concatenate([np.full(count,1./(len(samples)*samples[speaker]*count)) for speaker,count in zip(speakers,counts)])


def fit_predictor(records, template):
    features=[]
    targets=[]
    for row, raw, error in records:
        features.append(packet_features(raw,template))
        targets.append((error*template).sum(axis=(1,2))/np.square(template).sum())
    weights=equal_speaker_weights([row['speaker'] for row,_,_ in records],[len(values) for values in features])
    x=np.concatenate(features)
    y=np.concatenate(targets)
    mean=weights@x
    std=np.sqrt(weights@((x-mean)**2)).clip(1e-4)
    x=(x-mean)/std
    intercept=weights@y
    gram=(x.T*weights)@x+RIDGE*np.eye(x.shape[1])
    coefficients=np.linalg.solve(gram,(x.T*weights)@(y-intercept))
    return {'mean':mean,'std':std,'intercept':np.asarray(intercept),'coefficients':coefficients,'template':template}


def amplitudes(packets,model):
    x=packet_features(packets,model['template'])
    return np.clip(model['intercept']+((x-model['mean'])/model['std'])@model['coefficients'],0.,1.)


def inspect(row,raw,error,model):
    strength=amplitudes(raw,model)
    template=model['template']
    original=np.mean(error**2,axis=(1,2))
    fixed=np.mean((error-template)**2,axis=(1,2))
    adaptive=np.mean((error-strength[:,None,None]*template)**2,axis=(1,2))
    return {'id':row['id'],'speaker':row['speaker'],'kind':row['kind'],'style':row['style'],
            'packets':len(raw),'original_mse':float(original.mean()),'fixed_mse':float(fixed.mean()),
            'adaptive_mse':float(adaptive.mean()),'improved_packets':int((adaptive<original).sum()),
            'fixed_improved_packets':int((fixed<original).sum()),'amplitude_mean':float(strength.mean()),
            'amplitude_zero':int((strength==0.).sum()),'amplitude_one':int((strength==1.).sum())}


def summary(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row['kind']].append(row)
    result={}
    for group, values in groups.items():
        total=sum(row['packets'] for row in values)
        metrics={metric:sum(row['packets']*row[metric] for row in values)/total for metric in ('original_mse','fixed_mse','adaptive_mse','amplitude_mean')}
        result[group]={'cases':len(values),'speakers':len({row['speaker'] for row in values}),'packets':total,**metrics,
            'fixed_relative_reduction':1.-metrics['fixed_mse']/metrics['original_mse'],
            'adaptive_relative_reduction':1.-metrics['adaptive_mse']/metrics['original_mse'],
            'fixed_improved_packets':sum(row['fixed_improved_packets'] for row in values),
            'adaptive_improved_packets':sum(row['improved_packets'] for row in values)}
    return result


def fit(fitting,out):
    registration=load(fitting/'registration.json')
    capture=load(fitting/'capture/summary.json')
    fixed=load(fitting/'score/phase-residual.json')
    if capture['registration_sha256']!=digest(fitting/'registration.json') or fixed['fitting_capture_sha256']!=digest(fitting/'capture/summary.json'):
        raise ValueError('Original measured fitting capture changed')
    if len(capture['rows'])!=len(registration['rows']) or {row['id'] for row in capture['rows']}!={row['id'] for row in registration['rows']}:
        raise ValueError('Incomplete original fitting capture')
    frozen=fitting/'score/fitting-phase-residual.npz'
    if digest(frozen)!=fixed['template_sha256']:
        raise ValueError('Original frozen phase template changed')
    reference=np.load(frozen)['all'][:BANDS].astype(np.float64)
    records=[]
    by_voice=defaultdict(list)
    omitted=[]
    for index,row in enumerate(capture['rows'],1):
        if row['partition']!='fit':
            raise ValueError('Learn correction from fitting voices only')
        target,stock=Path(row['target_file']),Path(row['mel_file'])
        if digest(target)!=row['target_sha256'] or digest(stock)!=row['mel_sha256']:
            raise ValueError('Original measured mel or native stock synthesis changed')
        wanted=load_file(target)['mel'].reshape(80,-1)
        actual=load_file(stock)['mel'].reshape(80,-1)
        if wanted.shape!=actual.shape or not (np.isfinite(wanted).all() and np.isfinite(actual).all()):
            raise ValueError('Original native measured mel geometry changed')
        packets=wanted.shape[-1]//PACKET
        if packets<3:
            omitted.append(row['id'])
            continue
        # The original common phase study excludes onset and tail packets.
        raw=actual[:,:packets*PACKET].reshape(80,packets,PACKET).transpose(1,0,2)[1:-1].astype(np.float64)
        gold=wanted[:BANDS,:packets*PACKET].reshape(BANDS,packets,PACKET).transpose(1,0,2)[1:-1].astype(np.float64)
        error=center(raw[:,:BANDS]-gold)
        records.append((row,raw,error))
        by_voice[row['speaker']].append(error.mean(axis=0))
        if index%50==0 or index==len(capture['rows']):
            print(f'capture {index}/{len(capture["rows"])}',flush=True)
    # Keep the original equal-recording equal-speaker phase estimate. Each
    # outer validation voice is excluded from both the template and predictor.
    voice_templates={speaker:np.mean(values,axis=0) for speaker,values in by_voice.items()}
    full_template=np.mean(list(voice_templates.values()),axis=0)
    if not np.allclose(full_template,reference,atol=2e-6,rtol=1e-5):
        raise ValueError('Recovered fitting-only template differs from original source study')
    cross=[]
    for i,(held,_) in enumerate(sorted(voice_templates.items()),1):
        template=np.mean([value for speaker,value in voice_templates.items() if speaker!=held],axis=0)
        training=[record for record in records if record[0]['speaker']!=held]
        validation=[record for record in records if record[0]['speaker']==held]
        model=fit_predictor(training,template)
        cross.extend(inspect(*record,model) for record in validation)
        print(f'fold {i}/{len(voice_templates)} {held}',flush=True)
    model=fit_predictor(records,reference)
    out.mkdir(exist_ok=True)
    weights=out/'phase-amplitude.npz'
    np.savez(weights,**model)
    result={'scope':'Fitting-only cross-speaker validation of causal bounded [0,1] low-four native phase amplitude regression against actual measured clean source mel. Only the current committed packet is visible. Original higher mel bands and original packet means retained; waveform identity/word gates separate.',
        'capture_sha256':digest(fitting/'capture/summary.json'),'template_sha256':fixed['template_sha256'],
        'model_sha256':digest(weights),'ridge':RIDGE,'fitting_cases':len(records),'fitting_speakers':len(voice_templates),
        'omitted_short':omitted,'cross_fitting':summary(cross),'cross_fitting_rows':cross}
    write_json(out/'summary.json',result)
    print(result['cross_fitting'],flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--fitting',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    fit(args.fitting,args.out)
