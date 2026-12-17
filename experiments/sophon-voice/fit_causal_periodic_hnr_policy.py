"""Train causal HNR grade commands on independently admitted native acoustic responses."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import math
import wave

import numpy as np
import parselmouth
import torch
from scipy.signal import resample_poly
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from native_continuous_hnr import buffered_pitch
from native_graded_pitch_policy import GradePitchPolicy
from native_paired_pitch_streaming import fixed_causal_frames, strict_control_precision
from native_periodic_source_control import apply_control, decompose
from training_suite.training.sophon_voice.latent_targets import _wav


AXIS = np.arange(-12, 13, 4, dtype=np.float32)


def load(path):
    return read_pinned(path, digest(path))


def arm(command):
    return f'pitch-+0-hnr-{int(command):+}'


def read_audio(row):
    path = Path(row['source'])
    if digest(path) != row['source_sha256']:
        raise ValueError('Changed deterministic source PCM')
    with wave.open(str(path), 'rb') as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (24000, 1, 2):
            raise ValueError('Unexpected native PCM clock')
        return np.frombuffer(source.readframes(source.getnframes()), '<i2').astype(np.float32) / 32768.


def labels(audio, count):
    sound = parselmouth.Sound(audio, sampling_frequency=24000)
    clock = (np.arange(count)+.5)*.02
    p = sound.to_pitch_ac(time_step=.01, pitch_floor=55., pitch_ceiling=700.)
    q = sound.to_pitch_cc(time_step=.01, pitch_floor=55., pitch_ceiling=700.)
    tracks = []
    for pitch in (p, q):
        time = pitch.xs()
        closest = np.abs(time[None] - clock[:, None]).argmin(1)
        tracks.append(np.where(np.abs(time[closest]-clock)<=.011, pitch.selected_array['frequency'][closest], 0.))
    a, b = tracks
    valid = (a>=55)&(a<=700)&(b>=55)&(b<=700)&(np.abs(12*np.log2(np.maximum(a,55.)/np.maximum(b,55.)))<=.8)
    hnr = sound.to_harmonicity_ac(time_step=.01, minimum_pitch=75., silence_threshold=.1, periods_per_window=4.5)
    t = hnr.xs(); idx=np.abs(t[None] - clock[:,None]).argmin(1); value=hnr.values.ravel()[idx]
    support = (np.abs(t[idx]-clock)<=.011)&(value>-100)&valid
    return np.where(valid,a,0.),value,support


def resolve_responses(registration, screen):
    registered = load(screen / 'registration.json')
    decision = load(screen / 'lexical/decision.json')
    voice = load(screen / 'speaker.json')
    plan_sha = digest(screen / 'lexical/plan.json')
    if decision['plan_sha256'] != plan_sha or voice['plan_sha256'] != plan_sha:
        raise ValueError('Physical response word and speaker evidence belongs to another render')
    stock = {row['sha256']:row['id'] for row in registered['rows']}
    retained = {(row['id'],row['arm']) for row in decision['rows'] if row['word_retained']}
    identities = {(row['id'],row['arm']):min(row['cam'],row['ecapa']) for row in voice['rows']}
    cache, bank, missing = {},[],[]
    for row in registration['rows']:
        name = stock[row['source_sha256']]
        if name not in cache:
            with np.load(screen/'features'/f'{name}.npz', allow_pickle=False) as data:
                cache[name] = {k:data[k] for k in data.files}
        base = cache[name]
        features = Path(row['features'])
        if digest(features) != row['features_sha256']:
            raise ValueError('Changed native grade features')
        with np.load(features, allow_pickle=False) as data:
            feature = np.stack([data[grade] for grade in ('light','strong')]).transpose(0,2,1).copy()
        obs = []
        for item in row['observations']:
            index = np.asarray(item['voiced_indices'],dtype=np.int64)
            index = index[index<len(base['stock_hnr'])]
            index = index[base['stock_hnr_valid'][index]]
            values=[]
            for command in AXIS:
                key = arm(command)
                if ((name,key) not in retained or identities.get((name,key),0.) < .98 or not len(index)):
                    values.append(None);continue
                support = index[base[key+'_valid'][index]]
                if len(support) < max(1,len(index)*.6):
                    values.append(None);continue
                values.append(float(np.median(base[key+'_hnr'][support]-base['stock_hnr'][support])))
            available=np.array([value is not None for value in values])
            if available.sum()<2 or not available[3]:
                missing.append({'id':row['id'],'partition':row['partition'],'word':item['index'],'reason':'Too few independent safely admitted HNR actions'});continue
            bounds=AXIS[available]
            response=np.interp(AXIS,bounds,[value for value in values if value is not None])
            obs.append({'word':item['index'],'indices':index.tolist(),'target':item['target_hnr_db'],
                        'curve':response.tolist(),'available':values,'min_command':float(bounds.min()),'max_command':float(bounds.max())})
        bank.append((row,feature,obs,base))
    return bank,missing


def oracle(bank):
    groups=defaultdict(list)
    for row,_,observations,_ in bank:
        for item in observations:
            available=[v for v in item['available'] if v is not None]
            for target in item['target']:
                groups[row['partition']].append([abs(target),min(abs(value-target) for value in available)])
    output={}
    for part,cells in groups.items():
        values=np.asarray(cells)
        output[part]={'supported_cells':len(cells),'zero_error_db':float(values[:,0].mean()),'best_fixed_admitted_action_error_db':float(values[:,1].mean())}
    return output


def fit(args):
    # Imports point to the sealed differentiable native pitch/voicing teacher.
    from pitch_readout import PitchFeatures
    from periodic_readout import PeriodicVoicingReadout
    from voice_readout import WaveformVoicingReadout

    torch.set_num_threads(2);torch.manual_seed(20261217)
    requested=load(args.grades/'registration.json')
    screen=load(args.screen/'registration.json')
    if screen['causal_grade_sha256'] != digest(args.grades/'registration.json'):
        raise ValueError('HNR screen did not use this causal grade register')
    bank,missing=resolve_responses(requested,args.screen)
    write_json(args.out/'physical-responses.json',{'scope':'Actual word-anchored physical HNR response on causal original PCM; only independent word retention and same-source speaker cosine >=.98 provide fitting constraints. Missing cells remain counted and no extrapolation beyond measured command support.',
               'rows':[{'id':row['id'],'partition':row['partition'],'observations':obs} for row,_,obs,_ in bank],'missing':missing,'achievable_fixed_action':oracle(bank)})
    training=[case for case in bank if case[0]['partition']=='fit' and case[2]]
    if not training:
        raise ValueError('No independently admitted physical HNR training action')
    samples=np.concatenate([features.transpose(0,2,1).reshape(-1,features.shape[1]) for _,features,_,_ in training],axis=0)
    mean=samples.mean(0);scale=np.maximum(samples.std(0),.02)
    model=GradePitchPolicy(mean,scale,len(requested['styles'])+1,hidden=24)
    families=Counter(row['family'] for row,_,_,_ in training)
    extractor=PitchFeatures().eval().requires_grad_(False)
    reader=PeriodicVoicingReadout(WaveformVoicingReadout()).eval().requires_grad_(False)
    path=Path(screen['teacher'])
    if digest(path)!=screen['teacher_sha256']:
        raise ValueError('Changed independent native periodicity readout')
    reader.load_state_dict(load_file(path))
    cached={}
    def source(row):
        key=row['source_sha256']
        if key not in cached:
            audio=read_audio(row);frequency=buffered_pitch(audio,extractor,reader)
            cached[key]=(audio,frequency,decompose(audio,frequency))
        return cached[key]
    def predict(feature):
        return 1.5*model(torch.from_numpy(feature)).squeeze(1)
    def objective():
        loss=[]
        for row,feature,obs,_ in training:
            command=predict(feature)
            terms=[]
            for item in obs:
                raw=command[:,item['indices']]
                clipped=raw.clamp(item['min_command'],item['max_command'])
                pos=((clipped+12.)/4.).clamp(0.,6.)
                lower=pos.floor().long().clamp_max(5);fraction=pos-lower
                curve=torch.tensor(item['curve'],dtype=torch.float32)
                response=torch.lerp(curve[lower],curve[lower+1],fraction).mean(-1)
                desired=torch.tensor(item['target'],dtype=torch.float32)
                term=F.smooth_l1_loss(response,desired,beta=1.)+.25*F.smooth_l1_loss(response[1]-response[0],desired[1]-desired[0],beta=1.)
                term=term+.12*(raw-clipped).square().mean()
                terms.append(term)
            smooth=(command[:,1:]-command[:,:-1]).square().mean()
            loss.append((torch.stack(terms).mean()+.01*smooth+.004*command.square().mean())/families[row['family']])
        return torch.stack(loss).sum()/len(families)
    @torch.no_grad()
    def render(row,feature):
        audio,frequency,components=source(row)
        with strict_control_precision():
            command=1.5*fixed_causal_frames(model,(torch.from_numpy(feature[None]),),model.history,32).reshape(-1).numpy()
        output,_=apply_control(audio,frequency,np.zeros_like(command),command,components=components)
        return output,command
    def validate():
        groups=defaultdict(list);records=[]
        for row,feature,_,base in bank:
            if row['partition']!='internal-calibration':continue
            measured=[]
            for item in feature:
                out,_=render(row,item);pitch,hnr,valid=labels(out,row['frames'])
                measured.append((pitch,hnr,valid,float(np.abs(resample_poly(out,4,1)).max())))
            for target in row['observations']:
                ix=np.asarray(target['voiced_indices'],dtype=int);ix=ix[ix<len(base['stock_hnr'])];ix=ix[base['stock_hnr_valid'][ix]]
                wanted=target['target_hnr_db'];actual=[];support=[];drift=[]
                for pitch,hnr,valid,peak in measured:
                    shared=ix[valid[ix]]
                    actual.append(float(np.median(hnr[shared]-base['stock_hnr'][shared])) if len(shared) else None)
                    support.append(len(shared)/max(1,len(ix)))
                    common=shared[(base['stock_pitch'][shared]>0)&(pitch[shared]>0)]
                    drift.append(float(np.median(abs(12*np.log2(pitch[common]/base['stock_pitch'][common])))) if len(common) else 8.)
                error=[abs(wanted[i]-value) if value is not None else 12. for i,value in enumerate(actual)]
                direction=bool(all(value is not None for value in actual) and (actual[1]-actual[0])*(wanted[1]-wanted[0])>0.)
                peak_ok=all(item[3]<=1. for item in measured)
                value=float(np.mean(error)+.6*(1.-direction)+2*(1.-np.mean(support))+.5*np.mean(drift)+2*(not peak_ok))
                records.append({'id':row['id'],'word':target['index'],'desired':wanted,'actual':actual,'ordered':direction,'coverage':float(np.mean(support)),'loss':value})
                groups[row['family']].append(value)
        if not groups:
            raise ValueError('Missing actual internal calibration family observations')
        return float(np.mean([np.mean(values) for values in groups.values()])),records
    def save():
        save_file({key:value.detach().cpu().contiguous() for key,value in model.state_dict().items()},str(args.out/'selected.safetensors'))
    score,records=validate();best=(score,0);history=[{'epoch':0,'score':score,'rows':records}];save();print(f'calibration 0 {score:.5f}',flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.001)
    for epoch in range(1,81):
        optimizer.zero_grad();loss=objective();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step()
        print(f'epoch {epoch}/80 {float(loss.detach()):.5f}',flush=True)
        if epoch%16==0:
            value,records=validate();history.append({'epoch':epoch,'score':value,'rows':records});print(f'calibration {epoch} {value:.5f}',flush=True)
            if value<best[0]:best=(value,epoch);save()
    model.load_state_dict(load_file(args.out/'selected.safetensors'))
    (args.out/'audio').mkdir(mode=0o700)
    outputs=[]
    with torch.no_grad():
        for row,feature,_,_ in bank:
            for name,item in zip(('light','strong'),feature,strict=True):
                output,command=render(row,item)
                quant=np.rint(output*32768.).clip(-32768,32767).astype('<i2')
                path=args.out/'audio'/f'{row["id"]}-{name}.wav';_wav(path,quant.tobytes())
                outputs.append({**{k:row[k] for k in ('id','family','partition','style','text','source','source_sha256')},'arm':'hnr-'+name,'file':str(path),'sha256':digest(path),'samples':len(quant),'mean_abs_command':float(np.abs(command).mean())})
                print(f'replay {row["id"]} {name}',flush=True)
    write_json(args.out/'summary.json',{'scope':'Learned causal HNR controls with independently admitted physical response bounds, actual internal causal waveform calibration and reserved complete grade outputs. Independent lexical and identity gates required.',
               'registration_sha256':digest(args.grades/'registration.json'),'initial_score':history[0]['score'],'selected_score':best[0],'selected_epoch':best[1],
               'model_sha256':digest(args.out/'selected.safetensors'),'history':history,'rows':outputs})


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('grades','screen','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    fit(parser.parse_args())
