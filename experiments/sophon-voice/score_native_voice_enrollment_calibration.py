"""Measure real same-speaker affect variability and similarity to the pinned default enrollment."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile
import torch
import torchaudio.compliance.kaldi as kaldi
from safetensors.numpy import load_file
from speechbrain.inference.classifiers import EncoderClassifier
from torchaudio.functional import resample

from audit_opening_breath import digest, read_pinned, write_json


def load(path):
    return read_pinned(path,digest(path))


def endpoint(row, corpus):
    if corpus=='provider':
        return {'id':row['id'],'speaker':row['speaker'],'family':row['script_family'],
                'style':row['requested_style'],'strength':row['requested_strength'],'text':row['text'],
                'source':row['source'],'sha256':row['sha256'],'samples':row['source_samples'],'corpus':corpus}
    return {'id':row['id'],'speaker':row['speaker'],'family':row['family'],'style':row['style'],
            'text':row['text'],'source':row['source'],'sha256':row['source_sha256'],'samples':row['samples'],'corpus':corpus}


def register(args):
    data=load(args.dataset/'summary.json')
    provider=load(args.provider/'capture/summary.json')
    records=[endpoint(row,'human-expression') for row in data['rows']
             if row['partition']=='fit' and row['kind']=='expressive-human']
    records.extend(endpoint(row,'provider') for row in provider['rows'] if row['partition']=='fit' and row['status']=='captured')
    neutral=defaultdict(list);groups=defaultdict(list)
    for row in records:
        groups[row['corpus'],row['speaker'],row['family']].append(row)
        if row['style']=='neutral':
            neutral[row['corpus']].append(row)
    pairs=[];omitted=[]
    for group,items in groups.items():
        own=[row for row in items if row['style']=='neutral']
        for row in items:
            if row['style']=='neutral':
                continue
            if not own:
                omitted.append({'id':row['id'],'reason':'No fitting same-speaker matched neutral source'})
                continue
            matched=min(own,key=lambda ref:(abs(ref['samples']-row['samples']),ref['id']))
            other=[ref for ref in neutral[row['corpus']] if ref['speaker']!=row['speaker']]
            if not other:
                omitted.append({'id':row['id'],'reason':'No different fitting speaker neutral source'})
                continue
            # Match exact text if available, otherwise select independently
            # from other-source readers by duration and stable source identity.
            impostor=min(other,key=lambda ref:(ref['text']!=row['text'],abs(ref['samples']-row['samples']),
                       sha256((row['id']+ref['id']).encode()).digest()))
            pairs.append({'id':row['id'],'corpus':row['corpus'],'style':row['style'],
                          'directed':row,'same_speaker':matched,'different_speaker':impostor,
                          'different_speaker_same_text':impostor['text']==row['text']})
    profile=load(args.profile/'voice-profile.json')
    combined=args.profile/'combined-reference.wav'
    if digest(combined)!=profile['conditioning']['combined_prompt_sha256'] or digest(args.voice)!=profile['new_voice_sha256']:
        raise ValueError('The three-recording original enrollment changed')
    args.out.mkdir(exist_ok=True)
    write_json(args.out/'registration.json',{
        'scope':'Prospective natural recorded source contrasts from fitting-only human expression and provider sources. Distinct speaker neutral controls matched on source text where available. Authentic three-recording preparation and baked default enrollment pinned. This calibrates speaker measurement; every prior acoustic acceptance guard remains in force.',
        'dataset_sha256':digest(args.dataset/'summary.json'),'provider_capture_sha256':digest(args.provider/'capture/summary.json'),
        'profile_sha256':digest(args.profile/'voice-profile.json'),'voice_sha256':digest(args.voice),
        'combined_reference':str(combined),'combined_reference_sha256':digest(combined),
        'voice_file':str(args.voice),'pairs':pairs,'omitted':omitted,
    })


def percentile(values):
    return {'n':len(values),'p05':float(np.quantile(values,.05)),
            'median':float(np.median(values)),'p95':float(np.quantile(values,.95))}


def score(args):
    root=args.out
    registration=load(root/'registration.json')
    teacher_manifest=load(args.teacher_manifest)
    for filename,pin in teacher_manifest['files'].items():
        if digest(args.teacher/filename)!=pin:
            raise ValueError('ECAPA speaker teacher changed')
    if digest(args.cam)!=args.cam_sha256:
        raise ValueError('Independent CAM++ speaker model changed')
    torch.set_num_threads(2)
    ecapa=EncoderClassifier.from_hparams(source=str(args.teacher),savedir=str(root/'teacher'),
        overrides={'pretrained_path':str(args.teacher)},run_opts={'device':'cpu'}).eval().requires_grad_(False)
    options=ort.SessionOptions()
    options.intra_op_num_threads=2;options.inter_op_num_threads=1
    cam=ort.InferenceSession(str(args.cam),sess_options=options,providers=['CPUExecutionProvider'])
    name=cam.get_inputs()[0].name
    directory=root/'speaker-vectors';directory.mkdir(exist_ok=True)
    cache={}
    model_pin=sha256((digest(args.teacher_manifest)+args.cam_sha256).encode()).hexdigest()
    cache_manifest=root/'vector-model.json'
    if cache_manifest.exists():
        if load(cache_manifest)['model_pin']!=model_pin:
            raise ValueError('Do not reuse vectors from a different speaker model')
    else:
        write_json(cache_manifest,{'model_pin':model_pin,'teacher_manifest_sha256':digest(args.teacher_manifest),'cam_sha256':args.cam_sha256})

    def vector(file,pin):
        file=Path(file)
        if pin in cache:
            return cache[pin]
        if digest(file)!=pin:
            raise ValueError('Original-level speaker source changed')
        path=directory/f'{pin}.npz'
        if path.exists():
            with np.load(path) as stored:
                if stored['source_sha256'].item()!=pin or stored['model_pin'].item()!=model_pin:
                    raise ValueError('Previous original PCM vector provenance changed')
                embeddings=stored['cam'],stored['ecapa']
        else:
            audio,rate=soundfile.read(file,dtype='float32')
            if audio.ndim!=1 or rate<=0 or not np.isfinite(audio).all():
                raise ValueError('Expected a finite original mono speaker recording')
            signal=resample(torch.from_numpy(audio)[None],rate,16000)
            with torch.no_grad():
                voice=torch.nn.functional.normalize(ecapa.encode_batch(signal).flatten(),dim=0).cpu().numpy()
                fb=kaldi.fbank(signal,num_mel_bins=80,dither=0,sample_frequency=16000)
                fb-=fb.mean(0,keepdim=True)
            c,=cam.run(None,{name:fb[None].numpy()})
            c=c.reshape(-1);c/=np.linalg.norm(c)
            if not np.isfinite(c).all() or not np.isfinite(voice).all():
                raise ValueError('Non-finite speaker embeddings')
            embeddings=c,voice
            tmp=path.with_suffix('.tmp.npz')
            np.savez(tmp,cam=c,ecapa=voice,source_sha256=pin,model_pin=model_pin)
            tmp.replace(path)
        cache[pin]=embeddings
        return embeddings

    def pair(a,b):
        va,vb=(vector(row['source'],row['sha256']) for row in (a,b))
        return {'cam':float(va[0]@vb[0]),'ecapa':float(va[1]@vb[1])}

    source_receipt=root/'source-calibration.json'
    if not source_receipt.exists():
        rows=[];groups=defaultdict(list)
        for item in registration['pairs']:
            values={'id':item['id'],'corpus':item['corpus'],'style':item['style'],
                    'same':pair(item['directed'],item['same_speaker']),
                    'different':pair(item['directed'],item['different_speaker']),
                    'different_speaker_same_text':item['different_speaker_same_text']}
            rows.append(values)
            groups[item['corpus'],item['style']].append(values)
            print(f'identity calibration {len(rows)}/{len(registration["pairs"])} {item["corpus"]} {item["style"]}',flush=True)
        summary={}
        for (corpus,style),items in sorted(groups.items()):
            group={'pairs':len(items),'different_speaker_same_text':sum(row['different_speaker_same_text'] for row in items)}
            for axis in ('cam','ecapa'):
                same=[row['same'][axis] for row in items];different=[row['different'][axis] for row in items]
                group[axis]={'same':percentile(same),'different':percentile(different),
                             'paired_same_above_different':sum(a>b for a,b in zip(same,different)),
                             'same_above_point98':sum(value>=.98 for value in same)}
            summary.setdefault(corpus,{})[style]=group
        write_json(source_receipt,{'scope':'Real fitting-source speaker variation across expression, same-text within speaker and different speaker neutral controls. No generated candidate or held data used to choose a threshold.',
            'registration_sha256':digest(root/'registration.json'),'model_pin':model_pin,'summary':summary,'rows':rows})
    if not args.capture:
        return
    if digest(Path(registration['voice_file']))!=registration['voice_sha256']:
        raise ValueError('Baked default speaker embedding changed')
    baked=load_file(registration['voice_file'])['spk.en'].reshape(-1).astype(np.float32)
    baked/=np.linalg.norm(baked)
    prompt=vector(registration['combined_reference'],registration['combined_reference_sha256'])
    rows=[];groups=defaultdict(list);capture_pins={}
    for path in args.capture:
        receipt=load(path)
        capture_pins[str(path)]=digest(path)
        for item in receipt['rows']:
            if 'default-voice' not in item['group']:
                continue
            v=vector(item['file'],item['sha256'])
            row={'id':item['id'],'group':item['group'],'partition':item['partition'],'arm':item['arm'],
                 'capture':str(path),'sha256':item['sha256'],'cam_baked':float(v[0]@baked),
                 'cam_combined':float(v[0]@prompt[0]),'ecapa_combined':float(v[1]@prompt[1])}
            rows.append(row);groups[str(path),item['partition'],item['group']].append(row)
            print(f'enrollment comparison {len(rows)} {item["arm"]} {item["id"]}',flush=True)
    summary={}
    for (path,partition,group),items in groups.items():
        summary.setdefault(path,{}).setdefault(partition,{})[group]={
            axis:percentile([row[axis] for row in items]) for axis in ('cam_baked','cam_combined','ecapa_combined')}
    write_json(args.enrollment_out or root/'enrollment-comparison.json',{'scope':'Actual default voice similarity to exact prepared original three-reference enrollment and baked speaker profile. Conditioning resemblance, not a disjoint-speaker-session verification or a replacement for paired stock-relative decoder guards.',
        'registration_sha256':digest(root/'registration.json'),'model_pin':model_pin,'capture_sha256':capture_pins,'summary':summary,'rows':rows})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('register','score'))
    for name in ('out','dataset','provider','profile','voice','teacher','teacher-manifest','cam'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--cam-sha256')
    cli.add_argument('--capture',type=Path,action='append',default=[])
    cli.add_argument('--enrollment-out',type=Path)
    args=cli.parse_args()
    register(args) if args.mode=='register' else score(args)
