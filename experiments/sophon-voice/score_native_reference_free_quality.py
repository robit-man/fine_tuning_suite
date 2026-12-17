"""Estimate speech enhancement quality on original-level PCM using pinned SQUIM objective weights."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median
import math

import torch
import torchaudio

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json


METRICS = ('estimated_stoi','estimated_pesq','estimated_si_sdr_db')


def load(path):
    return read_pinned(path,digest(path))


def comparisons(root, mode):
    if mode=='generated':
        return [{'id':row['id'],'partition':row['partition'],'arm':row['arm'],
                 'source':row['source_path'],'source_sha256':row['source']['sha256'],
                 'target':row['target_path'],'target_sha256':row['target']['sha256']} for row in load(root/'lexical/plan.json')['members']]
    capture=load(root/'capture/summary.json')
    return [{'id':row['id'],'partition':row['partition'],'arm':'provider-code-native',
             'source':row['source'],'source_sha256':row['sha256'],'target':row['file'],'target_sha256':row['pcm_sha256']}
            for row in capture['rows'] if row['status']=='captured']


def evaluate(args):
    manifest=load(args.models/'model.json')
    if manifest['torch']!=torch.__version__ or manifest['torchaudio']!=torchaudio.__version__:
        raise ValueError('Speech enhancement estimator versions differ from the pinned installation')
    for row in manifest['checkpoint_files']:
        path=args.models/row['file']
        if digest(path)!=row['sha256']:
            raise ValueError('Speech enhancement estimator weight identity changed')
    torch.set_num_threads(2)
    torch.hub.set_dir(str(args.models/'hub'))
    bundle=torchaudio.pipelines.SQUIM_OBJECTIVE
    if bundle.sample_rate!=manifest['sample_rate']:
        raise ValueError('Unexpected speech assessment input sample rate')
    model=bundle.get_model().cpu().eval().requires_grad_(False)
    pairs=comparisons(args.root,args.mode)
    files={}
    for pair in pairs:
        for role in ('source','target'):
            files.setdefault(pair[role+'_sha256'],pair[role])
    scores={}
    with torch.inference_mode():
        for index,(pin,file) in enumerate(files.items(),1):
            waveform=pcm16(Path(file),pin)
            signal=torchaudio.functional.resample(torch.from_numpy(waveform.copy())[None].float(),24000,bundle.sample_rate)
            # Preserve original PCM level. The public model estimates the metrics
            # from speech alone and requires 16 kHz input.
            try:
                values=[float(value.flatten()[0]) for value in model(signal)]
                if len(values)!=len(METRICS) or not all(math.isfinite(value) for value in values):
                    raise ValueError('Nonfinite model scores')
            except (RuntimeError,ValueError) as error:
                scores[pin]={'file':file,'status':'failed','reason':str(error)}
            else:
                scores[pin]={'file':file,'status':'scored',**dict(zip(METRICS,values,strict=True))}
            print(f'quality {index}/{len(files)}',flush=True)
    rows=[]; groups=defaultdict(list)
    for pair in pairs:
        source=scores[pair['source_sha256']];target=scores[pair['target_sha256']]
        available=source['status']==target['status']=='scored'
        row={**pair,'scored':available,'source_scores':source,'target_scores':target,
             'delta':{metric:target[metric]-source[metric] for metric in METRICS} if available else None}
        groups[(pair['partition'],pair['arm'])].append(row);rows.append(row)
    summary={}
    for (partition,arm),group in sorted(groups.items()):
        scored=[row for row in group if row['scored']]
        summary.setdefault(partition,{})[arm]={'pairs':len(group),'scored':len(scored),'missing':len(group)-len(scored),
            'medians':{metric:{'source':median(row['source_scores'][metric] for row in scored),'target':median(row['target_scores'][metric] for row in scored),
                               'paired_delta':median(row['delta'][metric] for row in scored)} for metric in METRICS} if scored else {}}
    write_json(args.out,{'scope':'Reference-free SQUIM objective model estimates of STOI, PESQ and SI-SDR on original-level resampled PCM. Speech-enhancement estimates are ancillary evidence, independent from ASR and human affect/naturalness ratings. Preserve all missing scores and partitions.',
                         'documentation':manifest['documentation'],'model_sha256':digest(args.models/'model.json'),'unique_wavs':len(files),
                         'scored_wavs':sum(row['status']=='scored' for row in scores.values()),'summary':summary,'rows':rows})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('generated','provider'))
    for name in ('models','root','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    evaluate(cli.parse_args())
