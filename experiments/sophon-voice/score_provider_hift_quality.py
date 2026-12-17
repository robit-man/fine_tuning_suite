"""Independently score actual provider HiFT oracle recordings with cached source scores and word clocks."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median
import math

import torch
import torchaudio

from admit_whisper_word_pairs import supported_words
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from fit_emitted_cadence import stage
from score_native_audibility import evaluate, measures
from score_native_reference_free_quality import METRICS
from training_suite.evals.transcription import word_error_counts


def load(path):
    return read_pinned(path,digest(path))


def prepare(root,teacher):
    capture=load(root/'capture/summary.json')
    old=load(teacher/'lexical/absolute-audibility.json')
    cached={row['sha256']:row for row in old['rows']}
    known={pin:{'archive':'teacher','name':row['id'],'sha256':pin} for pin,row in cached.items()}
    lex=root/'lexical';lex.mkdir();(lex/'audio').mkdir()
    catalog={};members=[]
    for row in capture['rows']:
        for arm,take in row['takes'].items():
            path=Path(take['file']);pin=take['sha256']
            if digest(path)!=pin:
                raise ValueError('Changed actual oracle waveform')
            if pin not in known:
                name=f'{row["id"]}-{arm}'
                dest=lex/'audio'/f'{name}.wav';dest.hardlink_to(path)
                catalog[name]={'id':name,'text':row['text'],'file':str(dest.relative_to(lex)),'samples':take['samples'],'waveform_sha256':pin,'sample_rate_hz':24000,'language':'en','max_arrival_gap_ms':None}
                known[pin]={'archive':'new','name':name,'sha256':pin}
            members.append({**{key:row[key] for key in ('id','text','family','partition','requested_style','requested_strength')},'arm':arm,
                            'source':{'archive':'provider','name':row['id'],'sha256':row['sha256']},'source_path':row['source'],
                            'target':known[pin],'target_path':take['file'],'teacher_pcm_exact':take['teacher_pcm_exact']})
    stage(lex,catalog)
    write_json(lex/'plan.json',{'scope':'Deduplicate oracle waveforms. Preserve already scored byte-identical code teacher PCM and raw provider clocks; independently evaluate only new actual native oracle audio.',
               'render_sha256':digest(root/'capture/summary.json'),'teacher_audibility_sha256':digest(teacher/'lexical/absolute-audibility.json'),'new_unique_wavs':len(catalog),'members':members})


def quality(root,teacher,models):
    previous=load(teacher/'reference-free-quality.json');manifest=load(models/'model.json')
    if previous['model_sha256']!=digest(models/'model.json') or manifest['torch']!=torch.__version__ or manifest['torchaudio']!=torchaudio.__version__:
        raise ValueError('Cannot reuse quality scores from a different model identity')
    for row in manifest['checkpoint_files']:
        if digest(models/row['file'])!=row['sha256']:
            raise ValueError('Quality estimator weight changed')
    cache={}
    for row in previous['rows']:
        for role in ('source','target'):
            cache[row[role+'_sha256']]=row[role+'_scores']
    plan=load(root/'lexical/plan.json')
    pending={}
    for row in plan['members']:
        for role in ('source','target'):
            pin=row[role]['sha256']
            if pin not in cache:
                pending.setdefault(pin,row[role+'_path'])
    torch.set_num_threads(2);torch.hub.set_dir(str(models/'hub'))
    bundle=torchaudio.pipelines.SQUIM_OBJECTIVE
    model=bundle.get_model().cpu().eval().requires_grad_(False)
    with torch.inference_mode():
        for index,(pin,path) in enumerate(pending.items(),1):
            signal=torchaudio.functional.resample(torch.from_numpy(pcm16(Path(path),pin).copy())[None].float(),24000,bundle.sample_rate)
            try:
                result=[float(value.flatten()[0]) for value in model(signal)]
                if len(result)!=len(METRICS) or not all(math.isfinite(value) for value in result):
                    raise ValueError('Invalid speech enhancement estimate')
            except (ValueError,RuntimeError) as error:
                cache[pin]={'status':'failed','reason':str(error),'file':path}
            else:
                cache[pin]={'status':'scored','file':path,**dict(zip(METRICS,result,strict=True))}
            print(f'quality {index}/{len(pending)}',flush=True)
    result=[]
    for row in plan['members']:
        result.append({**row,'source_quality':cache[row['source']['sha256']],'target_quality':cache[row['target']['sha256']]})
    write_json(root/'quality.json',{'scope':'Independent reference-free SQUIM objective estimates for original-level oracle PCM. Reuse prior actual provider and native-code scores by SHA-256 with the same estimator.',
               'model_sha256':digest(models/'model.json'),'new_unique_wavs':len(pending),'new_scored':sum(cache[pin]['status']=='scored' for pin in pending),'rows':result})


def score(root,teacher):
    from qualify_provider_codec_teachers import provider_clocks
    plan=load(root/'lexical/plan.json')
    old=read_pinned(teacher/'lexical/absolute-audibility.json',plan['teacher_audibility_sha256'])
    actual=evaluate(root/'lexical') if plan['new_unique_wavs'] else {'rows':[],'summary':{'recordings':0}}
    write_json(root/'lexical/absolute-audibility.json',actual)
    results={row['sha256']:row for row in old['rows']+actual['rows']}
    quality=load(root/'quality.json')
    estimates={(row['id'],row['arm']):row for row in quality['rows']}
    sources={};archives={};rows=[]
    for row in plan['members']:
        identifier=row['id'];pin=row['source']['sha256'];path=Path(row['source_path'])
        if pin not in sources:
            folder=path.parent.parent
            if folder not in archives:
                archives[folder]=provider_clocks(folder)
            a,b=archives[folder];ctc,whisper=a[identifier],b[identifier]
            if ctc['hash']!=pin or whisper['input_sha256']!=pin:
                raise ValueError('Provider reference clocks changed')
            spans=supported_words(row['text'],ctc,whisper)
            edits=[word_error_counts(row['text'],ctc['decoded'])[0],word_error_counts(row['text'],whisper['transcript'])[0]]
            sources[pin]={'word_edits':edits,'both_transcripts_exact':not any(edits),**measures(pcm16(path,pin),spans,words(row['text']))}
        source=sources[pin];target=results[row['target']['sha256']];estimate=estimates[identifier,row['arm']]
        rows.append({**row,'source_metrics':source,'target_metrics':target,'source_quality':estimate['source_quality'],'target_quality':estimate['target_quality']})
    groups=defaultdict(list)
    for row in rows:groups[row['partition'],row['arm']].append(row)
    summary={}
    for (part,arm),group in sorted(groups.items()):
        available=[row for row in group if row['source_quality']['status']==row['target_quality']['status']=='scored']
        packet=[row['target_metrics']['packet_modulation_db'] for row in group if row['target_metrics']['packet_modulation_db'] is not None]
        summary.setdefault(part,{})[arm]={'takes':len(group),'both_exact':sum(row['target_metrics']['both_transcripts_exact'] for row in group),
            'final_word_supported':sum(row['target_metrics']['final_word_supported'] for row in group),'teacher_pcm_exact':sum(row['teacher_pcm_exact'] for row in group),
            'ctc_edits':sum(row['target_metrics']['word_edits'][0] for row in group),'whisper_edits':sum(row['target_metrics']['word_edits'][1] for row in group),
            'peak_breaches':sum(row['target_metrics']['oversampled_peak_dbfs']>0. for row in group),'median_packet_db':median(packet) if packet else None,
            'quality_scored':len(available),'quality':{key:{'source':median(row['source_quality'][key] for row in available),'target':median(row['target_quality'][key] for row in available)} for key in METRICS} if available else {}}
    write_json(root/'decision.json',{'scope':'Actual original causal/whole native vocoder quality ceiling against measured provider mel and generated E2 mel. Preserve voice differences, original PCM gain, complete independent word and quality denominators. Diagnostic only.',
                                    'summary':summary,'rows':rows})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('prepare','quality','score'))
    cli.add_argument('--root',type=Path,required=True);cli.add_argument('--teacher',type=Path,required=True);cli.add_argument('--models',type=Path)
    args=cli.parse_args()
    if args.mode=='prepare':prepare(args.root,args.teacher)
    elif args.mode=='quality':quality(args.root,args.teacher,args.models)
    else:score(args.root,args.teacher)
