"""Recover unused fitting-only source diversity with independent native enrollment."""

from argparse import ArgumentParser
from collections import defaultdict, Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import importlib.util
import json
import wave

from audit_opening_breath import digest, read_pinned, write_json
from score_e2_word_progress import verify_manifest
from training_suite.evals.transcription import word_error_counts
from training_suite.training.sophon_voice.data import transcript_digest


def load(path):
    return read_pinned(path,digest(path))


def reserved(p0,base,teacher):
    original=load(p0/'prior-holdouts.json')
    texts=set(original.get('text_sha256',[]))
    hashes=set(original.get('audio_sha256',[]))
    for row in load(base/'registration.json')['rows']:
        if row['partition']!='fit':
            texts.add(transcript_digest(row['text']));hashes.add(row['source_sha256'])
    for row in load(teacher/'capture/summary.json')['rows']:
        if row['partition']!='fit':
            texts.add(transcript_digest(row['text']));hashes.add(row['sha256'])
    panel=load(Path(__file__).with_name('voice_parity_panel.json'))
    for family in panel['families']:
        for case in family['cases']:
            texts.add(transcript_digest(case if isinstance(case,str) else case['text']))
    return texts,hashes


def register(args):
    import pyarrow.parquet as pq
    base=load(args.base/'registration.json')
    initial=load(args.initial/'registration.json')
    existing={row['source_sha256'] for row in base['rows']}
    protected_text,protected_audio=reserved(args.p0,args.base,args.teacher)
    lib=args.p0/'deployable/libritts-r'
    manifest=load(lib/'manifest.json')
    original_ids={row['id'] for row in manifest['samples']}
    prior_training_chapters=defaultdict(set)
    for item in manifest['samples']:
        if item['split']=='train':
            prior_training_chapters[item['speaker_id'].split(':')[-1]].add(item['session_id'].split(':')[-1])
        else:
            protected_text.add(transcript_digest(item['text_verbatim']));protected_audio.add(item['audio']['sha256'])
    artifact=next(item for source in manifest['sources'].values() for item in source['artifacts'] if item['path']=='source/train.parquet')
    parquet_path=lib/artifact['path']
    if digest(parquet_path)!=artifact['sha256']:
        raise ValueError('Pinned original public training shard changed')
    args.out.mkdir(exist_ok=True);lex=args.out/'lexical';lex.mkdir();(lex/'audio').mkdir()
    parquet=pq.ParquetFile(parquet_path)
    candidates=defaultdict(list)
    for batch in parquet.iter_batches(batch_size=64,columns=['id','speaker_id','chapter_id','text_original','audio']):
        for record in batch.to_pylist():
            speaker=record['speaker_id'];chapter=record['chapter_id'];key=record['id'];text=record['text_original'].strip()
            if key in original_ids or speaker not in prior_training_chapters or chapter in prior_training_chapters[speaker]:
                continue
            if transcript_digest(text) in protected_text:
                continue
            raw=record['audio']['bytes'];pin=sha256(raw).hexdigest()
            if pin in existing or pin in protected_audio:
                continue
            with wave.open(BytesIO(raw),'rb') as stream:
                if (stream.getframerate(),stream.getnchannels(),stream.getsampwidth())!=(24000,1,2):
                    raise ValueError('Original archived training PCM geometry changed')
                samples=stream.getnframes()
            if 24000<=samples<=24000*15:
                candidates[speaker,chapter].append((record,pin,samples))
    new_humans=[]
    for (speaker,chapter),items in sorted(candidates.items()):
        # All available alternate-chapter recordings for the previously
        # omitted training speaker, a small deterministic session supplement
        # for other existing speakers. Do not flood the expressive mixture.
        count=len(items) if speaker=='6367' else min(3,len(items))
        selected=sorted(items,key=lambda value:sha256(value[1].encode()).digest())[:count]
        for record,pin,samples in selected:
            name='human-'+record['id'];path=lex/'audio'/f'{name}.wav';path.write_bytes(record['audio']['bytes'])
            new_humans.append({'id':name,'kind':'human','speaker':f'libritts-r:{speaker}','family':f'chapter:{chapter}',
                'text':record['text_original'].strip(),'style':'read narration','partition':'fit','samples':samples,
                'source':str(path),'source_sha256':pin,'source_row_id':record['id']})
    expected_speakers={row['speaker'] for row in initial['omitted'] if row['kind']=='human' and row['partition']=='fit'}
    existing_omitted=[row for row in initial['omitted'] if row['kind']=='human' and row['partition']=='fit' and row['speaker'] in expected_speakers]
    provider=[];excluded=[];seen=set(existing);voice_ids={}
    for path in args.provider:
        verify_manifest(path/'label-evidence.sha256')
        labeled=load(path/'labeled-corpus.json')
        if labeled['corpus_sha256']!=digest(path/'corpus.json') or labeled['ctc_sha256']!=digest(path/'ctc/summary.json') or labeled['whisper_sha256']!=digest(path/'whisper.json'):
            raise ValueError('Archived synthetic source clocks changed')
        ctc={r['parent']:r for r in load(path/'ctc/summary.json')['rows']};whisper={r['id']:r for r in load(path/'whisper.json')['rows']}
        for row in labeled['rows']:
            if row['sha256'] in seen:
                continue
            seen.add(row['sha256']);name=row['id'];text=row['text'];reason=None
            if row['split']!='train' or not row['synthetic'] or row['status']!='captured':
                reason='Not original training source'
            elif transcript_digest(text) in protected_text or row['sha256'] in protected_audio:
                reason='Reserved actual evaluation source or text'
            else:
                a,b=ctc[name],whisper[name]
                if a['hash']!=row['sha256'] or b['input_sha256']!=row['sha256']:
                    raise ValueError('Original provider source waveform and independent clocks disagree')
                if word_error_counts(text,a['decoded'])[0] or word_error_counts(text,b['transcript'])[0] or not row['lexical_exact_both']:
                    reason='Original independent source word gate missed'
            if reason:
                excluded.append({'id':name,'source_sha256':row['sha256'],'reason':reason});continue
            voice=row['speaker'];voice_id=row['provider_voice_id']
            if voice in voice_ids and voice_ids[voice]!=voice_id:
                raise ValueError('Archived provider speaker identity changed')
            voice_ids[voice]=voice_id
            source=path/row['file']
            if digest(source)!=row['sha256']:
                raise ValueError('Original fitting provider PCM changed')
            provider.append({'id':'texture-'+name,'kind':'provider','speaker':voice,'provider_voice_id':voice_id,
                'family':row['script_family'],'text':text,'style':row['requested_style'],'requested_cue':row.get('requested_cue'),
                'requested_strength':row['requested_strength'],'partition':'fit','source':str(source),'source_sha256':row['sha256'],
                'samples':row['samples'],'word_clock_source':str(path/'labeled-corpus.json')})
    # Existing George prompts have the same released provider voice ID.
    if 'george' in voice_ids and voice_ids['george']!='JBFqnCBsd6RMkjVDRZzb':
        raise ValueError('New George texture sources differ from released provider fitting voice')
    inputs=[{'id':r['id'],'file':str(Path(r['source']).relative_to(lex)),'waveform_sha256':r['source_sha256'],'text':r['text'],
             'samples':r['samples'],'language':'en','max_arrival_gap_ms':None} for r in new_humans]
    write_json(lex/'whisper-input.json',{'cases':inputs})
    write_json(lex/'ctc-input.json',{'review':[{'parent':row['id'],'annotation':row['text'],'review_stratum':'fitting',
        'speaker':'source','playback':{'file':row['file'],'sha256':row['waveform_sha256']}} for row in inputs]})
    write_json(args.out/'screen-registration.json',{'scope':'Unused original fitting-only archived source sessions and previously independently word-admitted synthetic texture recordings. Preserve original internal and diagnostic provider partitions and held script hashes. Current active fit unchanged.',
        'base_registration_sha256':digest(args.base/'registration.json'),'initial_registration_sha256':digest(args.initial/'registration.json'),
        'source_parquet_sha256':artifact['sha256'],'codec_sha256':initial['codec_sha256'],'speaker_sha256':initial['speaker_sha256'],
        'extractor_sha256':initial['extractor_sha256'],'mel_source_sha256':initial['mel_source_sha256'],
        'new_human':new_humans,'provider':provider,'existing_omitted':existing_omitted,'excluded':excluded})


def admit(args):
    from compare_native_expression import read_clocks, word_catalog
    plan=load(args.out/'screen-registration.json');base=load(args.base/'registration.json')
    if plan['base_registration_sha256']!=digest(args.base/'registration.json'):
        raise ValueError('Current native fitting registration changed')
    lex=args.out/'lexical';catalog=word_catalog(lex);ctc,whisper=read_clocks(lex,catalog)
    rows=list(plan['provider']);excluded=list(plan['excluded'])
    for row in plan['new_human']:
        key=row['id'];a,b=ctc[key],whisper[key]
        if not (a['hash']==b['input_sha256']==row['source_sha256']==digest(Path(row['source']))):
            raise ValueError('New original training waveform changed')
        if word_error_counts(row['text'],a['decoded'])[0] or word_error_counts(row['text'],b['transcript'])[0]:
            excluded.append({'id':key,'reason':'New original source independent words missed','source_sha256':row['source_sha256']})
        else:
            rows.append(row)
    references=defaultdict(list)
    for row in [*base['rows'],*rows,*plan['existing_omitted']]:
        if row['partition']=='fit' and row.get('kind') in ('human','provider') and row.get('style') in ('neutral','read narration') and row.get('samples',0)>=48000:
            references[row['speaker']].append(row)
    accepted=[]
    for row in [*rows,*plan['existing_omitted']]:
        candidates=[ref for ref in references[row['speaker']] if ref['source_sha256']!=row['source_sha256'] and ref.get('family')!=row.get('family')
            and transcript_digest(ref['text'])!=transcript_digest(row['text'])]
        if not candidates:
            excluded.append({'id':row['id'],'reason':'No independent same-speaker fitting reference after supplement','source_sha256':row['source_sha256']});continue
        reference=min(candidates,key=lambda item:(abs(item['samples']-96000),sha256((row['id']+item['id']).encode()).digest()))
        accepted.append({**row,'reference':{key:reference[key] for key in ('id','kind','speaker','family','text','style','source','source_sha256','samples','partition','feature','feature_sha256','code_count') if key in reference}})
    if len({row['source_sha256'] for row in accepted})!=len(accepted):
        raise ValueError('Duplicate supplemental fitting sources')
    write_json(args.out/'admission.json',{'scope':'Original synthetic and human fitting-only measured source targets, exact two-clock source words and independent different-text/family same-reader references.',
        'screen_registration_sha256':digest(args.out/'screen-registration.json'),**{key:plan[key] for key in ('codec_sha256','speaker_sha256','extractor_sha256','mel_source_sha256')},
        'rows':accepted,'omitted':excluded,'kind_counts':dict(Counter(row['kind'] for row in accepted)),'speaker_counts':dict(Counter(row['speaker'] for row in accepted))})


def extract(args):
    import torch
    from safetensors.torch import save_file
    from capture_provider_codec_teachers import extract_codes
    from prepare_native_e2_flow_targets import prepare
    data=load(args.out/'admission.json')
    if digest(args.frontend/'speech_tokenizer_v3.onnx')!=data['codec_sha256']:
        raise ValueError('Original released tokenizer changed')
    script=args.upstream/'e2e/plugin/sophon_realtime/clone.py'
    if digest(script)!=data['extractor_sha256']:
        raise ValueError('Original native enrollment frontend changed')
    spec=importlib.util.spec_from_file_location('supplement_clone',script);clone=importlib.util.module_from_spec(spec);spec.loader.exec_module(clone)
    torch.set_num_threads(2)
    features=args.out/'codes';features.mkdir();prompts=args.out/'reference-features';prompts.mkdir()
    reference_cache={}
    for index,row in enumerate(data['rows'],1):
        if 'feature' not in row:
            source=Path(row['source']);codes,samples=extract_codes(source,args.frontend,clone)
            if digest(source)!=row['source_sha256'] or samples!=row['samples']:
                raise ValueError('New source exact native code extraction changed waveform')
            path=features/(row['source_sha256']+'.safetensors');save_file({'speech_token':codes.contiguous()},str(path))
            row.update(feature=str(path),feature_sha256=digest(path),code_count=codes.numel())
        reference=row['reference'];pin=reference['source_sha256']
        if reference['kind']=='human' and 'feature' not in reference:
            if pin not in reference_cache:
                source=Path(reference['source'])
                if digest(source)!=pin:
                    raise ValueError('New independent human prompt changed')
                profile=clone.from_clip(str(source),str(args.frontend))
                path=prompts/(pin+'.safetensors');save_file({key:value.contiguous().cpu() for key,value in profile.items() if isinstance(value,torch.Tensor)},str(path))
                reference_cache[pin]=(str(path),digest(path))
            reference['feature'],reference['feature_sha256']=reference_cache[pin]
        print(f'code {index}/{len(data["rows"])}',flush=True)
    write_json(args.out/'registration.json',data)
    prepare(args.out,args.upstream,args.frontend,args.out/'dataset')


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','admit','extract'))
    for name in ('p0','base','initial','teacher','out','frontend','upstream'):cli.add_argument('--'+name,type=Path)
    cli.add_argument('--provider',type=Path,action='append',default=[])
    args=cli.parse_args()
    if args.mode=='register':register(args)
    elif args.mode=='admit':admit(args)
    else:extract(args)
