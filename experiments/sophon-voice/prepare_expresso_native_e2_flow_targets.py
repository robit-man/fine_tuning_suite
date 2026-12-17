"""Reuse exact training-only Expresso source recognition and released native codec caches."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_emitted_cadence import stage
from prepare_esd_native_e2_flow_targets import extract
from training_suite.evals.transcription import word_error_counts
from training_suite.training.sophon_voice.data import transcript_digest

CTC_PIN = 'cf2a49507a0effadb85ab3559bb862bc5f26cd7c950c649b0955bbe121cb2b76'
WHISPER_PIN = 'e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da'


def load(path):
    return read_pinned(path,digest(path))


def manifest(root):
    summary=load(root/'summary.json')
    return read_pinned(root/'manifest.json',summary['verification']['manifest_sha256'])


def register(args):
    main=args.expresso
    whole=main/'whole-delivery-fit'
    wide=whole/'whisper-training-source-expansion.11OD10'
    narrow=whole/'native-whisper-expanded-pairs.TN9G7y'
    emphasis=main/'local-native-control.wGyVe0/expand-marked-sources.7NgYaf'
    original_emphasis=main/'emphasis-corpus'
    human_clock=main/'delivery-native-training/human-clock'
    main_pin=load(main/'delivery-native-training/registered-word-targets.json')['input_sha256']['human']
    wa=load(wide/'admission.json')
    na=load(narrow/'train-admission.json')
    # The prior training-only sources retain their already verified split,
    # independent matching SHA-256 and published transcript.
    definitions=[
        (main/'corpus',human_clock/'recognition/summary.json',human_clock/'manifest.json',main_pin,None,None),
        (wide/'corpus',wide/'ctc/summary.json',wide/'corpus/word-clock-inputs.json',wa['ctc_sha256'],wide/'whisper.json',wa['whisper_sha256']),
        (narrow/'corpus',narrow/'train-ctc/summary.json',narrow/'corpus/train-ctc.json',na['ctc_sha256'],narrow/'train-whisper.json',na['whisper_sha256']),
        (emphasis/'corpus',emphasis/'recognition/summary.json',emphasis/'corpus/word-clock-inputs.json',digest(emphasis/'recognition/summary.json'),None,None),
        (original_emphasis,main/'emphasis-clock/recognition/summary.json',main/'emphasis-clock/manifest.json',digest(main/'emphasis-clock/recognition/summary.json'),None,None),
    ]
    sources={str(root):manifest(root) for root,*_ in definitions}
    reserved=wide/'independent-speaker-retry.qHBxmS/corpus'
    held=[row for corpus in list(sources.values())+[manifest(reserved)]
          for row in corpus['samples'] if row['split']!='train']
    blocked_text={transcript_digest(row['text_verbatim']) for row in held}
    blocked_audio={row['audio']['sha256'] for row in held}
    blocked_pcm={row['audio']['pcm_sha256'] for row in held}
    rows=[];omitted=[];pins=[];seen={}
    for root,ctc_path,in_path,ctc_pin,whisper_path,whisper_pin in definitions:
        ctc=read_pinned(ctc_path,ctc_pin)
        # Some earlier inputs had another name. Locate their sealed catalog
        # only by its recorded digest within the same corpus/receipt.
        if not in_path.exists() or digest(in_path)!=ctc['input_sha256']:
            possible=[path for path in (list(root.glob('*.json'))+list(ctc_path.parent.parent.glob('*.json')))
                      if digest(path)==ctc['input_sha256']]
            if len(possible)!=1:
                raise ValueError(f'Cannot find pinned source word-clock catalog for {ctc_path}')
            in_path=possible[0]
        if ctc['aligner_sha256']!=CTC_PIN:
            raise ValueError('Existing source CTC model differs from the frozen recognizer')
        cwords={row['parent']:row for row in ctc['rows']}
        whisper=read_pinned(whisper_path,whisper_pin) if whisper_path else None
        if whisper is not None and whisper['asr_model_sha256']!=WHISPER_PIN:
            raise ValueError('Existing source Whisper model differs from the frozen recognizer')
        wwords={row['id']:row for row in whisper['rows']} if whisper else {}
        pins.append({'corpus':str(root),'manifest_sha256':digest(root/'manifest.json'),'ctc':str(ctc_path),
                     'ctc_sha256':ctc_pin,'ctc_input':str(in_path),'ctc_input_sha256':ctc['input_sha256'],
                     'whisper':str(whisper_path) if whisper_path else None,'whisper_sha256':whisper_pin})
        for row in sources[str(root)]['samples']:
            if row['split']!='train':
                continue
            text=row['text_verbatim'];key=transcript_digest(text);audio=row['audio']
            item={'id':'expresso-'+row['id'],'speaker':'expresso-'+row['speaker_id'],'kind':'expressive-human-expresso',
                  'partition':'fit','family':key,'text':text,'style':'neutral' if row['style']=='default' else row['style'],
                  'source':str(root/audio['path']),'source_sha256':audio['sha256'],'samples':audio['frames'],
                  'source_recording':row['id'],'source_manifest_sha256':digest(root/'manifest.json')}
            if 'emphasis_span' in row:
                item['emphasis_span']=row['emphasis_span']
            if key in blocked_text or audio['sha256'] in blocked_audio or audio['pcm_sha256'] in blocked_pcm:
                omitted.append({**item,'reason':'Cross-corpus previously reserved script or waveform'})
                continue
            if row['id'] in seen:
                old=seen[row['id']]
                if old!=audio['sha256']:
                    raise ValueError('Same original Expresso recording ID has incompatible training PCM')
                continue
            seen[row['id']]=audio['sha256']
            c=cwords.get(row['id'])
            if c is None or c['hash']!=audio['sha256'] or word_error_counts(text,c['decoded'])[0]:
                omitted.append({**item,'reason':'Prior original source CTC is missing or has word edits'})
                continue
            if digest(Path(item['source']))!=audio['sha256']:
                raise ValueError('Previously registered training source changed')
            item['ctc_sha256']=ctc_pin
            item['ctc_transcript']=c['decoded']
            w=wwords.get(row['id'])
            if w:
                if w['input_sha256']!=audio['sha256'] or words(w['reference'])!=words(text):
                    raise ValueError('Prior source Whisper describes different audio or words')
                item['whisper_sha256']=whisper_pin;item['whisper_transcript']=w['transcript']
                if word_error_counts(text,w['transcript'])[0]:
                    omitted.append({**item,'reason':'Prior original source Whisper has word edits'})
                    continue
            rows.append(item)
    base=load(args.base/'registration.json')
    args.out.mkdir(exist_ok=True)
    write_json(args.out/'screen-registration.json',{
        'scope':'Previously verified fitting-only Expresso read and emphasis sources. Reuse original source CTC and prior exact independent Whisper, newly score only missing Whisper evidence on CTC-exact sources. Preserve reserved scripts and waveform fingerprints from all overlapping read cohorts. No held audio accessed.',
        'base_registration_sha256':digest(args.base/'registration.json'),'codec_sha256':base['codec_sha256'],
        'speaker_sha256':base['speaker_sha256'],'extractor_sha256':base['extractor_sha256'],
        'mel_source_sha256':base['mel_source_sha256'],'source_pins':pins,
        'rows':rows,'omitted':omitted,
    })
    lex=args.out/'lexical'
    (lex/'audio').mkdir(parents=True)
    catalog={}
    for row in rows:
        if 'whisper_transcript' in row:
            continue
        name=row['id'];dest=lex/'audio'/f'{name}.wav'
        dest.hardlink_to(Path(row['source']))
        catalog[name]={'id':name,'text':row['text'],'file':str(dest.relative_to(lex)),
                       'samples':row['samples'],'waveform_sha256':row['source_sha256'],
                       'sample_rate_hz':24000,'language':'en','max_arrival_gap_ms':None}
    stage(lex,catalog)
    write_json(args.out/'screen-counts.json',{'CTC_exact_candidates':len(rows),
        'cached_whisper_exact':sum('whisper_transcript' in row for row in rows),'new_whisper':len(catalog),
        'CTC_and_prior_whisper_exclusions':len(omitted),'styles':dict(Counter(row['style'] for row in rows))})


def admit(args):
    plan=load(args.out/'screen-registration.json')
    path=args.out/'lexical/whisper.json'
    missing=[row for row in plan['rows'] if 'whisper_transcript' not in row]
    scored={}
    if missing:
        data=load(path)
        if data['asr_model_sha256']!=WHISPER_PIN or data['catalog_sha256']!=digest(args.out/'lexical/whisper-input.json'):
            raise ValueError('New independent source Whisper evidence changed')
        scored={row['id']:row for row in data['rows']}
        if set(scored)!={row['id'] for row in missing}:
            raise ValueError('Incomplete new independent source Whisper')
    accepted=[];omitted=plan['omitted'].copy()
    for row in plan['rows']:
        if row['id'] in scored:
            record=scored[row['id']]
            if record['input_sha256']!=row['source_sha256'] or words(record['reference'])!=words(row['text']):
                raise ValueError('New source Whisper describes different audio or words')
            row['whisper_sha256']=digest(path)
            row['whisper_transcript']=record['transcript']
        if word_error_counts(row['text'],row['whisper_transcript'])[0]:
            omitted.append({**row,'reason':'Independent source Whisper has word edits'})
        else:
            accepted.append(row)
    # Reuse complete released frontend caches first; short-source oracle
    # matching speech-token features can supply target codes but not enrollment.
    caches={}
    for root in (args.expresso/'frontend',args.expresso/'emphasis-frontend'):
        contract=load(root/'contract.json')
        if contract['codec_sha256']!=plan['codec_sha256'] or contract['speaker_sha256']!=plan['speaker_sha256']:
            raise ValueError('Previously extracted Expresso features use a different frontend')
        for line in (root/'train.jsonl').read_text().splitlines():
            record=json.loads(line)
            if record['split']!='train':
                raise ValueError('Unexpected held Expresso cached acoustic feature')
            caches[record['wav_sha256']]=(root/record['feature_file'],record['feature_sha256'],record['codes'],True)
    oracle=args.expresso/'whole-delivery-fit/whisper-training-source-expansion.11OD10/whisper-human-codec-oracle.mNX5bV'
    for record in load(oracle/'features.json')['rows']:
        if record['duration_gate']:
            caches.setdefault(record['wav_sha256'],(oracle/record['feature_file'],record['feature_sha256'],record['codes'],False))
    references=defaultdict(list)
    for row in accepted:
        if hit:=caches.get(row['source_sha256']):
            path,pin,num,complete=hit
            if digest(path)!=pin:
                raise ValueError('Existing released Expresso speech feature changed')
            row.update(feature=str(path),feature_sha256=pin,code_count=num,complete_enrollment_cache=complete)
        if row['style']=='neutral' and row['samples']>=48000:
            references[row['speaker']].append(row)
    final=[]
    for row in accepted:
        eligible=[ref for ref in references[row['speaker']] if ref['family']!=row['family']
                  and words(ref['text'])!=words(row['text'])]
        if not eligible:
            omitted.append({**row,'reason':'No independent eligible same-voice neutral prompt'})
            continue
        ref=min(eligible,key=lambda item:(abs(item['samples']-96000),sha256((row['id']+item['id']).encode()).digest()))
        ref=dict(ref)
        if not ref.get('complete_enrollment_cache'):
            for key in ('feature','feature_sha256','code_count'):
                ref.pop(key,None)
        final.append({**row,'reference':ref})
    write_json(args.out/'admission.json',{
        'scope':'All actual dual-ASR-exact fitting-only Expresso sources with independent same-reader neutral script prompt. Measured source mels and original native codes; preserve non-admitted sources and reserved exclusions.',
        'screen_registration_sha256':digest(args.out/'screen-registration.json'),
        'base_registration_sha256':plan['base_registration_sha256'],
        'codec_sha256':plan['codec_sha256'],'speaker_sha256':plan['speaker_sha256'],
        'extractor_sha256':plan['extractor_sha256'],'mel_source_sha256':plan['mel_source_sha256'],
        'rows':final,'omitted':omitted,'style_counts':dict(Counter(row['style'] for row in final)),
        'cached_targets':sum('feature' in row for row in final),
    })


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('register','admit','extract'))
    for name in ('out','base','expresso','frontend','upstream'):
        cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args()
    if args.mode=='register':register(args)
    elif args.mode=='admit':admit(args)
    else:extract(args)
