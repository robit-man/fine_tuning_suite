"""Register original archived graded provider timing pairs from sealed fitting sources."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import os

from audit_opening_breath import digest, read_pinned, words, write_json
from compare_native_expression import verified_word_clocks, word_catalog
from prepare_fitting_provider_duration_references import duration
from prepare_native_duration_code_targets import consensus, normalized
from training_suite.sophon_affect import STYLES


def prepare(args):
    admitted = read_pinned(args.admission,args.admission_sha256)
    runtime = read_pinned(args.acoustic_registration,args.acoustic_sha256)
    original = read_pinned(args.original_duration,args.original_duration_sha256)
    fresh = read_pinned(args.fresh_duration,args.fresh_duration_sha256)
    protected = {normalized(row['text']) for row in runtime['rows'] if row['partition']!='fit' and row.get('text')}
    previous = {normalized(row['text']) for row in original['fitting_rows']} | {normalized(row['text']) for row in fresh['rows']}
    for path,pin in original['held_registration_sha256'].items():
        panel = read_pinned(Path(path),pin)
        for row in panel.get('groups',panel.get('rows',[])):
            for field in ('text','spoken_reply'):
                if isinstance(row.get(field),str):
                    protected.add(normalized(row[field]))
    fitted = {row['id']:row for row in runtime['rows'] if row['partition']=='fit' and row['kind']=='provider'}
    groups = defaultdict(list)
    for row in admitted['rows']:
        match=fitted.get(row['id'])
        if match is None:
            continue
        if (row['partition']!='fit' or any(row[k]!=match[k] for k in ('source_sha256','text','style','speaker','provider_voice_id','requested_strength'))):
            raise ValueError('Archived provider fitting admission changed')
        groups[(row['speaker'],row['provider_voice_id'],row['text'])].append(row)
    out=args.out
    out.mkdir(mode=0o700,exist_ok=True)
    (out/'audio').mkdir(mode=0o700)
    rows, coverage, speaker_rows, excluded = [], [], [], []
    source_clocks = {}
    archived_pins = {}

    def take(row):
        labels = Path(row['word_clock_source'])
        root = labels.parent
        if root not in source_clocks:
            manifest = root/'label-evidence.sha256'
            if not manifest.is_file():
                manifest = root/'labeled-evidence.sha256'
            if not manifest.is_file():
                raise ValueError('Original archived labels have no sealed independent clocks')
            catalog = word_catalog(root)
            clocks = verified_word_clocks(root,catalog,evidence_name=manifest.name)
            labeled = read_pinned(labels,digest(labels))
            source_clocks[root]=(catalog,clocks,{item['id']:item for item in labeled['rows']})
            archived_pins[str(manifest)]=digest(manifest)
        catalog, clocks, labeled = source_clocks[root]
        key=row['original_corpus_id'];saved=labeled[key];original_audio=Path(row['source'])
        if (saved['split']!='train' or saved['text']!=row['text'] or saved['speaker']!=row['speaker']
                or saved['provider_voice_id']!=row['provider_voice_id'] or saved['requested_style']!=row['style']
                or saved['requested_strength']!=row['requested_strength'] or digest(original_audio)!=row['source_sha256']
                or saved['sha256']!=row['source_sha256'] or catalog[key]['waveform_sha256']!=row['source_sha256']):
            raise ValueError('Original provider grade, voice, exact words or waveform changed')
        edits, spans, _ = clocks[key]
        if bool(saved['lexical_exact_both']) != (not any(edits)):
            raise ValueError('Archived lexical admission differs from the original independent clocks')
        dest=out/'audio'/f'{row["source_sha256"]}.wav'
        if not dest.exists():
            os.link(original_audio,dest)
        return {'id':row['id'],'status':'captured','file':str(dest.relative_to(out)),
                'sha256':row['source_sha256'],'samples':row['samples'],'lexical_exact_both':not any(edits),
                'source_path':str(original_audio),'original_clock_id':key},spans

    for (speaker,voice,text), takes in sorted(groups.items()):
        neutral=sorted((row for row in takes if row['style']=='neutral' and row['requested_strength']==0),key=lambda row:row['id'])
        directed=defaultdict(list)
        for row in takes:
            if row['style'] in STYLES and row['requested_strength'] in (.5,1.):
                directed[row['style']].append(row)
        for style, values in sorted(directed.items()):
            light=sorted((row for row in values if row['requested_strength']==.5),key=lambda row:row['id'])
            strong=sorted((row for row in values if row['requested_strength']==1.),key=lambda row:row['id'])
            if not neutral or not light or not strong:
                continue
            identity='archive-duration-'+light[0]['family']+'-'+style+'-'+speaker
            if normalized(text) in protected or normalized(text) in previous:
                excluded.append({'id':identity,'style':style,'text':text,'reason':'reserved or previously registered duration script'})
                continue
            originals={'neutral':neutral[0],'light':light[0],'strong':strong[0]}
            saved, spans={},{}
            for grade,row in originals.items():
                saved[grade],spans[grade]=take(row)
            targets={}
            if saved['neutral']['lexical_exact_both']:
                for grade in ('light','strong'):
                    if not saved[grade]['lexical_exact_both']:
                        continue
                    observations=[]
                    for index in sorted(spans['neutral'].keys() & spans[grade].keys()):
                        ctc,whisper=(duration(spans[grade][index],engine)-duration(spans['neutral'][index],engine)
                                     for engine in ('ctc','whisper'))
                        observations.append({'index':index,'word':words(text)[index],'ctc_ms':ctc,
                                             'whisper_ms':whisper,'consensus_ms':consensus(ctc,whisper)})
                    if any(item['consensus_ms'] is not None for item in observations):
                        targets[grade]=observations
            coverage.append({'id':identity,'style':style,'text':text,'speaker':speaker,'takes':saved,
                             'additional_original_takes':[r['id'] for r in neutral[1:]+light[1:]+strong[1:]],
                             'eligible_grades':list(targets)})
            if targets:
                rows.append({'id':identity,'style':style,'text':text,'partition':'fit','family':identity,'speaker':speaker,
                             'grade_word_targets':targets})
                speaker_rows.append({'id':identity,'native_id':identity,'style':style,'text':text,'provider_speaker':speaker,
                                     'baseline':saved['neutral'],'grades':{grade:saved[grade] for grade in targets}})
    if len({row['id'] for row in coverage})!=len(coverage):
        raise ValueError('Archived duration source identity collided')
    report={'scope':'Original archived, previously admitted fitting-only same-voice same-text neutral/light/strong provider takes. Preserve original global source admission, held and prior duration exclusions. Reuse sealed independent word clocks, no new provider acquisition or recognition.',
            'source_admission_sha256':args.admission_sha256,'acoustic_registration_sha256':args.acoustic_sha256,
            'original_duration_sha256':args.original_duration_sha256,'fresh_duration_sha256':args.fresh_duration_sha256,
            'archived_clock_evidence':archived_pins,'coverage':coverage,'excluded':excluded,'rows':rows,
            'style_counts':dict(Counter(row['style'] for row in rows))}
    write_json(out/'registration.json',report)
    write_json(out/'summary.json',{'scope':report['scope'],'speaker_scope':'Original same-script/voice provider grade identity pairs.',
                                  'rows':speaker_rows})
    print({'complete_new_triplets':len(coverage),'excluded_complete_triplets':len(excluded),'eligible_sources':len(rows),
           'eligible_grades':sum(len(row['grade_word_targets']) for row in rows),'styles':report['style_counts']},flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('admission','acoustic-registration','original-duration','fresh-duration','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('admission-sha256','acoustic-sha256','original-duration-sha256','fresh-duration-sha256'):
        parser.add_argument('--'+name,required=True)
    prepare(parser.parse_args())
