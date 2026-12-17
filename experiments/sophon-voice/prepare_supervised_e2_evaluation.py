"""Deduplicate actual native E2 checkpoint audio and register paired word, voice and quality comparisons."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import verified_word_clocks,word_catalog
from fit_emitted_cadence import stage


def load(path):return read_pinned(path,digest(path))


def prepare(root, teacher, native, previous_words=None, candidates=('epoch-1','epoch-2')):
    registration=load(root/'registration.json')
    arms=('base',*candidates)
    if not candidates or len(set(arms))!=len(arms):
        raise ValueError('Expected distinct actual candidate arms and the original baseline')
    captures={arm:load(root/arm/'summary.json') for arm in arms}
    for arm,value in captures.items():
        if value['registration_sha256']!=digest(root/'registration.json') or value['arm']!=arm:
            raise ValueError('Actual native checkpoint registration changed')
    cases={arm:{row['id']:row for row in value['rows']} for arm,value in captures.items()}
    ids={row['id'] for row in registration['rows']}
    if any(set(group)!=ids or len(group)!=len(ids) for group in cases.values()):
        raise ValueError('Fixed actual native checkpoint comparison incomplete')
    archive_paths={'teacher':teacher/'lexical'}
    if previous_words is not None:
        archive_paths['previous-e2']=previous_words
    original_archive=load(native/'summary.json')
    for source in original_archive['archives']:
        archive_paths['native-'+source['archive']]=Path(source['root'])/'clock'
    known={};archives={}
    for key,path in archive_paths.items():
        catalog=word_catalog(path);verified_word_clocks(path,catalog)
        archives[key]={'root':str(path),'pin':digest(path/'clock-evidence.sha256')}
        for name,row in catalog.items():
            known[row['waveform_sha256'],row['text']]={'archive':key,'name':name,'sha256':row['waveform_sha256']}
    lex=root/'lexical';lex.mkdir();(lex/'audio').mkdir()
    catalog={};members=[];references=[]
    def enroll(row):
        path=Path(row['file']);pin=row['sha256'];text=row['text']
        if digest(path)!=pin:raise ValueError('Actual native checkpoint audio changed')
        key=(pin,text)
        if key in known:return known[key]
        name=f'{row["id"]}-{row["arm"]}'
        dest=lex/'audio'/f'{name}.wav';dest.hardlink_to(path)
        catalog[name]={'id':name,'text':text,'file':str(dest.relative_to(lex)),'samples':row['samples'],'waveform_sha256':pin,
                       'sample_rate_hz':24000,'language':'en','max_arrival_gap_ms':None}
        known[key]={'archive':'new','name':name,'sha256':pin};return known[key]
    for case in registration['rows']:
        identifier=case['id'];baseline=cases['base'][identifier];source=enroll(baseline)
        for arm in arms:
            row=cases[arm][identifier];target=enroll(row)
            pair={key:case[key] for key in ('id','text','partition','group','speaker','mode')}
            pair.update({'arm':arm,'source':source,'target':target,'source_path':baseline['file'],'target_path':row['file'],'reference_type':'paired-base'})
            members.append(pair)
            # Raw enrolled/source identity comparison is independent of the paired
            # native baseline word clock. Include for speaker/quality only.
            if digest(Path(case['source']))!=case['source_sha256']:
                raise ValueError('Original human/provider/native reference changed')
            references.append({**pair,'source':{'archive':'raw-reference','name':identifier,'sha256':case['source_sha256']},
                               'source_path':case['source'],'reference_type':'original-source'})
    stage(lex,catalog)
    write_json(lex/'plan.json',{'scope':'Exact native baseline and fixed E2 checkpoint PCM pairs, all registered actual source cohorts. Independent CTC/Whisper only on generated speech; original source references separate for voice/quality. Reuse exact archived waveform/text pairs.',
               'registration_sha256':digest(root/'registration.json'),'archives':archives,'new_unique_wavs':len(catalog),'members':members,'reference_members':references})
    quality=root/'quality';(quality/'lexical').mkdir(parents=True)
    write_json(quality/'lexical'/'plan.json',{'scope':'Native baseline-relative and original same-voice/default source quality comparisons on actual original-level PCM.',
                                            'source_plan_sha256':digest(lex/'plan.json'),'members':members+references})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for name in ('root','teacher','native'):cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--previous-words',type=Path)
    cli.add_argument('--candidate',action='append',dest='candidates')
    args=cli.parse_args();prepare(args.root,args.teacher,args.native,args.previous_words,args.candidates or ('epoch-1','epoch-2'))
