"""Reuse completed exact CPU training recognizer records across native candidate fits."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os

from audit_opening_breath import digest, read_pinned, write_json
from score_e2_word_progress import verify_manifest


def run(args):
    verify_manifest(args.teacher/'evidence.sha256')
    teacher_pin=digest(args.teacher/'teacher.json')
    measurement=read_pinned(args.teacher/'measurement.json',digest(args.teacher/'measurement.json'))
    if measurement['device']!='cpu' or measurement['teacher_sha256']!=teacher_pin:
        raise ValueError('Original recognition settings differ')
    cache={}
    def add(text,value):
        key=(value['sha256'],text);record={field:value[field] for field in ('sha256','decoded','edits','words')}
        if key in cache and cache[key]!=record:raise ValueError('Exact original PCM and text have conflicting CPU recognition results')
        cache[key]=record
    for row in measurement['rows']:
        for value in row['arms'].values():add(row['text'],value)
    originals=len(cache);sources=[]
    for previous in args.previous:
        verify_manifest(previous/'render-evidence.sha256')
        plan_pin=digest(previous/'registration.json');capture_pin=digest(previous/'capture.json')
        plan=read_pinned(previous/'registration.json',plan_pin);capture=read_pinned(previous/'capture.json',capture_pin)
        rows={row['id']:row for row in plan['rows']};renders={row['id']:row for row in capture['rows']}
        for path in sorted((previous/'scored-cases').glob('*.json')):
            pin=digest(path);case=read_pinned(path,pin);name=case['id'];identity=case['identity']
            if (identity['registration_sha256']!=plan_pin or identity['capture_sha256']!=capture_pin
                    or identity['teacher_sha256']!=teacher_pin or name not in rows or name not in renders):
                raise ValueError('Completed previous CPU recognition evidence differs from exact native PCM/teacher')
            original=renders[name];members={'approved':original['approved'],**original['arms']}
            if case['arms'].keys()!=members.keys():raise ValueError('Previous completed recognition roster incomplete')
            for arm,value in case['arms'].items():
                member=members[arm]
                if value['sha256']!=member['sha256'] or digest(Path(member['file']))!=member['sha256']:
                    raise ValueError('Previous recognition refers to different original native PCM')
                add(rows[name]['text'],value)
            sources.append((pin,path))
    args.out.mkdir(mode=0o700,parents=True,exist_ok=True);(args.out/'model').mkdir()
    teacher=read_pinned(args.teacher/'teacher.json',teacher_pin)
    for file in teacher['files']:
        source=args.teacher/'model'/file['name']
        if digest(source)!=file['sha256']:raise ValueError('Original pinned recognizer model asset changed')
        os.link(source,args.out/'model'/file['name'])
    (args.out/'teacher.json').write_bytes((args.teacher/'teacher.json').read_bytes())
    rows=[{'id':sha256((pin+'\0'+text).encode()).hexdigest(),'text':text,'arms':{'archived':record}}
          for (pin,text),record in sorted(cache.items())]
    write_json(args.out/'measurement.json',{'scope':'Union of original exact CPU HuBERT training-only recognitions and verified previous completed native fitting case journals. Same pinned original waveform SHA, full reference text, model and CPU path required. No new recognition generation.',
        'teacher_sha256':teacher_pin,'device':'cpu','original_unique':originals,'added_exact_unique':len(cache)-originals,'rows':rows})
    (args.out/'case-evidence.sha256').write_text(''.join(f'{pin}  {path}\n' for pin,path in sources))
    pins=[args.teacher/'evidence.sha256',args.out/'teacher.json',args.out/'measurement.json',args.out/'case-evidence.sha256']
    (args.out/'evidence.sha256').write_text(''.join(f'{digest(path)}  {path}\n' for path in pins))
    print({'original':originals,'added':len(cache)-originals,'total':len(cache),'verified_case_records':len(sources)},flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--teacher',type=Path,required=True);cli.add_argument('--previous',type=Path,action='append',default=[]);cli.add_argument('--out',type=Path,required=True)
    run(cli.parse_args())
