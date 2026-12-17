"""Add new independently worded examples for missing contextual delivery groups, preserving prior recordings and misses."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json
import os

from prepare_affect_selection_curriculum import dialogue_rows, digest, render, write
from repair_affect_selection_recordings import verified_source


def key(row):
    return row['partition'], row['style'], row['grade']


def register(args, original):
    prior = original['registration.json']['rows']
    admitted = set(original['lexical-admission.json']['accepted'])
    coverage = Counter(key(row) for row in prior if row['id'] in admitted)
    missing = {key(row) for row in prior if row['partition'] != 'internal-calibration'} - set(coverage)
    rows = dialogue_rows(args.dialogue)
    if {key(row) for row in rows} != missing:
        raise ValueError('Supplement must cover precisely the missing independently admitted controls')
    combined = prior + rows
    if len({r['id'] for r in combined}) != len(combined):
        raise ValueError('Supplement request overlaps prior registration')
    for field in ('family', 'request', 'spoken_reply'):
        values = defaultdict(set)
        for row in combined:
            values[row[field].casefold()].add(row['partition'])
        if any(len(parts) != 1 for parts in values.values()):
            raise ValueError(f'Supplement leaks {field} across original split boundaries')
    plan = {'scope': 'Supplement independently authored source contexts because earlier source audio did not pass the exact request-word screen. Every original target, failure and split remains in the combined denominator.',
            'source_evidence_sha256': args.source_sha256, 'dialogue_sha256': digest(args.dialogue), 'rows': rows,
            'missing_controls': [list(group) for group in sorted(missing)]}
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = args.out / 'registration.json'
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError('Existing supplemental registration changed')
    if not path.exists():
        write(path, plan)
    print(json.dumps({'supplement': len(rows), 'missing_controls': len(missing)}), flush=True)
    return plan


def merge(args, original, plan):
    out = args.out
    capture = json.loads((out / 'requests.json').read_text())
    clock = json.loads((out / 'whisper.json').read_text())
    catalog = json.loads((out / 'whisper-input.json').read_text())['cases']
    if capture['registration_sha256'] != digest(out / 'registration.json') or clock['catalog_sha256'] != digest(out / 'whisper-input.json'):
        raise ValueError('Supplement recording or ASR registration changed')
    names = {row['id'] for row in plan['rows']}
    if any({row['id'] for row in records} != names or len(records) != len(names) for records in (capture['rows'], clock['rows'], catalog)):
        raise ValueError('Supplement admission omits registered targets')
    prior_clock = original['whisper.json']
    for field in ('scope','asr_model_sha256','device','gpu','compute_type','temperature_fallback'):
        if prior_clock[field] != clock[field]:
            raise ValueError(f'Independent source word clock changed {field}')
    successor = out / 'admitted'
    successor.mkdir(mode=0o700)
    (successor / 'requests').mkdir(mode=0o700)
    prior_registration = original['registration.json']
    registration = {**prior_registration, 'rows': prior_registration['rows'] + plan['rows'],
                    'supplemental_dialogue_sha256': plan['dialogue_sha256'], 'supplement_source_evidence_sha256': args.source_sha256}
    registration['counts'] = [{'partition': p, 'style': s, 'grade': g, 'count': n} for (p,s,g), n in sorted(Counter(key(r) for r in registration['rows']).items())]
    write(successor / 'registration.json', registration)
    records, cases = [], []
    words = {row['id']: row for row in prior_clock['rows'] + clock['rows']}
    catalog = {row['id']: row for row in original['whisper-input.json']['cases'] + catalog}
    for row in original['requests.json']['rows'] + capture['rows']:
        name = row['id']
        source = Path(row['file'])
        if row['status'] != 'captured' or digest(source) != row['sha256'] or words[name]['input_sha256'] != row['sha256']:
            raise ValueError(f'Unverified combined source waveform {name}')
        file = successor / 'requests' / (name + '.wav')
        os.link(source, file)
        records.append({**row,'file':str(file)})
        cases.append({**catalog[name], 'file': str(file.relative_to(successor))})
    write(successor / 'requests.json', {'scope': 'Original and independently screened supplemental original Talker source requests.', 'registration_sha256': digest(successor / 'registration.json'), 'rows': records})
    write(successor / 'whisper-input.json', {'cases': cases})
    write(successor / 'whisper.json', {**prior_clock, 'catalog_sha256': digest(successor / 'whisper-input.json'), 'rows': list(words.values())})
    accepted = [name for name,row in words.items() if row['word_error_rate'] == 0]
    rejected = [name for name,row in words.items() if row['word_error_rate'] != 0]
    write(successor / 'lexical-admission.json', {'scope': 'All original and supplemental attempts, exact request word admission.', 'accepted': accepted, 'rejected': rejected,
          'source_evidence_sha256': args.source_sha256, 'supplemental_evidence': {name:digest(out/name) for name in ('registration.json','requests.json','whisper-input.json','whisper.json')}})
    fields = ('registration.json','requests.json','whisper-input.json','whisper.json','lexical-admission.json')
    (successor/'lexical-evidence.sha256').write_text(''.join(f'{digest(successor/name)}  {successor/name}\n' for name in fields))
    print(json.dumps({'accepted':len(accepted),'rejected':len(rejected),'receipt':str(successor)}), flush=True)


if __name__ == '__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('register','capture','merge'))
    for name in ('source','out','dialogue','voice-map'):
        parser.add_argument('--'+name,type=Path,required=name!='voice-map')
    parser.add_argument('--source-sha256',required=True)
    parser.add_argument('--worker-url')
    args=parser.parse_args()
    args.voice=None
    original=verified_source(args.source,args.source_sha256)
    plan=register(args,original)
    if args.mode=='capture':
        render(args,plan)
    elif args.mode=='merge':
        merge(args,original,plan)
