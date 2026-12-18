"""Collect prospective alternate final requests for independently misheard history sources."""

from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path

from extend_neutral_affect_selection import normalized
from prepare_affect_selection_curriculum import digest, write
from repair_affect_selection_recordings import verified_source


def register(args, source):
    registration = source['registration.json']
    rows = {row['id']: row for row in registration['rows']}
    rejected = set(source['lexical-admission.json']['rejected'])
    with args.replacements.open(newline='', encoding='utf-8') as stream:
        entries = list(csv.DictReader(stream, delimiter='\t'))
    if len(entries) != len(rejected) or {row['original_id'] for row in entries} != rejected:
        raise ValueError('Register one fresh request per still-misheard original history family')
    existing = {normalized(row[field]) for row in rows.values() for field in ('request', 'spoken_reply')}
    for reference in registration['prior_registrations']:
        path = Path(reference['path'])
        if digest(path) != reference['sha256']:
            raise ValueError('Prior contextual source registration changed')
        existing.update(normalized(row[field]) for row in json.loads(path.read_text())['rows'] for field in ('request', 'spoken_reply'))
    replacements = []
    for entry in entries:
        original = rows[entry['original_id']]
        request = entry['request'].strip()
        normalized_request = normalized(request)
        if not normalized_request or normalized_request in existing:
            raise ValueError(f'New caller request overlaps a previously registered family: {request}')
        existing.add(normalized_request)
        new_id = 'history-' + sha256(request.encode()).hexdigest()[:16]
        replacements.append({**original, 'id': new_id, 'request': request, 'supersedes': original['id'],
                             'provenance': 'Independent alternate final request, same original history family and response'})
    plan = {'scope': 'Prospective alternative final caller requests for previously misheard sources. Original history, spoken answer, style, grade and partition unchanged. Both branches share the new actual caller recording. Admission uses independently measured source audibility before fitting or generation.',
            'source_evidence_sha256': args.source_sha256, 'replacement_sha256': digest(args.replacements),
            'prior_registrations': registration['prior_registrations'], 'rows': replacements,
            'families': len(replacements), 'logical_history_targets': 2 * len(replacements)}
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = args.out / 'registration.json'
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError('Prospective replacement registration changed')
    else:
        write(path, plan)
    print(json.dumps({'new_families': len(replacements), 'logical_cases': 2*len(replacements),
                      'splits': Counter(row['partition'] for row in replacements)}), flush=True)


def merge(args, source):
    new = verified_source(args.out, args.replacement_evidence_sha256)
    plan = new['registration.json']
    if plan['source_evidence_sha256'] != args.source_sha256:
        raise ValueError('New caller registration is not bound to the original source')
    replacements = {row['supersedes']: row for row in plan['rows']}
    if set(replacements) != set(source['lexical-admission.json']['rejected']):
        raise ValueError('Replacement membership changed')
    prior_words, new_words = source['whisper.json'], new['whisper.json']
    for key in ('scope', 'asr_model_sha256', 'device', 'gpu', 'compute_type', 'temperature_fallback'):
        if prior_words[key] != new_words[key]:
            raise ValueError(f'Independent replacement recognition changed {key}')
    collections = []
    for item in (source, new):
        collections.append(({row['id']: row for row in item['requests.json']['rows']},
                            {row['id']: row for row in item['whisper-input.json']['cases']},
                            {row['id']: row for row in item['whisper.json']['rows']}))
    successor = args.out / 'admitted'
    successor.mkdir(mode=0o700)
    (successor / 'requests').mkdir()
    rows, recordings, catalog, observed, accepted, rejected = [], [], [], [], [], []
    for row in source['registration.json']['rows']:
        candidate = replacements.get(row['id'])
        if candidate is not None:
            for key in ('family', 'partition', 'mode', 'style', 'grade', 'spoken_reply', 'history_branches'):
                if candidate[key] != row[key]:
                    raise ValueError('Alternate final request changed its original history or label')
        row = candidate or row
        name = row['id']
        records, cases, words = collections[bool(candidate)]
        record, case, word = records[name], cases[name], words[name]
        path = Path(record['file'])
        if digest(path) != record['sha256'] or case['waveform_sha256'] != record['sha256'] or word['input_sha256'] != record['sha256']:
            raise ValueError('Selected original or renewed caller PCM changed')
        if record['request'] != row['request'] or case['text'] != row['request']:
            raise ValueError('Selected caller words changed')
        dest = successor / 'requests' / f'{name}.wav'
        os.link(path, dest)
        rows.append(row)
        recordings.append({**record, 'file': str(dest)})
        catalog.append({**case, 'file': str(dest.relative_to(successor))})
        observed.append(word)
        (accepted if word['word_error_rate'] == 0 else rejected).append(name)
    registration = {**source['registration.json'], 'rows': rows, 'source_evidence_sha256': args.source_sha256,
                    'replacement_evidence_sha256': args.replacement_evidence_sha256}
    write(successor / 'registration.json', registration)
    write(successor / 'requests.json', {**source['requests.json'], 'registration_sha256': digest(successor / 'registration.json'), 'rows': recordings})
    write(successor / 'whisper-input.json', {'cases': catalog})
    write(successor / 'whisper.json', {**prior_words, 'catalog_sha256': digest(successor / 'whisper-input.json'), 'rows': observed})
    write(successor / 'lexical-admission.json', {'scope': 'Original exact caller recordings and newly registered alternate final utterances with independent exact acoustic word admission. Original histories and family partitions preserved.',
          'accepted': accepted, 'rejected': rejected, 'source_evidence_sha256': args.source_sha256,
          'replacement_evidence_sha256': args.replacement_evidence_sha256})
    names = ('registration.json', 'requests.json', 'whisper-input.json', 'whisper.json', 'lexical-admission.json')
    (successor / 'lexical-evidence.sha256').write_text(''.join(f'{digest(successor / name)}  {successor / name}\n' for name in names))
    eligible = [row for row in rows if row['id'] in accepted]
    print(json.dumps({'accepted_families': len(eligible), 'rejected_families': len(rejected),
                      'families_by_partition': Counter(row['partition'] for row in eligible),
                      'new_exact_families': sum(row['id'] in accepted for row in plan['rows'])}), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'merge'))
    cli.add_argument('--source', type=Path, required=True)
    cli.add_argument('--source-sha256', required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--replacements', type=Path)
    cli.add_argument('--replacement-evidence-sha256')
    args = cli.parse_args()
    source = verified_source(args.source, args.source_sha256)
    (register if args.mode == 'register' else merge)(args, source)
