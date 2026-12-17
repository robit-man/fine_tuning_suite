"""Repair source-request audibility under an independently scored, immutable registration."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import os
import re
import wave

from prepare_affect_selection_curriculum import digest, write
from training_suite.evals.transcription import word_error_rate
from training_suite.sophon_speech import SophonSpeech, render_sophon_pcm16


def verified_source(source, pin):
    evidence = source / 'lexical-evidence.sha256'
    if digest(evidence) != pin:
        raise ValueError('Original lexical evidence manifest changed')
    required = {'registration.json', 'requests.json', 'whisper-input.json', 'whisper.json', 'lexical-admission.json'}
    found = set()
    for line in evidence.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = Path(name).resolve()
        if path.parent != source.resolve() or path.name not in required - found or digest(path) != expected:
            raise ValueError(f'Unverified original lexical evidence: {path}')
        found.add(path.name)
    if found != required:
        raise ValueError('Original lexical evidence incomplete')
    return {name: json.loads((source / name).read_text()) for name in required}


def register(args, original):
    rows = original['registration.json']['rows']
    accepted = set(original['lexical-admission.json']['accepted'])
    rejected = set(original['lexical-admission.json']['rejected'])
    if accepted & rejected or accepted | rejected != {row['id'] for row in rows}:
        raise ValueError('Original lexical admission changed its membership')
    recordings = {row['id']: row for row in original['requests.json']['rows']}
    def key(row):
        return row['partition'], row['style'], row['grade']
    coverage = Counter(key(row) for row in rows if row['id'] in accepted)
    missing = {key(row) for row in rows if row['partition'] != 'internal-calibration'} - set(coverage)
    attempts = []
    for row in rows:
        if row['id'] not in rejected:
            continue
        text = row['request']
        # Keep its words and semantic label exactly intact. Vary only phrase boundaries.
        flow = re.sub(r'[.!?:;]+(?=\s)', ',', text).rstrip('.,?!:;') + '.'
        phrased = ', '.join(' '.join(text.split()[i:i + 6]).rstrip('.,?!:;') for i in range(0, len(text.split()), 6)) + '.'
        variants = [('flow', flow)]
        if key(row) in missing:
            variants.append(('phrased', phrased))
        for suffix, variant in variants:
            if word_error_rate(text, variant) != 0:
                raise ValueError(f'Repair changed registered request words: {row["id"]}')
            attempts.append({'id': f'{row["id"]}--{suffix}', 'original_id': row['id'], 'reference': text,
                             'render_text': variant, 'voice': recordings[row['id']]['voice'], 'priority': key(row) in missing})
    plan = {'source': str(args.source.resolve()), 'source_evidence_sha256': args.source_sha256,
            'missing_controls': [list(group) for group in sorted(missing)], 'attempts': attempts}
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = args.out / 'repair-plan.json'
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError('Repair plan changed; use a new receipt')
    if not path.exists():
        write(path, plan)
    print(json.dumps({'rejected': len(rejected), 'attempts': len(attempts), 'missing_controls': len(missing)}), flush=True)
    return plan


def capture(args, plan):
    audio = args.out / 'attempts'
    audio.mkdir(mode=0o700, exist_ok=True)
    receipt, cases = [], []
    path = args.out / 'repair-captures.json'
    old = {row['id']: row for row in json.loads(path.read_text())['rows']} if path.exists() else {}
    for item in plan['attempts']:
        file = audio / (item['id'] + '.wav')
        previous = old.get(item['id'])
        if previous and previous['status'] == 'captured' and file.is_file() and digest(file) == previous['sha256']:
            record = previous
        else:
            try:
                worker = SophonSpeech(args.worker_url, voice=item['voice'], timeout_s=60)
                pcm = render_sophon_pcm16(worker, item['render_text'], 'en', sample_rate=16000)
                with wave.open(str(file), 'wb') as output:
                    output.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                    output.writeframes(pcm)
                record = {**item, 'status': 'captured', 'sha256': digest(file), 'samples': len(pcm) // 2,
                          'file': str(file.relative_to(args.out))}
            except Exception as error:
                record = {**item, 'status': 'failed', 'error': str(error)}
        receipt.append(record)
        write(path, {'plan_sha256': digest(args.out / 'repair-plan.json'), 'rows': receipt})
        if record['status'] == 'captured':
            cases.append({'id': item['id'], 'file': record['file'], 'text': item['reference'], 'waveform_sha256': record['sha256'],
                          'samples': record['samples'], 'sample_rate_hz': 16000, 'language': 'en', 'max_arrival_gap_ms': None})
        print(f'repair {len(receipt)}/{len(plan["attempts"])} {item["id"]} {record["status"]}', flush=True)
    write(args.out / 'repair-whisper-input.json', {'cases': cases})


def merge(args, original, plan):
    out = args.out
    captures = json.loads((out / 'repair-captures.json').read_text())
    screen = json.loads((out / 'repair-whisper.json').read_text())
    catalog = out / 'repair-whisper-input.json'
    if captures['plan_sha256'] != digest(out / 'repair-plan.json') or screen['catalog_sha256'] != digest(catalog):
        raise ValueError('Repair capture or ASR inputs changed')
    prior = original['whisper.json']
    for field in ('scope', 'asr_model_sha256', 'device', 'gpu', 'compute_type', 'temperature_fallback'):
        if screen[field] != prior[field]:
            raise ValueError(f'Independent repair word clock changed {field}')
    words = {row['id']: row for row in screen['rows']}
    by_id = {row['id']: row for row in captures['rows']}
    if set(words) != {name for name, row in by_id.items() if row['status'] == 'captured'} or set(by_id) != {row['id'] for row in plan['attempts']}:
        raise ValueError('Incomplete repair attempt evidence')
    selected = {}
    for attempt in plan['attempts']:
        record, observed = by_id[attempt['id']], words.get(attempt['id'])
        if observed is None:
            continue
        if observed['input_sha256'] != record['sha256'] or observed['reference'] != ' '.join(attempt['reference'].split()):
            raise ValueError('Repair ASR waveform or words changed')
        if observed['word_error_rate'] == 0:
            selected.setdefault(attempt['original_id'], (record, observed))
    # Original exact recordings remain selected. Every miss and every repair is retained in the source receipt.
    successor = out / 'admitted'
    successor.mkdir(mode=0o700)
    (successor / 'requests').mkdir(mode=0o700)
    os.link(args.source / 'registration.json', successor / 'registration.json')
    original_words = {row['id']: row for row in prior['rows']}
    original_cases = {row['id']: row for row in original['whisper-input.json']['cases']}
    records, observed_rows, all_cases = [], [], []
    for row in original['requests.json']['rows']:
        name = row['id']
        case, observed = original_cases[name].copy(), original_words[name].copy()
        source_file = Path(row['file'])
        if name in selected:
            repair, observed = selected[name]
            source_file = out / repair['file']
            row = {**row, 'sha256': repair['sha256'], 'samples': repair['samples'], 'repair_attempt': repair['id']}
            case.update(waveform_sha256=repair['sha256'], samples=repair['samples'])
            observed = {**observed, 'id': name, 'repair_attempt': repair['id']}
        if digest(source_file) != row['sha256'] or observed['input_sha256'] != row['sha256']:
            raise ValueError(f'Selected source waveform identity changed: {name}')
        file = successor / 'requests' / (name + '.wav')
        os.link(source_file, file)
        records.append({**row, 'file': str(file)})
        all_cases.append({**case, 'file': str(file.relative_to(successor))})
        observed_rows.append(observed)
    write(successor / 'requests.json', {**original['requests.json'], 'rows': records})
    write(successor / 'whisper-input.json', {'cases': all_cases})
    write(successor / 'whisper.json', {**prior, 'catalog_sha256': digest(successor / 'whisper-input.json'), 'rows': observed_rows})
    accepted = [row['id'] for row in observed_rows if row['word_error_rate'] == 0]
    rejected = [row['id'] for row in observed_rows if row['word_error_rate'] != 0]
    write(successor / 'lexical-admission.json', {'scope': 'Exact original and independently screened repaired request audio; first exact attempt selected by registered order.',
          'accepted': accepted, 'rejected': rejected, 'source_evidence_sha256': args.source_sha256,
          'repair_evidence': {name: digest(out / name) for name in ('repair-plan.json', 'repair-captures.json', 'repair-whisper-input.json', 'repair-whisper.json')}})
    names = ['registration.json', 'requests.json', 'whisper-input.json', 'whisper.json', 'lexical-admission.json']
    (successor / 'lexical-evidence.sha256').write_text(''.join(f'{digest(successor / name)}  {successor / name}\n' for name in names))
    print(json.dumps({'accepted': len(accepted), 'rejected': len(rejected), 'repaired': len(selected), 'receipt': str(successor)}), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'capture', 'merge'))
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--source-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--worker-url')
    args = parser.parse_args()
    original = verified_source(args.source, args.source_sha256)
    plan = register(args, original)
    if args.mode == 'capture':
        capture(args, plan)
    elif args.mode == 'merge':
        merge(args, original, plan)
