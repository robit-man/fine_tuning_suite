"""Render and score the actual replies produced by the frozen contextual evaluation."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import monotonic
import wave

from eval_contextual_affect_selection import digest, write_json
from training_suite.sophon_speech import MARKUP, SophonSpeech


def load_generation(root):
    plan = json.loads((root / 'registration.json').read_text())
    summary = json.loads((root / 'generation-summary.json').read_text())
    if (summary['contract']['registration_sha256'] != digest(root / 'registration.json')
            or summary['journal_sha256'] != digest(root / 'native-attempts.jsonl')):
        raise ValueError('The registered generated response evidence changed')
    all_rows = [json.loads(line) for line in (root / 'native-attempts.jsonl').read_text().splitlines()]
    keys = {(row['arm'], row['lane'], row['id']) for row in all_rows}
    expected = {(arm, lane, case['id']) for arm in plan['arms'] for lane in plan['lanes'] for case in plan['rows']}
    if keys != expected or len(all_rows) != len(expected):
        raise ValueError('Generated reply evidence has incomplete or duplicate registered cases')
    return plan, summary, [row for row in all_rows if row['lane'].startswith('audio-')]


def render(args):
    plan, summary, attempts = load_generation(args.generation)
    root = args.out
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    (root / 'audio').mkdir(mode=0o700, exist_ok=True)
    identity = {'generation_sha256': digest(args.generation / 'generation-summary.json'),
                'registration_sha256': summary['contract']['registration_sha256'],
                'speech_worker_identity_sha256': digest(args.worker_identity)}
    if identity['speech_worker_identity_sha256'] != args.worker_identity_sha256:
        raise ValueError('Speech worker identity changed')
    file = root / 'capture-summary.json'
    previous = json.loads(file.read_text()) if file.exists() else None
    if previous is not None and previous['identity'] != identity:
        raise ValueError('Resuming PCM capture would change model identity')
    old = {row['key']: row for row in previous['rows']} if previous else {}
    cache = {}
    for row in old.values():
        if row['status'] == 'captured':
            if digest(root / row['file']) != row['sha256']:
                raise ValueError('Previous original PCM changed')
            cache[row['answer']] = {field: row[field] for field in ('file', 'sha256', 'samples')}
    caller = {row['id']: row for row in plan['rows']}
    worker = SophonSpeech(args.worker_url, allow_affect=True, timeout_s=120)
    rows = []
    for attempt in attempts:
        key = '/'.join((attempt['arm'], attempt['lane'], attempt['id']))
        case = caller[attempt['id']]
        if key in old:
            row = old[key]
            if row['answer'] != attempt['answer']:
                raise ValueError('Generated answer changed during PCM capture')
        else:
            row = {'key': key, 'id': attempt['id'], 'arm': attempt['arm'], 'lane': attempt['lane'],
                   'style': case['style'], 'task': case['task'], 'caller_sha256': case['caller_sha256'],
                   'expected_affect': attempt['expected_affect'], 'selected_affect': attempt['selected_affect'],
                   'affect_exact': attempt['affect_exact'], 'fixed_words_exact': attempt['wer'] == 0 if case['task'] == 'fixed_reading' else None,
                   'unrequested_tools': attempt.get('unrequested_tools', []), 'answer': attempt['answer'],
                   'generation_error': attempt['error'], 'status': 'no_valid_speech'}
            if attempt['valid_cues'] and not row['unrequested_tools']:
                words = ' '.join(MARKUP.sub('', attempt['answer']).split())
                row['spoken_words'] = words
                if attempt['answer'] in cache:
                    row.update(cache[attempt['answer']], status='captured', reused_identical_answer=True)
                else:
                    start = monotonic()
                    try:
                        pcm = b''.join(worker.frames(attempt['answer'], 'en'))
                        if not pcm or len(pcm) % 2:
                            raise RuntimeError('Speech worker emitted incomplete original PCM16')
                        filename = root / 'audio' / (sha256(attempt['answer'].encode()).hexdigest() + '.wav')
                        with wave.open(str(filename), 'wb') as stream:
                            stream.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
                            stream.writeframes(pcm)
                        result = {'file': str(filename.relative_to(root)), 'sha256': digest(filename), 'samples': len(pcm)//2}
                        cache[attempt['answer']] = result
                        row.update(result, status='captured', wall_seconds=monotonic()-start, reused_identical_answer=False)
                    except (RuntimeError, ValueError, OSError) as exc:
                        row.update(status='speech_failed', speech_error=str(exc))
        rows.append(row)
        write_json(file, {'scope': 'Actual native audio-input model replies and selected cues, rendered on fixed original-level approved PCM. Identical generated text and cue reuse the same verified waveform, with all logical turns and generation or synthesis misses retained.',
                          'identity': identity, 'rows': rows})
        print(f'pcm {len(rows)}/{len(attempts)} {key} {row["status"]}', flush=True)
    catalog = {}
    aliases = {}
    for row in rows:
        if row['status'] != 'captured':
            continue
        name = row['sha256'][:24]
        take = {'id': name, 'text': row['spoken_words'], 'file': row['file'], 'waveform_sha256': row['sha256'],
                'samples': row['samples'], 'language': 'en', 'sample_rate_hz': 24000, 'max_arrival_gap_ms': None}
        if name in catalog and (catalog[name]['waveform_sha256'], catalog[name]['text']) != (take['waveform_sha256'], take['text']):
            raise ValueError('Identical audio has incompatible spoken reference words')
        catalog.setdefault(name, take)
        aliases[row['key']] = name
    cases = list(catalog.values())
    write_json(root / 'logical-audio.json', {'capture_sha256': digest(file), 'aliases': aliases})
    write_json(root / 'whisper-input.json', {'cases': cases})
    write_json(root / 'ctc-input.json', {'review': [{'parent': row['id'], 'annotation': row['text'],
              'playback': {'file': str(root / row['file']), 'sha256': row['waveform_sha256']},
              'speaker': 'default-native', 'review_stratum': 'contextual-generated-reply'} for row in cases]})


def score(args):
    plan, summary, attempts = load_generation(args.generation)
    root = args.out
    capture = json.loads((root / 'capture-summary.json').read_text())
    if (capture['identity']['generation_sha256'] != digest(args.generation / 'generation-summary.json')
            or len(capture['rows']) != len(attempts)):
        raise ValueError('The full contextual PCM denominator changed')
    aliases = json.loads((root / 'logical-audio.json').read_text())
    if aliases['capture_sha256'] != digest(root / 'capture-summary.json'):
        raise ValueError('Contextual PCM logical alias evidence changed')
    physical = {row['id']: row for row in json.loads((root / 'audibility.json').read_text())['rows']}
    if set(physical) != set(aliases['aliases'].values()):
        raise ValueError('Incomplete independent original PCM evaluation')
    groups = defaultdict(list)
    reviews = []
    for row in capture['rows']:
        measured = physical.get(aliases['aliases'].get(row['key']))
        passed = bool(measured and measured['both_transcripts_exact'] and measured['final_word_supported']
                      and measured['full_scale_samples'] == 0 and measured['oversampled_peak_dbfs'] <= 0)
        result = {**row, 'audibility': measured, 'pcm_checks_passed': passed,
                  'machine_checks_passed': passed and row['affect_exact'] and row['fixed_words_exact'] is not False}
        groups[row['arm'], row['lane']].append(result)
        if measured:
            reviews.append({'item': sha256(row['key'].encode()).hexdigest()[:20], 'case': row['id'],
                            'caller_sha256': row['caller_sha256'], 'reply_file': row['file'], 'reply_sha256': row['sha256'],
                            'delivery_fits': None, 'reply_appropriate': None, 'naturalness': None, 'notes': ''})
    report = {'scope': 'Actual recorded-input native generations and subsequent original-level native synthesis. Independent recognition and physical checks are complete; perceptual delivery, conversation appropriateness and deployed microphone/speaker qualification remain separate.',
              'generation_summary_sha256': digest(args.generation / 'generation-summary.json'), 'capture_sha256': digest(root / 'capture-summary.json'),
              'audibility_sha256': digest(root / 'audibility.json'), 'groups': {}, 'typed_actions': summary['typed_actions'],
              'independent_listening_required': True}
    for (arm, lane), rows in groups.items():
        report['groups'][f'{arm}/{lane}'] = {'registered': len(rows), 'captured': sum(row['status'] == 'captured' for row in rows),
                                            'affect_exact': sum(row['affect_exact'] for row in rows),
                                            'pcm_checks_passed': sum(row['pcm_checks_passed'] for row in rows),
                                            'machine_checks_passed': sum(row['machine_checks_passed'] for row in rows), 'rows': rows}
    Random(int(plan['inputs']['lexical_evidence'][:8], 16)).shuffle(reviews)
    write_json(root / 'listening-review.json', {'scope': 'Blinded per-reply independent listening assignments. Caller and actual response PCM hashes bind review. Arm information resides only in the separate scored evidence.', 'items': reviews})
    write_json(root / 'contextual-pcm-decision.json', report)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('render', 'score'))
    parser.add_argument('--generation', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--worker-url')
    parser.add_argument('--worker-identity', type=Path)
    parser.add_argument('--worker-identity-sha256')
    args = parser.parse_args()
    {'render': render, 'score': score}[args.mode](args)
