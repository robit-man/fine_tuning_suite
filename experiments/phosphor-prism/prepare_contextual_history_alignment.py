"""Register source-matched conversational history contrasts for affect selection."""

from argparse import ArgumentParser
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import wave

from extend_neutral_affect_selection import normalized
from prepare_affect_selection_curriculum import GRADES, PARTITIONS, STYLES, digest, render, target, write
from prism_expression_fit_data import ExpressionExample
from repair_affect_selection_recordings import verified_source
from training_suite.sophon_speech import MARKUP, validate_speech_text


@dataclass(frozen=True)
class HistoryExpressionExample(ExpressionExample):
    history: tuple = ()

    def messages(self, prompt):
        original = super().messages(prompt)
        return [original[0], *[dict(message) for message in self.history], original[-1]]


def register(args):
    prior_rows = []
    sources = []
    for path in args.previous:
        prior_rows.extend(json.loads(path.read_text())['rows'])
        sources.append({'path': str(path), 'sha256': digest(path)})
    with args.dialogue.open(newline='', encoding='utf-8') as stream:
        authored = list(csv.DictReader(stream, delimiter='\t'))
    expected = Counter({(partition, style, grade): 1 for partition in PARTITIONS for style in STYLES for grade in GRADES})
    actual = Counter((row['partition'], row['style'], row['grade']) for row in authored)
    if actual != expected:
        raise ValueError('Each original expressive style and grade needs one disjoint family in every split')
    prior_text = {normalized(row[field]) for row in prior_rows for field in ('request', 'spoken_reply')}
    unique = set()
    rows = []
    for row in authored:
        if row['mode'] not in ('reading', 'conversation') or row['expressive_assistant'] != row['neutral_assistant']:
            raise ValueError('Both history variants must have the same preceding assistant acknowledgment')
        texts = [row[field] for field in ('request', 'reply', 'expressive_user', 'neutral_user', 'expressive_assistant')]
        for text in texts:
            value = normalized(text)
            if not value or value in unique or value in prior_text:
                raise ValueError(f'Context family text overlaps another actual registration: {text}')
            unique.add(value)
        for field in ('reply', 'expressive_assistant'):
            validate_speech_text(row[field])
        name = 'history-' + sha256(row['request'].encode()).hexdigest()[:16]
        branches = {}
        for arm in ('expressive', 'neutral'):
            history = [{'role': 'user', 'content': row[arm + '_user']},
                       {'role': 'assistant', 'content': row[arm + '_assistant']}]
            style, grade = (row['style'], row['grade']) if arm == 'expressive' else ('neutral', 'none')
            if row['mode'] == 'reading' and normalized(row['reply']) not in normalized(history[0]['content']):
                raise ValueError('Fixed reading words must appear in the prior user request')
            branches[arm] = {'style': style, 'grade': grade, 'history': history,
                             'response': target(style, grade, row['reply'])}
        rows.append({'id': name, 'family': name, 'partition': row['partition'], 'mode': row['mode'],
                     'style': row['style'], 'grade': row['grade'], 'request': row['request'], 'spoken_reply': row['reply'],
                     'history_branches': branches, 'provenance': 'Independent paired conversational history alignment'})
    plan = {'scope': 'Paired multi-turn contexts. Both branches share the exact final caller speech, target spoken words and previous assistant turn; only the preceding user context differs. Each pair remains in its original partition. Native caller audio may be reused within a registered pair.',
            'dialogue_sha256': digest(args.dialogue), 'prior_registrations': sources, 'rows': rows,
            'families': len(rows), 'logical_history_targets': 2 * len(rows)}
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = args.out / 'registration.json'
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError('History registration changed after source freeze')
    else:
        write(path, plan)
    print(json.dumps({'families': len(rows), 'logical_history_targets': 2 * len(rows),
                      'families_by_partition': Counter(row['partition'] for row in rows)}), flush=True)
    return plan


def admit(root):
    registration = json.loads((root / 'registration.json').read_text())
    captures = json.loads((root / 'requests.json').read_text())
    screen = json.loads((root / 'whisper.json').read_text())
    catalog = json.loads((root / 'whisper-input.json').read_text())['cases']
    if (captures['registration_sha256'] != digest(root / 'registration.json')
            or screen['catalog_sha256'] != digest(root / 'whisper-input.json')):
        raise ValueError('History recordings or independent word clock changed')
    records = {row['id']: row for row in captures['rows']}
    words = {row['id']: row for row in screen['rows']}
    expected = {row['id'] for row in registration['rows']}
    if any(len(value) != len(expected) or {row['id'] for row in value} != expected for value in (captures['rows'], screen['rows'], catalog)):
        raise ValueError('Incomplete history source capture or lexical screen')
    accepted, rejected = [], []
    for row in registration['rows']:
        name = row['id']
        record, observed = records[name], words[name]
        if record['status'] != 'captured' or record['request'] != row['request'] or observed['input_sha256'] != record['sha256']:
            raise ValueError('Actual history audio no longer matches the registered final request')
        if observed['reference'] != ' '.join(MARKUP.sub('', row['request']).split()):
            raise ValueError('History caller transcription reference changed')
        (accepted if observed['word_error_rate'] == 0 else rejected).append(name)
    write(root / 'lexical-admission.json', {'scope': 'Exact actual source caller word admission. Each accepted final utterance supports both registered context branches.',
        'accepted': accepted, 'rejected': rejected})
    fields = ('registration.json', 'requests.json', 'whisper-input.json', 'whisper.json', 'lexical-admission.json')
    (root / 'lexical-evidence.sha256').write_text(''.join(f'{digest(root / name)}  {root / name}\n' for name in fields))
    rows = [row for row in registration['rows'] if row['id'] in accepted]
    print(json.dumps({'accepted_families': len(accepted), 'rejected_families': len(rejected), 'logical_targets': 2 * len(accepted),
        'accepted_by_partition': Counter(row['partition'] for row in rows)}), flush=True)


def load_history_examples(root, evidence_sha256):
    original = verified_source(root, evidence_sha256)
    registration = original['registration.json']['rows']
    recordings = {row['id']: row for row in original['requests.json']['rows']}
    words = {row['id']: row for row in original['whisper.json']['rows']}
    accepted = set(original['lexical-admission.json']['accepted'])
    rejected = set(original['lexical-admission.json']['rejected'])
    if accepted & rejected or accepted | rejected != {row['id'] for row in registration}:
        raise ValueError('History source admission membership changed')
    if accepted != {name for name, row in words.items() if row['word_error_rate'] == 0}:
        raise ValueError('History source admission differs from exact original word receipt')
    partitions = {'fit': 'train', 'internal-calibration': 'validation', 'separate-validation': 'holdout'}
    output = {name: [] for name in partitions.values()}
    for row in registration:
        name = row['id']
        recording, recognition = recordings[name], words[name]
        path = Path(recording['file']).resolve()
        if path.parent != (root / 'requests').resolve() or digest(path) != recording['sha256'] or recognition['input_sha256'] != recording['sha256']:
            raise ValueError('History recorded request source changed')
        if name not in accepted:
            continue
        with wave.open(str(path), 'rb') as stream:
            if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
                raise ValueError('History final caller audio must be original native 16k mono PCM')
            pcm = stream.readframes(stream.getnframes())
        split = partitions[row['partition']]
        for arm, branch in row['history_branches'].items():
            output[split].append(HistoryExpressionExample(name=f'{name}-{arm}', split=split, style=branch['style'], level=2,
                input_sha256=recording['sha256'], pcm=pcm, request=row['request'], verbatim=row['spoken_reply'],
                response=branch['response'], task='fixed_reading' if row['mode'] == 'reading' else 'conversational_reply',
                affect_enabled=True, history=tuple(branch['history'])))
    return output


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'capture', 'admit'))
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--dialogue', type=Path)
    cli.add_argument('--previous', type=Path, action='append', default=[])
    cli.add_argument('--voice-map', type=Path)
    cli.add_argument('--worker-url')
    args = cli.parse_args()
    args.voice = None
    if args.mode == 'register':
        register(args)
    elif args.mode == 'capture':
        render(args, json.loads((args.out / 'registration.json').read_text()))
    else:
        admit(args.out)
