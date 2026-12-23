"""Assemble source-pinned, partitioned native speech-response and media-retention targets."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from training_suite.training.audio_bridge_data import AUDIO_BRIDGE_DATASET_SCHEMA


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def target(name, path, expected_hash, split, group, source, words, decision, speech):
    if digest(path) != expected_hash:
        raise ValueError(f'original waveform changed: {path}')
    return {'schema': AUDIO_BRIDGE_DATASET_SCHEMA, 'id': name, 'audio': str(path), 'audio_sha256': expected_hash,
            'current_visual_input': False, 'split': split, 'group': group, 'source': source,
            'transcript': words, 'objective': 'direct_audio_response', 'decision': decision,
            'assistant_target': json.dumps({'decision': decision, 'speech': speech, 'heard': words},
                                           ensure_ascii=False, separators=(',', ':'))}


def expression(root):
    reg = root / 'registration.json'
    requests = root / 'requests.json'
    evidence = root / 'lexical-admission.json'
    accepted = set(load(evidence)['accepted'])
    files = {row['id']: row for row in load(requests)['rows']}
    for row in load(reg)['rows']:
        if row['id'] not in accepted:
            continue
        recording = files[row['id']]
        split = {'fit': 'train', 'internal-calibration': 'validation', 'separate-validation': 'test'}[row['partition']]
        yield {**target('delivery-' + row['id'], Path(recording['file']), recording['sha256'], split,
                       row['family'], 'independently admitted original Sophon caller delivery', row['request'],
                       'reply', row['response']), 'evaluation_kind': row['mode']}


def trajectories(manifest, audio_root):
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        recording = row['media'][0]
        first = next(message for message in row['messages'] if message['role'] == 'assistant')
        words = row['supervision'].get('transcript') or ''
        behavior = row['provenance']['behavior']
        if first.get('tool_calls'):
            decision, speech = 'task', first.get('content') or ''
        elif behavior in ('silence', 'nonverbal'):
            decision, speech = 'elsewhere', ''
        else:
            decision, speech = 'reply', first['content']
        yield target('trajectory-' + row['id'], audio_root / recording['path'], recording['sha256'],
                     row['split'], row['group_id'], 'independently verified native audio/tool trajectory',
                     words, decision, speech)


def receipt_actions(root):
    renders = load(root / 'recordings/renders.json')['recordings']
    screen = load(root / 'lexical-screen.json')['outcomes']
    for row in load(root / 'examples.json')['rows']:
        recording = renders[row['id']]
        admission = screen[row['id']]
        if admission['number_normalized_word_error_rate'] != 0 or admission['waveform_sha256'] != recording['waveform_sha256']:
            continue
        messages = row.get('first') or row['conversation']
        first = next(message for message in messages if message['role'] == 'assistant')
        decision = 'task' if first.get('tool_calls') else 'reply'
        split = 'test' if row['split'] == 'holdout' else row['split']
        yield target('receipt-' + row['id'], root / 'recordings' / recording['waveform'],
                     recording['waveform_sha256'], split, row['group_id'],
                     'original Sophon caller with verified native receipt', row['request'], decision,
                     first.get('content') or '')


def retention(path, training_limit=90):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    # Retain real speech plus the established independent non-speech collection.
    # Do not add synthetic speech derived from a different speech engine.
    groups = {}
    for row in rows:
        if row['source'].startswith('LibriSpeech') or row['source'] == 'deterministic procedural audio':
            groups.setdefault((row['split'], bool(row['transcript'])), []).append(row)
    for (split, _), group in sorted(groups.items()):
        group.sort(key=lambda row: hashlib.sha256(row['id'].encode()).hexdigest())
        limit = training_limit if split == 'train' else 24
        for row in group[:limit]:
            source = (path.parent / row['audio']).resolve()
            yield {**row, 'id': 'retention-' + row['id'], 'audio': str(source), 'audio_sha256': digest(source),
                   'objective': 'media_perception'}


def expansion(root, source, screen_path=None, identifier_admission=None):
    from training_suite.sophon_speech import validate_speech_text

    registration = root / 'registration.json'
    render_path = root / 'renders.json'
    if not render_path.exists():
        render_path = root / 'recordings/renders.json'
    rendered = load(render_path)
    screen = load(screen_path or root / 'lexical-screen.json')
    if rendered['source_sha256'] != digest(registration) or screen['renders_sha256'] != digest(render_path):
        raise ValueError(f'changed expansion registration or renders: {root}')
    identifier_evidence = None
    identifier_ids = set()
    if identifier_admission is not None:
        from render_native_task_repair import identifier_equivalent
        identifier_evidence = load(identifier_admission)
        if (identifier_evidence['source_sha256'] != digest(registration)
                or identifier_evidence['renders_sha256'] != digest(render_path)
                or identifier_evidence['first_screen_sha256'] != digest(screen_path or root / 'lexical-screen.json')
                or identifier_evidence['first_model_sha256'] != screen['model_sha256']
                or identifier_evidence['first_model_sha256'] == identifier_evidence['second_model_sha256']):
            raise ValueError('identifier admission differs from the original training source or recognizers')
        identifier_ids = set(identifier_evidence['admitted'])
    for row in load(registration)['rows']:
        if row['split'] != 'train':
            raise ValueError('an expansion must contain training-only sources')
        # The prior computer-use evaluation verified effects and absence of
        # unnecessary actions. Absence of a tool call alone does not certify
        # the semantic or conversational quality of its spoken answer.
        if source == 'verified-computer-training' and row.get('decision') != 'task':
            continue
        recording = rendered['recordings'][row['id']]
        admission = screen['outcomes'][row['id']]
        if admission['waveform_sha256'] != recording['waveform_sha256']:
            continue
        if admission['number_normalized_word_error_rate'] != 0:
            if row['id'] not in identifier_ids:
                continue
            second = identifier_evidence['outcomes'][row['id']]
            if (second['waveform_sha256'] != recording['waveform_sha256'] or not second['equivalent']
                    or not identifier_equivalent(row['request'], admission['transcript'])
                    or not identifier_equivalent(row['request'], second['transcript'])):
                raise ValueError(f'identifier admission no longer verifies: {row["id"]}')
        if row.get('source_receipt') and digest(Path(row['source_receipt'])) != row['source_receipt_sha256']:
            raise ValueError(f'changed native task receipt: {row["id"]}')
        speech = row.get('spoken_reply', row.get('response', ''))
        try:
            validate_speech_text(speech)
        except ValueError:
            continue
        yield target(source + '-' + row['id'], render_path.parent / recording['waveform'],
                     recording['waveform_sha256'], 'train', row.get('group_id', row.get('kind')),
                     source, row['request'], row.get('decision', 'reply'), speech)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--version', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--computer-expansion', type=Path)
    parser.add_argument('--factual-expansion', type=Path)
    parser.add_argument('--factual-screen', type=Path)
    parser.add_argument('--retention-train-limit', type=int, default=90)
    args = parser.parse_args()
    root = Path('/eval/fine-tuning-suite/phosphor-prism/receipts')
    direct = root / 'prism-contextual-conversation-extension.DpJmlMR9/admitted'
    native = root / 'prism-stratified-connector-fit.Ghm53w/prep'
    media = root / 'prism-entity-curriculum.Mp9KWI'
    rows = [*expression(direct), *trajectories(native / 'train-verified-trajectory.jsonl', media / 'train/clips'),
            *trajectories(native / 'validation-verified-trajectory.jsonl', media / 'validation/clips'),
            *receipt_actions(root / 'prism-read-receipt-curriculum.7CK5KO'),
            *retention(Path('training_suite/outputs/audio-bridge-corpus-v4-nonspeech-recovery/manifest.jsonl'),
                       args.retention_train_limit)]
    if args.computer_expansion:
        rows.extend(expansion(args.computer_expansion, 'verified-computer-training'))
    if args.factual_expansion:
        rows.extend(expansion(args.factual_expansion, 'verified-factual-training', args.factual_screen))
    if args.version in (2, 3):
        for row in rows:
            if row['objective'] == 'direct_audio_response':
                answer = json.loads(row['assistant_target'])
                del answer['heard']
                row['assistant_target'] = json.dumps(answer, ensure_ascii=False, separators=(',', ':'))
                row['objective'] = f'direct_audio_response_v{args.version}'
    hashes = {}
    objectives = {}
    groups = {}
    unique = []
    for row in rows:
        sha = row['audio_sha256']
        if sha in hashes:
            if hashes[sha]['split'] != row['split']:
                raise ValueError('waveform occurs in multiple partitions')
        objective_key = (sha, row['objective'])
        previous = objectives.get(objective_key)
        if previous is not None:
            if previous['assistant_target'] != row['assistant_target']:
                raise ValueError(f'conflicting supervision for the same waveform: {previous["id"]}, {row["id"]}')
            continue
        if row.get('group'):
            family = (row['source'], row['group'])
            if family in groups and groups[family] != row['split']:
                raise ValueError('source family crosses partitions')
            groups[family] = row['split']
        hashes[sha] = row
        objectives[objective_key] = row
        unique.append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / 'manifest.jsonl'
    manifest.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in unique))
    counts = Counter((row['split'], row['objective'], row.get('decision', 'perception')) for row in unique)
    print(json.dumps({'manifest_sha256': digest(manifest), 'count': len(unique), 'counts': [
        {'split': split, 'objective': objective, 'decision': kind, 'count': count}
        for (split, objective, kind), count in sorted(counts.items())]}), flush=True)


if __name__ == '__main__':
    main()
