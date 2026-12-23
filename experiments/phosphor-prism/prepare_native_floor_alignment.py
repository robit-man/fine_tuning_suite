"""Materialize source-pinned native turn-check supervision from existing teacher receipts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import wave

from collect_duplexjev_turn_teacher import LABELS, LETTERS, original_question
from training_suite.training.audio_bridge_data import AUDIO_BRIDGE_DATASET_SCHEMA


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def select(rows, limit):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['label'], round(row.get('checkpoint_delay_ms', 200) / 100), row['meeting'])].append(row)
    for group in groups.values():
        group.sort(key=lambda row: hashlib.sha256(row['pcm_sha256'].encode()).digest(), reverse=True)
    selected = []
    while len(selected) < limit and any(groups.values()):
        for key in sorted(groups):
            if groups[key] and len(selected) < limit:
                selected.append(groups[key].pop())
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, action='append', required=True)
    parser.add_argument('--inventory', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse-manifest', type=Path, help='reuse verified exact PCM materialized by a prior registration')
    parser.add_argument('--train-limit', type=int, default=2000)
    parser.add_argument('--calibration-limit', type=int, default=240)
    args = parser.parse_args()
    inventories = {digest(path): (path.parent, {(row['meeting'], row['channel']): row
                  for row in json.loads(path.read_text())['tracks']}) for path in args.inventory}
    sources = {}
    partitions = defaultdict(set)
    conflicts = set()
    for path in args.receipt:
        source_sha = digest(path)
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row['partition'] not in {'train', 'calibration'} or row['label'] not in {'speaker_handoff', 'within_act_pause', 'backchannel'}:
                raise ValueError('native floor fit requires manually labeled train/calibration evidence only')
            if row['source_inventory_sha256'] not in inventories:
                raise ValueError('unregistered teacher headset inventory')
            key = row['pcm_sha256']
            previous = sources.get(key)
            if previous and (previous['partition'], previous['label']) != (row['partition'], row['label']):
                conflicts.add(key)
            sources.setdefault(key, {**row, 'receipt_sha256': source_sha})
            partitions[row['partition']].add(row['meeting'])
    if partitions['train'] & partitions['calibration']:
        raise ValueError('native floor fit and calibration meetings overlap')
    question, order = original_question('', 0)
    question = question.removeprefix('The user said: \n\n')
    output = args.output
    recordings = output / 'recordings'
    recordings.mkdir(parents=True, exist_ok=False)
    candidates = [row for key, row in sources.items() if key not in conflicts]
    selected = [*select([row for row in candidates if row['partition'] == 'train'], args.train_limit),
                *select([row for row in candidates if row['partition'] == 'calibration'], args.calibration_limit)]
    counts = Counter()
    verified_tracks = set()
    reuse = {row['source_pcm_sha256']: row for row in (json.loads(line) for line in args.reuse_manifest.read_text().splitlines())} if args.reuse_manifest else {}
    with (output / 'manifest.jsonl').open('x', buffering=1) as manifest:
        for index, row in enumerate(selected, 1):
            root, tracks = inventories[row['source_inventory_sha256']]
            track = tracks[row['meeting'], row['channel']]
            path = root / track['path']
            if track['sha256'] != row['headset_sha256']:
                raise ValueError('teacher headset identity differs from inventory')
            filename = recordings / (row['pcm_sha256'] + '.wav')
            if previous := reuse.get(row['pcm_sha256']):
                existing = Path(previous['audio'])
                if digest(existing) != previous['audio_sha256']:
                    raise ValueError('previously materialized native floor audio changed')
                with wave.open(str(existing), 'rb') as stream:
                    if stream.getparams()[:3] != (1, 2, 16000) or hashlib.sha256(stream.readframes(stream.getnframes())).hexdigest() != row['pcm_sha256']:
                        raise ValueError('previously materialized PCM does not match the native teacher')
                filename.symlink_to(existing.resolve())
            else:
                if path not in verified_tracks:
                    if digest(path) != track['sha256']:
                        raise ValueError(f'changed source headset {path}')
                    verified_tracks.add(path)
                with wave.open(str(path), 'rb') as stream:
                    if stream.getparams()[:3] != (1, 2, 16000):
                        raise ValueError('unexpected source audio format')
                    stream.setpos(row['start_sample'])
                    pcm = stream.readframes(row['end_sample'] - row['start_sample'])
                if hashlib.sha256(pcm).hexdigest() != row['pcm_sha256']:
                    raise ValueError('teacher PCM does not match the registered causal slice')
                with wave.open(str(filename), 'wb') as stream:
                    stream.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                    stream.writeframes(pcm)
            probabilities = row['teacher_probabilities']
            label = row['label']
            category = {'speaker_handoff': 'finished', 'backchannel': 'backchannel'}.get(label)
            if category is None:
                category = max(('continuing', 'waiting'), key=probabilities.get)
            answer = LETTERS[order.index(LABELS.index(category))]
            split = 'train' if row['partition'] == 'train' else 'validation'
            record = {'schema': AUDIO_BRIDGE_DATASET_SCHEMA, 'id': 'floor-' + row['pcm_sha256'],
                      'audio': str(filename.resolve()), 'audio_sha256': digest(filename), 'current_visual_input': False,
                      'split': split, 'group': row['meeting'], 'source': 'original native Sophon causal floor teacher and manual annotations',
                      'transcript': '', 'objective': 'native_floor_decision', 'assistant_target': answer,
                      'native_floor_instruction': question, 'floor_label': label, 'floor_target': category,
                      'floor_event_id': row['id'],
                      'teacher_probabilities': probabilities, 'source_pcm_sha256': row['pcm_sha256'],
                      'teacher_receipt_sha256': row['receipt_sha256'], 'checkpoint_delay_ms': row.get('checkpoint_delay_ms')}
            manifest.write(json.dumps(record, ensure_ascii=False) + '\n')
            counts[f'{split}_{label}'] += 1
            print(json.dumps({'id': record['id'], 'done': index, 'total': len(selected)}), flush=True)
    report = {'manifest_sha256': digest(output / 'manifest.jsonl'), 'counts': dict(counts),
              'unique_causal_candidates': len(candidates), 'conflicting_duplicate_pcm': len(conflicts),
              'teacher_receipts': [str(path) for path in args.receipt]}
    (output / 'dataset_report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
