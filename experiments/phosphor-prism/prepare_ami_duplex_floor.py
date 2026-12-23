"""Select and materialize speaker-disjoint AMI manual floor evidence for training and calibration."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import wave
from zipfile import ZipFile

from audit_ami_backchannels import NITE, RATE, digest, words_and_acts, xml


def meeting_candidates(archive, meeting, participants, excluded_labels, *, minimum_gap=.64, maximum_gap=1.6):
    acts = []
    for actor, channel in participants.items():
        _, annotated = words_and_acts(archive, meeting, actor, labels=None)
        for identity, label, words in annotated:
            if label not in excluded_labels and words:
                acts.append((words[0][0], max(word[1] for word in words), actor, channel, identity, words))
    acts.sort()
    starts = [act[0] for act in acts]
    own_starts = defaultdict(list)
    for start, _, actor, *_ in acts:
        own_starts[actor].append(start)
    candidates = defaultdict(list)
    for start, end, actor, channel, identity, words in acts:
        for (_, left, _), (right, _, _) in zip(words, words[1:]):
            if minimum_gap * RATE <= right - left <= maximum_gap * RATE:
                candidates['within_act_pause'].append((left, right, actor, channel, identity))
        index = bisect_left(starts, end)
        if index == len(acts) or not minimum_gap * RATE <= acts[index][0] - end <= maximum_gap * RATE:
            continue
        following = acts[index]
        if following[2] == actor:
            continue
        own_index = bisect_left(own_starts[actor], end)
        if own_index < len(own_starts[actor]) and own_starts[actor][own_index] < end + maximum_gap * RATE:
            continue
        if any(other[2] != actor and other[1] > end for other in acts[:index]):
            continue
        candidates['speaker_handoff'].append((end, following[0], actor, channel, identity))
    return candidates


def extend_registered_floor(annotations, registration, output, minimum_gap, maximum_gap, quota, *, preserve_class_counts=False):
    """Add longer manually annotated gaps on the same disjoint speaker partitions."""
    prior = json.loads(registration.read_text())
    if digest(annotations) != prior['source_annotation_sha256']:
        raise ValueError('source AMI annotations changed')
    if not 0 < minimum_gap < maximum_gap:
        raise ValueError('invalid extended gap range')
    examples = defaultdict(list)
    with ZipFile(annotations) as archive:
        metadata = {row.attrib['observation']: row for row in xml(archive, 'corpusResources/meetings.xml').findall('meeting')}
        excluded = {node.attrib[NITE + 'id'] for node in xml(archive, 'ontologies/da-types.xml').iter()
                    if node.get('gloss') in {'Backchannel', 'Other', 'Unlab', 'Assess'}}
        for meeting, split in prior['meeting_splits'].items():
            people = {person.attrib['nxt_agent']: int(person.attrib['channel']) for person in metadata[meeting].findall('speaker')}
            candidates = meeting_candidates(archive, meeting, people, excluded, minimum_gap=minimum_gap, maximum_gap=maximum_gap)
            for kind, values in candidates.items():
                for boundary, following, actor, channel, act in sorted(values, key=lambda row: hashlib.sha256(repr(row).encode()).digest())[:quota]:
                    examples[split, kind].append({'meeting': meeting, 'split': split, 'kind': kind, 'boundary_s': boundary / RATE,
                                                  'next_speech_s': following / RATE, 'speaker': actor, 'channel': channel, 'act_id': act})
    balanced = []
    for split in ('train', 'calibration'):
        groups = [examples[split, kind] for kind in ('within_act_pause', 'speaker_handoff')]
        for group in groups:
            group.sort(key=lambda row: hashlib.sha256(repr(row).encode()).digest())
        if preserve_class_counts:
            balanced.extend(row for group in groups for row in group)
        else:
            balanced.extend(row for pair in zip(*groups) for row in pair)
    if not balanced:
        raise ValueError('no manually annotated longer causal examples')
    receipt = {**prior, 'parent_registration_sha256': digest(registration), 'gap_range_seconds': [minimum_gap, maximum_gap],
               'label_counts': dict(Counter(f'{row["split"]}_{row["kind"]}' for row in balanced)), 'examples': balanced}
    if preserve_class_counts:
        receipt['preserve_class_counts'] = True
    output.mkdir(parents=True, exist_ok=True)
    (output / 'causal.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'event': 'registered', 'counts': receipt['label_counts'], 'candidate_counts': {
        f'{split}_{kind}': len(rows) for (split, kind), rows in examples.items()}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--excluded-inventory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-meetings', type=int, default=8)
    parser.add_argument('--calibration-meetings', type=int, default=4)
    parser.add_argument('--quota', type=int, default=30)
    parser.add_argument('--download-workers', type=int, default=1)
    parser.add_argument('--preserve-class-counts', action='store_true', help='retain sparse label families in an extended registration')
    parser.add_argument('--extend-registration', type=Path, help='reuse previously registered speaker splits and existing headset files')
    parser.add_argument('--minimum-gap', type=float, default=1.65)
    parser.add_argument('--maximum-gap', type=float, default=3.2)
    args = parser.parse_args()
    if args.extend_registration:
        extend_registered_floor(args.annotations, args.extend_registration, args.output, args.minimum_gap, args.maximum_gap,
                                args.quota, preserve_class_counts=args.preserve_class_counts)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    excluded_meetings = {row['meeting'] for row in json.loads(args.excluded_inventory.read_text())['tracks']}
    selected, examples, participants_by_meeting = {}, [], {}
    with ZipFile(args.annotations) as archive:
        members = set(archive.namelist())
        metadata = {row.attrib['observation']: row for row in xml(archive, 'corpusResources/meetings.xml').findall('meeting')}
        excluded = {node.attrib[NITE + 'id'] for node in xml(archive, 'ontologies/da-types.xml').iter()
                    if node.get('gloss') in {'Backchannel', 'Other', 'Unlab', 'Assess'}}

        def people(meeting):
            return {person.attrib['nxt_agent']: (int(person.attrib['channel']), person.attrib['global_name'])
                    for person in metadata[meeting].findall('speaker') if all(key in person.attrib for key in ('nxt_agent', 'channel', 'global_name'))}

        seen = {identity for meeting in excluded_meetings for _, identity in people(meeting).values()}
        groups = [('train', args.train_meetings), ('calibration', args.calibration_meetings)]
        for split, required in groups:
            count = 0
            ranked = sorted(metadata, key=lambda meeting: hashlib.sha256(meeting.encode()).digest())
            for meeting in ranked:
                if meeting in excluded_meetings or meeting in selected:
                    continue
                persons = people(meeting)
                identities = {identity for _, identity in persons.values()}
                if len(identities) != 4 or seen & identities or {channel for channel, _ in persons.values()} != set(range(4)):
                    continue
                if not all(f'words/{meeting}.{actor}.words.xml' in members and
                           f'dialogueActs/{meeting}.{actor}.dialog-act.xml' in members for actor in persons):
                    continue
                candidates = meeting_candidates(archive, meeting, {actor: channel for actor, (channel, _) in persons.items()}, excluded)
                quota = min(args.quota, len(candidates['within_act_pause']), len(candidates['speaker_handoff']))
                if quota < 8:
                    continue
                for kind, values in candidates.items():
                    for boundary, resume, actor, channel, act in sorted(values, key=lambda row: hashlib.sha256(repr(row).encode()).digest())[:quota]:
                        examples.append({'meeting': meeting, 'split': split, 'kind': kind, 'boundary_s': boundary / RATE,
                                         'next_speech_s': resume / RATE, 'speaker': actor, 'channel': channel, 'act_id': act})
                seen.update(identities)
                selected[meeting] = split
                participants_by_meeting[meeting] = sorted(persons.values())
                count += 1
                if count == required:
                    break
            if count != required:
                raise ValueError(f'only {count} independent AMI {split} meetings meet the registered criteria')
    receipt = {'source_annotation_sha256': digest(args.annotations), 'excluded_meetings': sorted(excluded_meetings),
               'meeting_splits': selected, 'participants': participants_by_meeting,
               'label_counts': dict(Counter(f'{row["split"]}_{row["kind"]}' for row in examples)), 'examples': examples}
    (args.output / 'causal.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'event': 'registered', 'meetings': len(selected), 'counts': receipt['label_counts']}), flush=True)
    audio_dir = args.output / 'headsets'
    audio_dir.mkdir(exist_ok=True)
    needed = sorted({(row['meeting'], row['channel']) for row in examples})

    def fetch(key):
        meeting, channel = key
        name = f'{meeting}.Headset-{channel}.wav'
        target = audio_dir / name
        url = f'https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{meeting}/audio/{name}'
        if not target.exists():
            temporary = target.with_suffix('.partial')
            subprocess.run(['curl', '--fail', '--location', '--silent', '--show-error', '--retry', '8',
                            '--retry-delay', '3', '--retry-all-errors', '--connect-timeout', '30', '--max-time', '300',
                            '--continue-at', '-', '--output', str(temporary), url], check=True)
            with wave.open(str(temporary), 'rb') as stream:
                if stream.getparams()[:3] != (1, 2, RATE):
                    raise ValueError(f'publisher headset format changed: {name}')
                stream.setpos(stream.getnframes() - 1)
                if len(stream.readframes(1)) != 2:
                    raise ValueError(f'incomplete publisher headset: {name}')
            temporary.replace(target)
        with wave.open(str(target), 'rb') as stream:
            if stream.getparams()[:3] != (1, 2, RATE):
                raise ValueError(f'invalid headset format: {name}')
            frames = stream.getnframes()
        return {'meeting': meeting, 'channel': channel, 'url': url, 'path': str(target.relative_to(args.output)),
                'frames': frames, 'sample_rate': RATE, 'bytes': target.stat().st_size, 'sha256': digest(target)}

    tracks = []
    with ThreadPoolExecutor(max_workers=args.download_workers) as executor:
        for future in as_completed([executor.submit(fetch, key) for key in needed]):
            track = future.result()
            tracks.append(track)
            print(json.dumps({'event': 'downloaded', 'done': len(tracks), 'total': len(needed), 'track': track['path']}), flush=True)
    (args.output / 'headset-inventory.json').write_text(json.dumps({'source': 'AMI official headset mirror',
        'source_annotation_sha256': digest(args.annotations), 'tracks': sorted(tracks, key=lambda track: (track['meeting'], track['channel']))}, indent=2) + '\n')


if __name__ == '__main__':
    main()
