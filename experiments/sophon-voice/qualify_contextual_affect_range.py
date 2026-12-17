"""Measure actual learned-affect PCM on a broad, independently registered word panel."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import time
import wave

from audit_opening_breath import digest, read_pinned, write_json
from score_native_e2_expressive_development import AXES, inspect
from training_suite.sophon_affect import GRADES, STYLES
from training_suite.sophon_speech import SophonSpeech


def register(source, expected, out):
    registration = read_pinned(source, expected)
    rows = [row for row in registration['rows'] if row['partition'] == 'separate-validation']
    if set(row['style'] for row in rows) != {*STYLES, 'neutral'}:
        raise ValueError('The separate contextual panel must cover all learned styles and neutral')
    groups, clips = {}, {}
    for row in rows:
        style, text = row['style'], row['spoken_reply']
        key = sha256((style + '\0' + text).encode()).hexdigest()[:20]
        if key in groups:
            groups[key]['sources'].append(row['id'])
            continue
        arms = {'neutral': None} if style == 'neutral' else {'neutral': None, **{grade: [style, grade] for grade in GRADES}}
        ids = {}
        for name, cue in arms.items():
            identifier = sha256((text + '\0' + json.dumps(cue)).encode()).hexdigest()[:24]
            ids[name] = identifier
            if identifier not in clips:
                clips[identifier] = {'id': identifier, 'text': text, 'cue': cue}
        groups[key] = {'id': key, 'style': style, 'text': text, 'arms': ids, 'sources': [row['id']]}
    panel = {'scope': 'Held contextual reply wording, direct explicit control synthesis in the published native voice; no language-model selection claim. Every expressive script has a neutral, light, and strong counterpart.',
             'source_registration_sha256': expected, 'groups': list(groups.values()), 'clips': list(clips.values())}
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = out / 'registration.json'
    if path.exists():
        if json.loads(path.read_text()) != panel:
            raise ValueError('Frozen broad control panel changed')
    else:
        write_json(path, panel)
    return panel


def render(panel, out, worker_url):
    worker = SophonSpeech(worker_url, allow_affect=True, timeout_s=60)
    path = out / 'summary.json'
    previous = {row['id']: row for row in json.loads(path.read_text())['rows']} if path.exists() else {}
    rows = []
    for clip in panel['clips']:
        identifier, cue = clip['id'], clip['cue']
        file = out / (identifier + '.wav')
        old = previous.get(identifier)
        if old and old['status'] == 'captured' and old['text'] == clip['text'] and old['cue'] == cue and digest(file) == old['sha256']:
            row = old
        else:
            start = time.monotonic()
            markup = f'[affect={cue[0]}:{cue[1]}] ' if cue else ''
            try:
                pcm = b''.join(worker.frames(markup + clip['text'], 'en'))
                if not pcm or len(pcm) % 2:
                    raise RuntimeError('Native speech returned incomplete PCM16')
                with wave.open(str(file), 'wb') as output:
                    output.setnchannels(1)
                    output.setsampwidth(2)
                    output.setframerate(24_000)
                    output.writeframes(pcm)
                row = dict(clip, file=str(file), sha256=digest(file), samples=len(pcm)//2, status='captured', wall_seconds=time.monotonic()-start)
            except Exception as exc:
                row = dict(clip, status='failed', error=str(exc))
        rows.append(row)
        temporary = path.with_suffix('.pending')
        temporary.write_text(json.dumps({'registration_sha256': digest(out/'registration.json'), 'rows': rows}, indent=2)+'\n')
        temporary.replace(path)
        print(f'clip {len(rows)}/{len(panel["clips"])} {identifier} {row["status"]}', flush=True)
    captured = [row for row in rows if row['status'] == 'captured']
    cases = [{'id': row['id'], 'text': row['text'], 'file': Path(row['file']).name, 'waveform_sha256': row['sha256'],
              'samples': row['samples'], 'language': 'en', 'sample_rate_hz': 24_000, 'max_arrival_gap_ms': None} for row in captured]
    write_json(out/'whisper-input.json', {'cases': cases})
    write_json(out/'ctc-input.json', {'review': [{'parent': row['id'], 'annotation': row['text'],
                    'playback': {'file': str(out / row['file']), 'sha256': row['waveform_sha256']},
                    'speaker': 'default-native', 'review_stratum': 'broad-held-control'} for row in cases]})
    return rows


def score(out):
    panel = json.loads((out/'registration.json').read_text())
    capture = json.loads((out/'summary.json').read_text())
    if capture['registration_sha256'] != digest(out/'registration.json'):
        raise ValueError('Broad actual PCM registration differs')
    rows = {row['id']: row for row in capture['rows']}
    lexical = {row['id']: row for row in json.loads((out/'audibility.json').read_text())['rows']}
    acoustic = {name: inspect(row) for name, row in rows.items() if row['status'] == 'captured'}
    by_style = defaultdict(list)
    results = []
    for group in panel['groups']:
        arms = group['arms']
        observed = {name: acoustic.get(identifier) for name, identifier in arms.items()}
        word_checks = {name: lexical.get(identifier) for name, identifier in arms.items()}
        changes = {}
        if observed.get('neutral'):
            for name, take in observed.items():
                if take is not None and name != 'neutral':
                    changes[name] = {axis: take[axis] - observed['neutral'][axis]
                                     for axis in AXES if take.get(axis) is not None and observed['neutral'].get(axis) is not None}
        stamps = [rows.get(identifier, {}).get('sha256') for identifier in arms.values()]
        result = dict(group, acoustic=observed, word_checks=word_checks, changes=changes,
                      distinct=all(stamps) and len(set(stamps)) == len(stamps))
        results.append(result)
        by_style[group['style']].append(result)
    summary = {}
    for style, group in by_style.items():
        summary[style] = {'script_groups': len(group), 'distinct_groups': sum(bool(row['distinct']) for row in group),
                          'all_words_and_endings': sum(all(check and check['both_transcripts_exact'] and check['final_word_supported'] for check in row['word_checks'].values()) for row in group),
                          'median_changes': {grade: {axis: median([row['changes'][grade][axis] for row in group if axis in row['changes'].get(grade,{})])
                                                    for axis in AXES if any(axis in row['changes'].get(grade,{}) for row in group)} for grade in GRADES}}
    write_json(out/'broad-control-decision.json', {'scope': 'Actual separate reply scripts, paired neutral/light/strong PCM and independent word/peak checks. Acoustic directions are observations; perceptual expressive appropriateness still needs separate evaluation.',
                'registered_clips': len(panel['clips']), 'captured_clips': len(acoustic), 'style_summary': summary, 'rows': results})


if __name__ == '__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('register','render','score'))
    parser.add_argument('--source',type=Path)
    parser.add_argument('--source-sha256')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--worker-url')
    args=parser.parse_args()
    if args.mode=='score':
        score(args.out)
    else:
        panel=register(args.source,args.source_sha256,args.out)
        print(json.dumps({'groups':len(panel['groups']),'clips':len(panel['clips'])}),flush=True)
        if args.mode=='render':
            render(panel,args.out,args.worker_url)
