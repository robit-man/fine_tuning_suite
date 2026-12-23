"""Score a frozen learned duplex readout on independent CANDOR event timing.

Replay actual causal waveform prefixes. The real CPU encoder and readout
run synchronously for repeatability; their measured inference duration is
placed on the simulated 20 ms capture clock before a result can be used.
This is an offline decision-clock test. Live playback and tool effects are
qualified separately.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from probe_prism_candor_boundaries import summarize, load_cohort, load_recording
from training_suite.sophon_duplex_policy import LearnedDuplexTurnPolicy, WINDOW_FRAMES
from training_suite.sophon_vad import SileroSpeechProbability, SophonVoiceBoundaries


class MeasuredClockGate:
    def __init__(self, scorer):
        self.scorer = scorer
        self.frames = deque(maxlen=WINDOW_FRAMES)
        self.start_seq = 0
        self.records = []
        self.epoch = 0
        self.pending = None
        self.resume()

    def append(self, seq, pcm):
        self.frames.append((seq, pcm))

    def begin(self, seq):
        self.start_seq = max(0, seq - 20)
        self.resume()

    def resume(self):
        self.epoch += 1
        self.latest = None
        self.last_checked = -1000
        self.last_delay = 0

    def observe(self, seq, silence_ms, voiced_ms):
        if self.pending is not None and seq >= self.pending['available_seq']:
            if self.pending['epoch'] == self.epoch:
                self.latest = self.pending
            self.pending = None
        schedule = getattr(self.scorer, 'checkpoints', ())
        delay = next((value for value in schedule if self.last_delay < value <= silence_ms), None)
        interval = 10 if silence_ms >= 200 else 50
        if self.pending is not None or voiced_ms < 320:
            return
        if schedule and delay is None:
            return
        if not schedule and (seq - self.last_checked < interval or 0 < silence_ms < 200):
            return
        raw = b''.join(frame for index, frame in self.frames if index >= self.start_seq)
        started = time.monotonic()
        probs = self.scorer(raw)
        elapsed = time.monotonic() - started
        self.last_checked = seq
        if delay is not None:
            self.last_delay = delay
        self.pending = {'epoch': self.epoch, 'through_seq': seq, 'available_seq': seq + math.ceil(elapsed / .02),
                        'silence_ms': silence_ms, 'check_ms': delay if delay is not None else silence_ms,
                        'elapsed_s': elapsed, 'probabilities': probs}
        self.records.append(self.pending)

    def ready(self, last_speech_seq):
        return bool(self.latest and self.latest['silence_ms'] >= 200
                    and self.latest['through_seq'] >= last_speech_seq
                    and self.latest['probabilities']['finished'] >= self.scorer.threshold_at(self.latest['check_ms']))


class NativeTeacherPolicy:
    """Original native 4B full-length turn decision with the pinned Sophon release schedule."""

    checkpoints = (200, 350, 500, 800, 1300, 2000)
    thresholds = (.95, .85, .7, .5, .35, .25)
    threshold = thresholds[0]

    def __init__(self, model, source, threads, device):
        from collect_duplexjev_turn_teacher import load_teacher
        self.model, self.processor = load_teacher(model, source, threads, device)

    def __call__(self, pcm):
        from collect_duplexjev_turn_teacher import distribution
        return distribution(self.model, self.processor, pcm)[0]

    def threshold_at(self, silence_ms):
        return next((threshold for delay, threshold in reversed(tuple(zip(self.checkpoints, self.thresholds)))
                     if silence_ms >= delay), self.threshold)


class NativeEndpointPolicy(NativeTeacherPolicy):
    """Ask the grafted Thinker the same native four-way question with real audio."""

    def __init__(self, endpoint, schedule=None):
        import httpx

        self.client = httpx.Client(timeout=30)
        self.endpoint = endpoint
        self.protocol_misses = 0
        if schedule is not None:
            registered = json.loads(schedule.read_text())['causal_schedule']
            self.checkpoints = tuple(int(row['silence_ms']) for row in registered)
            self.thresholds = tuple(float(row['threshold']) for row in registered)
            if (not self.checkpoints or self.checkpoints[0] != 200
                    or any(a >= b for a, b in zip(self.checkpoints, self.checkpoints[1:]))
                    or any(not 0 <= threshold <= 1 for threshold in self.thresholds)):
                raise ValueError('invalid calibrated native floor schedule')
            self.threshold = self.thresholds[0]

    def __call__(self, pcm):
        import numpy as np
        import base64
        import io
        import wave
        from collect_duplexjev_turn_teacher import original_question, LABELS, LETTERS

        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as output:
            output.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            output.writeframes(pcm)
        question, order = original_question('', 0)
        content = [{'type': 'input_audio', 'input_audio': {'data': base64.b64encode(buffer.getvalue()).decode(), 'format': 'wav'}},
                   {'type': 'text', 'text': question.removeprefix('The user said: \n\n')}]
        response = self.client.post(self.endpoint, json={'model': 'phosphor', 'messages': [{'role': 'user', 'content': content}],
                                    'max_tokens': 1, 'temperature': 0, 'logprobs': True, 'top_logprobs': 20,
                                    'chat_template_kwargs': {'enable_thinking': False}})
        response.raise_for_status()
        choice = response.json()['choices'][0]
        top = {}
        for token in choice['logprobs']['content'][0]['top_logprobs']:
            key = token['token'].strip()
            top[key] = max(top.get(key, -1e9), token['logprob'])
        if not any(letter in top for letter in LETTERS):
            # A model that cannot emit the registered protocol has supplied no
            # evidence for release. Keep this failure visible in the receipt.
            self.protocol_misses += 1
            return {'finished': 0., 'continuing': 0., 'backchannel': 0., 'waiting': 1.}
        scores = np.array([top.get(letter, -1e9) for letter in LETTERS])
        probabilities = np.exp(scores - scores.max())
        probabilities /= probabilities.sum()
        return {LABELS[category]: float(probability) for category, probability in zip(order, probabilities)}


def replay(pcm, vad, scorer):
    evaluator = MeasuredClockGate(scorer)
    detector = SophonVoiceBoundaries(SileroSpeechProbability(vad), start_ms=128, draft_silence_ms=64,
                                     min_draft_speech_ms=320, learned_turn_gate=evaluator)
    baseline = SophonVoiceBoundaries(SileroSpeechProbability(vad), start_ms=128, draft_silence_ms=64,
                                     min_draft_speech_ms=320)
    events = {name: {kind: [] for kind in ('commit', 'draft', 'speech_resumed')} for name in ('learned', 'vad')}
    raw = pcm + bytes((-len(pcm)) % 640 + 150 * 640)
    for seq, offset in enumerate(range(0, len(raw), 640)):
        for name, engine in (('learned', detector), ('vad', baseline)):
            for event in engine.feed(seq, raw[offset:offset+640]):
                if event.kind in events[name]:
                    events[name][event.kind].append((event.detected_at_seq + 1) * .02)
    return events, evaluator.records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('upstream-finetune', 'dataset', 'cohort', 'vad', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument('--component', type=Path)
    models.add_argument('--native-teacher-model', type=Path)
    models.add_argument('--native-endpoint')
    parser.add_argument('--native-schedule', type=Path)
    parser.add_argument('--teacher-device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--learned-device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--ready-file', type=Path)
    parser.add_argument('--cohort-sha256', required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cohort = load_cohort(args.cohort, args.cohort_sha256)
    if args.native_endpoint:
        scorer = NativeEndpointPolicy(args.native_endpoint, args.native_schedule)
    elif args.native_teacher_model:
        scorer = NativeTeacherPolicy(args.native_teacher_model, args.upstream_finetune, args.threads, args.teacher_device)
    else:
        scorer = LearnedDuplexTurnPolicy(args.component, args.upstream_finetune, device=args.learned_device)
    if args.ready_file:
        args.ready_file.write_text('resident\n')
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'cases.jsonl'
    seen = set()
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            seen.add((row['subset'], row['id']))
    with path.open('a', buffering=1) as stream:
        for row in cohort['cases']:
            if (row['subset'], row['case']) in seen:
                continue
            _, pcm, labels = load_recording(args.dataset / row['subset'] / str(row['case']), row)
            policies, decisions = replay(pcm, args.vad, scorer)
            result = {'subset': row['subset'], 'id': row['case'], 'input_sha256': row['input_sha256'],
                      'intervals': [label['timestamp'] for label in labels], 'policies': policies,
                      'decisions': decisions}
            stream.write(json.dumps(result, allow_nan=False) + '\n')
            seen.add((row['subset'], row['case']))
            print(json.dumps({'completed': len(seen), 'total': len(cohort['cases'])}), flush=True)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    outcomes = summarize(records, ('learned', 'vad'))
    report = {'scope': __doc__.splitlines()[0], 'cohort_sha256': args.cohort_sha256,
              'threshold': scorer.threshold, 'outcomes': outcomes}
    if args.native_endpoint:
        report.update(scope='Grafted native Thinker four-way turn decision with original measured-clock release schedule',
                      endpoint=args.native_endpoint, protocol_misses=scorer.protocol_misses,
                      check_schedule=list(zip(scorer.checkpoints, scorer.thresholds)))
        if args.native_schedule:
            report['calibration_schedule_sha256'] = hashlib.sha256(args.native_schedule.read_bytes()).hexdigest()
    elif args.native_teacher_model:
        report.update(scope='Original 4B native teacher measured-clock CANDOR replay with original check schedule',
                      teacher_index_sha256=hashlib.sha256((args.native_teacher_model / 'model.safetensors.index.json').read_bytes()).hexdigest(),
                      teacher_device=args.teacher_device, check_schedule=list(zip(scorer.checkpoints, scorer.thresholds)))
    else:
        report.update(readout_sha256=hashlib.sha256((args.component / 'readout.safetensors').read_bytes()).hexdigest(),
                      learned_device=args.learned_device)
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
