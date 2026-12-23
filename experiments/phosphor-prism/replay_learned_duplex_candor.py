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
    parser.add_argument('--teacher-device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--learned-device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--ready-file', type=Path)
    parser.add_argument('--cohort-sha256', required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cohort = load_cohort(args.cohort, args.cohort_sha256)
    if args.native_teacher_model:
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
    if args.native_teacher_model:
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
