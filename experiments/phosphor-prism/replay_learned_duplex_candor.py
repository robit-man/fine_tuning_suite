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

from probe_prism_candor_boundaries import summarize
from replay_ornith_duplex_v1 import load_cohort, load_recording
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

    def observe(self, seq, silence_ms, voiced_ms):
        if self.pending is not None and seq >= self.pending['available_seq']:
            if self.pending['epoch'] == self.epoch:
                self.latest = self.pending
            self.pending = None
        interval = 10 if silence_ms >= 200 else 50
        if self.pending is not None or voiced_ms < 320 or seq - self.last_checked < interval or 0 < silence_ms < 200:
            return
        raw = b''.join(frame for index, frame in self.frames if index >= self.start_seq)
        started = time.monotonic()
        probs = self.scorer(raw)
        elapsed = time.monotonic() - started
        self.last_checked = seq
        self.pending = {'epoch': self.epoch, 'through_seq': seq, 'available_seq': seq + math.ceil(elapsed / .02),
                        'silence_ms': silence_ms, 'elapsed_s': elapsed, 'probabilities': probs}
        self.records.append(self.pending)

    def ready(self, last_speech_seq):
        return bool(self.latest and self.latest['silence_ms'] >= 200
                    and self.latest['through_seq'] >= last_speech_seq
                    and self.latest['probabilities']['finished'] >= self.scorer.threshold_at(self.latest['silence_ms']))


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
    for name in ('component', 'upstream-finetune', 'dataset', 'cohort', 'vad', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--cohort-sha256', required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cohort = load_cohort(args.cohort, args.cohort_sha256)
    scorer = LearnedDuplexTurnPolicy(args.component, args.upstream_finetune)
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
              'readout_sha256': hashlib.sha256((args.component / 'readout.safetensors').read_bytes()).hexdigest(),
              'threshold': scorer.threshold, 'outcomes': outcomes}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
