"""Calibrate the grafted Thinker's original four-way turn question on registered audio."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time
import wave

import numpy as np

from fit_duplex_turn_readout import causal_schedule
from replay_learned_duplex_candor import NativeEndpointPolicy
from collect_duplexjev_turn_teacher import LABELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    rows = [row for row in rows if row['split'] == 'validation' and row['objective'] == 'native_floor_decision']
    if not rows:
        raise ValueError('no registered native floor calibration records')
    args.output.mkdir(parents=True, exist_ok=False)
    scorer = NativeEndpointPolicy(args.endpoint)
    probabilities, labels, examples = [], [], []
    with (args.output / 'cases.jsonl').open('x', buffering=1) as log:
        for index, row in enumerate(rows, 1):
            path = Path(row['audio'])
            if hashlib.sha256(path.read_bytes()).hexdigest() != row['audio_sha256']:
                raise ValueError('changed native floor calibration waveform')
            with wave.open(str(path), 'rb') as stream:
                if stream.getparams()[:3] != (1, 2, 16000):
                    raise ValueError('invalid calibration PCM format')
                pcm = stream.readframes(stream.getnframes())
            start = time.monotonic()
            prob = scorer(pcm)
            labels.append({'within_act_pause': 0, 'speaker_handoff': 1, 'backchannel': 2}[row['floor_label']])
            probabilities.append([prob[name] for name in LABELS])
            examples.append(({'id': row['floor_event_id'], 'meeting': row['group'],
                              'checkpoint_delay_ms': row.get('checkpoint_delay_ms') or 200},))
            result = {'id': row['id'], 'floor_label': row['floor_label'], 'probabilities': prob,
                      'elapsed_s': time.monotonic() - start, 'done': index, 'total': len(rows)}
            log.write(json.dumps(result) + '\n')
            print(json.dumps(result), flush=True)
    schedule, scores = causal_schedule(np.asarray(probabilities, dtype=np.float32), np.array(labels),
                                       SimpleNamespace(examples=examples), .01, scorer.checkpoints)
    report = {'scope': 'Native Thinker calibration only; independent CANDOR not used',
              'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(), 'calibration': scores,
              'causal_schedule': schedule, 'protocol_misses': scorer.protocol_misses, 'logical_cases': len(rows)}
    (args.output / 'schedule.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
