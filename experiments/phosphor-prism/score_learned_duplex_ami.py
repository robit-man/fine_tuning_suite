"""Evaluate the frozen native turn readout on independent AMI backchannels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import wave

import torch

from training_suite.sophon_duplex_policy import LearnedDuplexTurnPolicy


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('component', 'upstream-finetune', 'inventory', 'receipt', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    receipt = json.loads(args.receipt.read_text())
    if digest(args.inventory) != receipt['headset_inventory_sha256']:
        raise ValueError('AMI headset inventory changed')
    tracks = {(row['meeting'], row['channel']): row for row in json.loads(args.inventory.read_text())['tracks']}
    scorer = LearnedDuplexTurnPolicy(args.component, args.upstream_finetune)
    verified = set()
    rows = []
    for row in receipt['rows']:
        if row['label'] != 'Backchannel':
            continue
        track = tracks[row['meeting'], row['actor_channel']]
        path = args.inventory.parent / track['path']
        if path not in verified:
            if digest(path) != track['sha256']:
                raise ValueError('AMI original recording changed')
            verified.add(path)
        start, end = max(0, row['start'] - 1600), min(track['frames'], row['end'] + 3200)
        with wave.open(str(path)) as stream:
            if stream.getparams()[:3] != (1, 2, 16000):
                raise ValueError('AMI input format changed')
            stream.setpos(start)
            pcm = stream.readframes(end - start)
        began = time.monotonic()
        probabilities = scorer(pcm)
        rows.append({'annotation': row['annotation'], 'meeting': row['meeting'], 'pcm_sha256': hashlib.sha256(pcm).hexdigest(),
                     'probabilities': probabilities, 'released': probabilities['finished'] >= scorer.threshold_at(200),
                     'elapsed_s': time.monotonic() - began})
        print(json.dumps({'completed': len(rows), 'total': receipt['all_selected']['labels']['Backchannel']}), flush=True)
    count = len(rows)
    released = sum(row['released'] for row in rows)
    report = {'count': count, 'released': released, 'false_release_rate': released / count,
              'threshold': scorer.threshold, 'source_receipt_sha256': digest(args.receipt),
              'readout_sha256': digest(args.component / 'readout.safetensors'), 'rows': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}), flush=True)


if __name__ == '__main__':
    main()
