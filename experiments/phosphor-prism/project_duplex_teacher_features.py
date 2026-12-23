"""Reuse archived original acoustic features in their original native language embedding space."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from training_suite.sophon_duplex_policy import load_native_turn_projector


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def feature_directory(receipt):
    return receipt.parent / ('train-features' if receipt.name == 'full-train.jsonl' else receipt.stem + '-features')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoder', type=Path, required=True)
    parser.add_argument('--upstream-finetune', type=Path, required=True)
    parser.add_argument('--receipts', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    projector = load_native_turn_projector(args.encoder, args.upstream_finetune)
    projector_sha = digest(args.encoder / 'projector.safetensors')
    args.output.mkdir(parents=True, exist_ok=True)
    total = sum(len(receipt.read_text().splitlines()) for receipt in args.receipts)
    completed = 0
    for receipt in args.receipts:
        target = args.output / receipt.name
        output_features = feature_directory(target)
        output_features.mkdir(exist_ok=True)
        rows = [json.loads(line) for line in receipt.read_text().splitlines()]
        existing = {row['id']: row for line in target.read_text().splitlines()
                    if (row := json.loads(line))} if target.exists() else {}
        with target.open('a', buffering=1) as stream:
            for row in rows:
                original = feature_directory(receipt) / row['feature_file']
                output = output_features / row['feature_file']
                if digest(original) != row['feature_sha256']:
                    raise ValueError(f'changed original teacher feature: {original}')
                previous = existing.get(row['id'])
                if previous:
                    if (previous['encoder_feature_sha256'] != row['feature_sha256'] or previous['projector_sha256'] != projector_sha
                            or digest(output) != previous['feature_sha256']):
                        raise ValueError(f'projected feature resume provenance mismatch: {output}')
                else:
                    values = np.load(original, allow_pickle=False)
                    with torch.inference_mode():
                        projected = projector(torch.from_numpy(values)[None].to(torch.bfloat16))[0].float().numpy()
                    projected = projected.astype(np.float16)
                    if not np.isfinite(projected).all():
                        raise ValueError(f'nonfinite native projected feature: {row["id"]}')
                    temporary = output.with_suffix('.partial')
                    with temporary.open('wb') as handle:
                        np.save(handle, projected, allow_pickle=False)
                    temporary.replace(output)
                    stream.write(json.dumps({**row, 'encoder_feature_sha256': row['feature_sha256'],
                                             'projector_sha256': projector_sha, 'feature_sha256': digest(output)}) + '\n')
                completed += 1
                if completed % 20 == 0 or completed == total:
                    print(json.dumps({'done': completed, 'total': total, 'projector_sha256': projector_sha}), flush=True)


if __name__ == '__main__':
    main()
