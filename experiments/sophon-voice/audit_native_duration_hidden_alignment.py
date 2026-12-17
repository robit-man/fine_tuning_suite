"""Measure native source-hidden alignment as an acoustic teacher for retimed history."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from audit_native_duration_teacher_feedback import compare
from audit_opening_breath import digest, read_pinned, write_json
from fit_native_duration_readout import load_talker
from fit_talker_code_targets import warp_frames
from training_suite.training.sophon_voice.decoder_alignment import _load_adapter
from training_suite.training.sophon_voice.talker import refine_from_zero


@torch.no_grad()
def audit(args):
    torch.set_num_threads(args.threads)
    feedback = read_pinned(args.feedback, args.feedback_sha256)
    cursor = read_pinned(args.cursor, feedback['cursor_sha256'])
    source = read_pinned(args.capture/'summary.json', feedback['capture_sha256'])
    if len(feedback['rows']) != feedback['registered']:
        raise ValueError('All original admitted feedback must be present')
    model, spec, source_audit = load_talker(args, cursor)
    device = torch.device('cpu')
    adapter = _load_adapter(args.upstream, args.model/'e2/config.json', args.model/'e2/model.safetensors', source_audit, device)
    sources = {row['id']: row for row in source['rows']}
    results = []
    for index, item in enumerate(feedback['rows'], 1):
        row = sources[item['id']]
        if row['partition'] != 'fit':
            raise ValueError('Hidden alignment uses original fitting membership only')
        take = row['grades'][item['grade']]
        feature = args.feedback.parent/item['feature']
        if digest(feature) != item['feature_sha256'] or take['frame_sha256'] != item['target_sha256']:
            raise ValueError('Actual native target or feedback changed')
        sample = load_file(feature)
        target = sample['target_frames']
        labels = sample['target_codes']
        scale = sample['scale']
        positions = take['plan']['frame_map']
        if len(positions) != len(target):
            raise ValueError('Original retimed frame map changed')
        original_hidden = warp_frames(sample['source_history_hidden'][:-1].float(), positions, len(target))
        raw = model.out(original_hidden).float()*model.sd + model.mu
        aligned = refine_from_zero(model.fm, original_hidden, raw, steps=spec.FNSTEP)
        routes = {
            'retimed_history': sample['native_frames'],
            'source_hidden_warp': aligned,
            'source_predicted_warp': warp_frames(sample['source_predicted_frames'], positions, len(target)),
            'source_emitted_warp': warp_frames(sample['source_emitted_frames'], positions, len(target)),
        }
        scores = {name: compare(adapter, value, target, labels, scale) for name, value in routes.items()}
        results.append({'id': item['id'], 'style': item['style'], 'grade': item['grade'],
                        'feature_sha256': item['feature_sha256'], 'target_sha256': item['target_sha256'],
                        'source_hidden_target_mae': float(F.l1_loss(original_hidden, sample['hidden'][:-1])),
                        'scores': scores})
        print(f'case {index}/{len(feedback["rows"])} {item["id"]} {item["grade"]} '
              + ' '.join(f'{name}={value["prediction_code_exact"]}/{value["codes"]}' for name,value in scores.items()), flush=True)
    totals = {name: {'codes': sum(row['scores'][name]['codes'] for row in results),
                     'exact': sum(row['scores'][name]['prediction_code_exact'] for row in results),
                     'mean_latent_mae': mean(row['scores'][name]['normalized_latent_mae'] for row in results),
                     'mean_detail_mse': mean(row['scores'][name]['native_detail_mse'] for row in results)}
              for name in results[0]['scores']}
    report = {'scope': 'Actual original frozen native Talker CPU FP32 hidden-state readout and native E2 adapter. Retimed teacher history compared with fitted-source hidden and latent interpolation at the exact original registered frame map. These supervised component trajectories are diagnostic only; no free native generation or timing qualification.',
              'feedback_sha256': args.feedback_sha256, 'audit_sha256': args.audit_sha256,
              'registered': len(results), 'totals': totals, 'rows': results}
    write_json(args.out/'alignment.json', report)
    print(totals, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('feedback','capture','cursor','audit','model','upstream','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    for name in ('feedback-sha256','audit-sha256'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--threads', type=int, default=2)
    audit(parser.parse_args())
