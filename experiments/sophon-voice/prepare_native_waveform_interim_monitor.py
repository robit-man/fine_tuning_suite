"""Freeze a real in-flight native waveform checkpoint for a fixed fitting monitor."""

from argparse import ArgumentParser
from pathlib import Path
import shutil

import torch
from safetensors.torch import save_file

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_hift_context_correction import collate, read_examples
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.native_hift_context import NativeHiFTContextCorrection


def run(args):
    plan = read_pinned(args.fit / 'registration.json', digest(args.fit / 'registration.json'))
    monitor = read_pinned(args.monitor / 'registration.json', digest(args.monitor / 'registration.json'))
    verify_manifest(args.monitor / 'render-evidence.sha256')
    feature_fit = Path(plan['initial_feature_fit'])
    verify_manifest(feature_fit / 'evidence.sha256')
    if digest(feature_fit / 'evidence.sha256') != plan['initial_feature_evidence_sha256']:
        raise ValueError('Original feature supervision changed')
    feature_plan = read_pinned(feature_fit / 'registration.json', digest(feature_fit / 'registration.json'))
    ids = {row['id'] for row in monitor['rows']}
    rows = [row for row in plan['rows'] if row['id'] in ids]
    if len(rows) != len(ids) or not rows or any(row['partition'] != 'fit' for row in rows):
        raise ValueError('Fixed monitor must be wholly inside the original fitting roster')
    args.out.mkdir(parents=True, exist_ok=True)
    snapshot = args.out / 'snapshot.pt'
    # The trainer publishes its optimizer via atomic replacement. Copy the
    # opened file once, and bind the exact bytes read from that inode.
    with (args.fit / 'optimizer.pt').open('rb') as source, snapshot.open('xb') as target:
        shutil.copyfileobj(source, target)
    saved = torch.load(snapshot, map_location='cpu', weights_only=True)
    completed = len(saved['history'])
    if (saved['plan_sha256'] != digest(args.fit / 'registration.json') or completed < args.after_groups
            or completed > len(plan['groups'])):
        raise ValueError('Snapshot did not meet the prospectively fixed monitor clock')
    model = NativeHiFTContextCorrection(**plan['model']).eval()
    model.load_state_dict(saved['model'], strict=True)
    subset = {**feature_plan, 'rows': [row for row in feature_plan['rows'] if row['id'] in ids]}
    torch.set_num_threads(2)
    metrics = []
    with torch.no_grad():
        for item in read_examples(subset):
            x, target, weight = collate([item], 1)
            weight = weight / item['weight']
            prediction = model(x)[:, :target.shape[1]]
            metrics.append({'id': item['id'], 'kind': item['kind'], 'mode': item['mode'],
                'baseline_target_mse': float((target.square().mean(1) * weight).sum()),
                'predicted_target_mse': float(((prediction - target).square().mean(1) * weight).sum()),
                'correction_mse': float((prediction.square().mean(1) * weight).sum())})
    scope = ('Actual in-flight native multiobjective waveform weights AFTER the recorded optimizer group. '
             'The previously fixed 76-case fitting-only monitor is used to assess early acoustic and word retention. '
             'It is neither a full-corpus qualification nor protected held evidence.')
    registration = {**plan, 'scope': scope, 'rows': rows, 'strengths': {'balanced-interim': 1.},
                    'actual_optimizer_registration_sha256': saved['plan_sha256'],
                    'actual_optimizer_groups': completed, 'planned_optimizer_groups': len(plan['groups']),
                    'planned_fitting_cases': len(plan['rows']), 'snapshot_sha256': digest(snapshot),
                    'fixed_monitor_registration_sha256': digest(args.monitor / 'registration.json')}
    write_json(args.out / 'registration.json', registration)
    weights = args.out / 'context-correction.safetensors'
    save_file({key: value.detach().contiguous() for key, value in model.state_dict().items()}, str(weights))
    write_json(args.out / 'fit.json', {'scope': scope, 'registration_sha256': digest(args.out / 'registration.json'),
        'checkpoint_sha256': digest(weights), 'training_cases': len(rows), 'monitor_cases': len(rows),
        'planned_fitting_cases': len(plan['rows']), 'actual_source_exposures': sum(len(row['rows']) for row in saved['history']),
        'actual_optimizer_groups': completed, 'geometry': plan['geometry'], 'model': plan['model'],
        'strengths': registration['strengths'], 'rows': metrics})
    pins = [args.out / 'registration.json', args.out / 'fit.json', weights, snapshot, args.fit / 'registration.json',
            args.monitor / 'registration.json', feature_fit / 'evidence.sha256', Path(__file__)]
    (args.out / 'evidence.sha256').write_text(''.join(f'{digest(path)}  {path}\n' for path in pins))
    print({'actual_groups': completed, 'fixed_monitor_cases': len(rows), 'full_fitting_cases': len(plan['rows'])})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('fit', 'monitor', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--after-groups', type=int, required=True)
    run(parser.parse_args())
