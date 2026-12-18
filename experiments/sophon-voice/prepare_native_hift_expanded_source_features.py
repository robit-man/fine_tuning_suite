"""Capture authentic overlap-conditioned decoder targets across the admitted fit corpus."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import os

from audit_opening_breath import digest, read_pinned, write_json
from score_e2_word_progress import verify_manifest


def register(args):
    verify_manifest(args.source_fit / 'evidence.sha256')
    verify_manifest(args.pilot / 'evidence.sha256')
    source = Path((args.source_fit / 'source.path').read_text().strip())
    source_plan = source / 'registration.json'
    gain_file = source / 'targets/summary.json'
    source_data = read_pinned(source_plan, digest(source_plan))
    gains = read_pinned(gain_file, digest(gain_file))
    pilot = read_pinned(args.pilot / 'targets.json', digest(args.pilot / 'targets.json'))
    actual = read_pinned(args.pilot / 'result.json', digest(args.pilot / 'result.json'))
    if (gains['registration_sha256'] != digest(source_plan)
            or pilot['gain_targets_sha256'] != digest(gain_file)
            or actual['targets_sha256'] != digest(args.pilot / 'targets.json')):
        raise ValueError('The pilot and expanded corpus must share the original authentic source registration')
    targets = {row['id']: row for row in gains['rows']}
    pilot_rows = {row['id']: row for row in pilot['rows']}
    pilot_pcm = {row['id']: row['arms']['approved'] for row in actual['rows']}
    rows = [row for row in source_data['rows'] if row['partition'] == 'fit']
    held = {row['source_sha256'] for row in source_data['rows'] if row['partition'] != 'fit'}
    if (len({row['id'] for row in rows}) != len(rows)
            or any(row['source_sha256'] in held for row in rows)
            or not pilot_rows.keys() <= {row['id'] for row in rows}
            or pilot_rows.keys() != pilot_pcm.keys()):
        raise ValueError('Original fitting roster overlaps protected sources or loses pilot cases')
    previous = {}
    for row in rows:
        name = row['id']
        gain = targets[name]
        if any(row[key] != gain[key] for key in ('source_sha256', 'target_sha256', 'mode', 'partition')):
            raise ValueError(f'Authentic source target changed: {name}')
        if name in pilot_rows:
            item = pilot_rows[name]
            pcm = pilot_pcm[name]
            if (item['source_sha256'] != row['source_sha256']
                    or item['target_feature_sha256'] != gain['feature_sha256']
                    or item['overlap_approved_sha256'] != pcm['sha256']
                    or digest(Path(item['file'])) != item['sha256']
                    or digest(Path(pcm['file'])) != pcm['sha256']):
                raise ValueError(f'Original pilot feature/PCM changed: {name}')
            previous[name] = {**item, 'approved_pcm': pcm, 'exact_pilot_reuse': True}
    args.out.mkdir(mode=0o700, exist_ok=True)
    plan = {
        'scope': 'Expand actual approved native decoder feature distillation to every admitted fit source. '
                 'Use the two original overlap commit geometries and authentic gain-aware source direction. '
                 'Reuse exact existing pilot features/PCM; native rehearsals retain their original mel. '
                 'No protected source enters fitting, and emitted candidate qualification is separate.',
        'source_registration': str(source_plan), 'source_registration_sha256': digest(source_plan),
        'gain_targets': str(gain_file), 'gain_targets_sha256': digest(gain_file),
        'source_fit_evidence_sha256': digest(args.source_fit / 'evidence.sha256'),
        'pilot_evidence_sha256': digest(args.pilot / 'evidence.sha256'),
        'model': (args.source_fit / 'model.path').read_text().strip(),
        'model_audit_sha256': digest(args.source_fit / 'model-audit.json'),
        'centers_hz': pilot['centers_hz'], 'rows': rows, 'pilot_reuse': previous,
        'counts': dict(Counter(row['kind'] for row in rows)),
    }
    write_json(args.out / 'registration.json', plan)
    print({'cases': len(rows), 'reused': len(previous), 'new': len(rows) - len(previous),
           'same_voice': sum(row['mode'] == 'same-voice' for row in rows), 'cohorts': plan['counts']}, flush=True)


def capture(args):
    import torch
    from safetensors.torch import save_file
    from torchaudio.functional import melscale_fbanks

    from fit_native_e2_packet_phase_retention import core_for, make_item, render, save_audio
    from probe_native_e2_overlap_context import overlap_mels

    plan = read_pinned(args.out / 'registration.json', args.plan_sha256)
    verify_manifest(args.source_fit / 'evidence.sha256')
    verify_manifest(args.pilot / 'evidence.sha256')
    if (plan['source_fit_evidence_sha256'] != digest(args.source_fit / 'evidence.sha256')
            or plan['pilot_evidence_sha256'] != digest(args.pilot / 'evidence.sha256')
            or Path(plan['model']) != args.model or plan['model_audit_sha256'] != digest(args.audit)):
        raise ValueError('Pinned original native capture assets changed')
    read_pinned(Path(plan['source_registration']), plan['source_registration_sha256'])
    gains = read_pinned(Path(plan['gain_targets']), plan['gain_targets_sha256'])
    targets = {row['id']: row for row in gains['rows']}
    bank = melscale_fbanks(n_freqs=961, f_min=0., f_max=12000., n_mels=80, sample_rate=24000,
                          mel_scale='slaney', norm='slaney').T
    centers = bank.argmax(dim=1).float() * 12.5
    if centers.tolist() != plan['centers_hz']:
        raise ValueError('Native source mel frequencies changed from the completed fitting pilot')
    masks = {f'source-concordant-{cutoff}': (centers <= cutoff).reshape(1, 80, 1).cuda()
             for cutoff in (300, 600)}
    core, engine, speaker, phones, anchors = core_for(args)
    for directory in ('features', 'audio', 'records'):
        (args.out / directory).mkdir(exist_ok=True)
    write_json(args.out / 'ready.json', {'gpu': args.gpu, 'pid': os.getpid(), 'cases': len(plan['rows'])})
    results = []
    zero_verified = False
    with torch.no_grad():
        for row in plan['rows']:
            name = row['id']
            target = targets[name]
            if row['partition'] != 'fit':
                raise ValueError('Protected source entered fitting capture')
            record_path = args.out / 'records' / f'{name}.json'
            if name in plan['pilot_reuse']:
                record = plan['pilot_reuse'][name]
            elif record_path.exists():
                record = read_pinned(record_path, digest(record_path))
            else:
                item = make_item(row, target, core, engine, anchors, speaker, phones)
                original, audio = render(core, engine, item, False)
                seed = int(row['source_sha256'][:8], 16)
                if not zero_verified:
                    torch.manual_seed(seed)
                    zero = overlap_mels(engine, core, item['mu'], 16, 0)
                    if not torch.equal(zero, original):
                        raise ValueError('Native zero-preview solver no longer reproduces the baseline')
                    zero_verified = True
                if row['mode'] == 'same-voice':
                    gold = item['gold']
                    torch.manual_seed(seed)
                    short = overlap_mels(engine, core, item['mu'], 8, 8)
                    torch.manual_seed(seed)
                    shorter = overlap_mels(engine, core, item['mu'], 4, 12)
                    if any(value.shape != original.shape or not torch.isfinite(value).all()
                           for value in (gold, short, shorter, original)):
                        raise ValueError(f'Actual source feature clock changed: {name}')
                    a, b, authentic = short - original, shorter - original, gold - original
                    agreement = (a * authentic > 0.) & (b * authentic > 0.)
                    common = authentic.sign() * torch.minimum(torch.minimum(a.abs(), b.abs()), authentic.abs()) * agreement
                else:
                    gold, common = original, torch.zeros_like(original)
                output, statistics = {'approved': original.cpu().contiguous()}, {}
                for arm, mask in masks.items():
                    candidate = original + common * mask
                    before = (original - gold).square().mean()
                    after = (candidate - gold).square().mean()
                    if (after > before + 1e-7 or not torch.equal(candidate[:, ~mask.flatten()], original[:, ~mask.flatten()])):
                        raise ValueError(f'Source-concordant target changed protected feature channels: {name}')
                    output[arm] = candidate.cpu().contiguous()
                    statistics[arm] = {'selected_channels': int(mask.sum()),
                        'changed_elements': int((candidate != original).sum()), 'mel_mse_before': float(before),
                        'mel_mse_after': float(after), 'max_abs_change': float((candidate - original).abs().max())}
                path = args.out / 'features' / f'{name}.safetensors'
                save_file(output, str(path))
                pcm_path = args.out / 'audio' / f'{name}.wav'
                pin = save_audio(pcm_path, audio)
                record = {'id': name, 'mode': row['mode'], 'kind': row['kind'], 'source_sha256': row['source_sha256'],
                          'target_feature_sha256': target['feature_sha256'], 'overlap_approved_sha256': pin,
                          'file': str(path), 'sha256': digest(path), 'statistics': statistics,
                          'approved_pcm': {'file': str(pcm_path), 'sha256': pin, 'samples': audio.numel()},
                          'exact_pilot_reuse': False}
                write_json(record_path, record)
            if (record['id'] != name or record['source_sha256'] != row['source_sha256']
                    or record['target_feature_sha256'] != target['feature_sha256']
                    or digest(Path(record['file'])) != record['sha256']
                    or digest(Path(record['approved_pcm']['file'])) != record['approved_pcm']['sha256']):
                raise ValueError(f'Captured source feature or PCM pin changed: {name}')
            results.append(record)
            print(f'case {len(results)}/{len(plan["rows"])} {name}', flush=True)
    write_json(args.out / 'targets.json', {'scope': plan['scope'], 'registration_sha256': args.plan_sha256,
        'gain_targets_sha256': plan['gain_targets_sha256'], 'centers_hz': plan['centers_hz'],
        'counts': plan['counts'], 'cases': len(results), 'rows': results})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'capture'))
    for name in ('source-fit', 'pilot', 'out', 'model', 'audit', 'upstream', 'speaker-teacher', 'speaker-manifest', 'phones'):
        cli.add_argument('--' + name, type=Path, required=name in ('source-fit', 'pilot', 'out'))
    cli.add_argument('--plan-sha256')
    cli.add_argument('--gpu')
    cli.add_argument('--memory-mib', type=int)
    args = cli.parse_args()
    (register if args.mode == 'register' else capture)(args)
