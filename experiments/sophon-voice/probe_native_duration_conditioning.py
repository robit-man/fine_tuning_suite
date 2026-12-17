"""Distinguish native inverse reconstruction errors from the duration edit itself."""
from argparse import ArgumentParser
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_native_duration_code_targets import atomic_json, render
from fit_talker_code_targets import fit, native_windows, warp_frames
from probe_committed_native_codes import components, decode
from training_suite.training.sophon_voice.analysis_encoder import native_scale
from training_suite.training.sophon_voice.latent_targets import _wav


def copy_take(source, output, take):
    path = source / take['file']
    if digest(path) != take['sha256']:
        raise ValueError('Original duration PCM changed')
    destination = output / take['file']
    if not destination.exists():
        os.link(path, destination)
    if 'frame_file' in take:
        feature = source / take['frame_file']
        if digest(feature) != take['frame_sha256']:
            raise ValueError('Original inverse target frames changed')
        destination = output / take['frame_file']
        if not destination.exists():
            os.link(feature, destination)
    return {**take}


def capture(args):
    previous = read_pinned(args.previous / 'summary.json', args.previous_sha256)
    registration = read_pinned(args.registration, args.registration_sha256)
    audit = read_pinned(args.audit, args.audit_sha256)
    if (previous['registration_sha256'] != args.registration_sha256
            or previous['selected_audit_sha256'] != args.audit_sha256
            or previous['selected_e2_sha256'] != audit['assets']['e2/model.safetensors']['sha256']):
        raise ValueError('Duration diagnostic must use the exact previous renderer and sources')
    if {r['id'] for r in previous['rows']} != set(registration['pilot_ids']):
        raise ValueError('The full native duration pilot must be retained')
    first = previous['rows'][0]
    identity = read_pinned(Path(first['native_wav']).parent / 'source.json', first['native_source_sha256'])
    engine, core = load_audited_engine(args, {**identity, 'audit_sha256': args.audit_sha256})
    _, scale = native_scale(args.model / 'talker220/model.safetensors', audit)
    scale = scale.cuda()
    args.out.mkdir(mode=0o700)
    (args.out / 'audio').mkdir(mode=0o700)
    (args.out / 'features').mkdir(mode=0o700)
    write_json(args.out / 'ready.json', {'pid': os.getpid(), 'gpu': args.gpu, 'memory_mib': args.memory_mib})
    rows = []
    for row in previous['rows']:
        source = Path(row['native_latent'])
        meta = read_pinned(Path(row['native_wav']).with_suffix('.json'), row['native_meta_sha256'])
        if digest(source) != row['native_latent_sha256']:
            raise ValueError('Original source frames changed')
        frames = load_file(source, device='cuda')['frames'].float()
        seed = int(row['native_latent_sha256'][:8], 16)
        baseline = copy_take(args.previous, args.out, row['baseline'])
        torch.manual_seed(seed)
        # Keep decoder graph buffers writable when native replay later uses
        # no_grad. Inference-mode allocation would prohibit those updates.
        with torch.no_grad():
            codes, conditioning, detail = components(engine, core, frames, meta['native_adapter_plans'])
            original = decode(engine, core, 'en', conditioning)
        # Verify that entering at the decoder conditioning boundary itself
        # reproduces the original native PCM before changing any timing.
        replay_file = args.out / 'audio' / f'{row["id"]}-conditioning-control.wav'
        _wav(replay_file, original)
        if digest(replay_file) != baseline['sha256']:
            raise ValueError(f'Conditioning boundary control changed the original waveform: {row["id"]}')
        record = {**row, 'baseline': baseline, 'grades': {}, 'conditioning_control_sha256': digest(replay_file)}
        for grade, take in row['grades'].items():
            if take['status'] != 'captured':
                record['grades'][grade] = copy_take(args.previous, args.out, take) if take['status'] == 'unrepresentable' else take
                continue
            record['grades'][f'{grade}-prior'] = {**copy_take(args.previous, args.out, take), 'route': 'native-prior'}
            plan = take['plan']
            mapping = torch.tensor(plan['code_map'], device='cuda', dtype=torch.long)
            slots = (2 * mapping[:, None] + torch.arange(2, device='cuda')[None, :]).flatten()
            labels = codes[mapping].clone()
            residual = detail[0].T.contiguous()[slots].clone()
            latent_path = args.previous / take['frame_file']
            if digest(latent_path) != take['frame_sha256']:
                raise ValueError('Previous inverse frames changed')
            prior = load_file(latent_path, device='cuda')
            if not torch.equal(prior['target_codes'], labels) or not torch.equal(prior['target_residual'], residual):
                raise ValueError('Original retiming supervision changed')
            # This direct conditioning intervention is an explanatory control.
            # It is never admitted as a trainable native frame target.
            torch.manual_seed(seed)
            with torch.no_grad():
                ideal = decode(engine, core, 'en', conditioning[:, :, slots].contiguous())
            ideal_file = args.out / 'audio' / f'{row["id"]}-{grade}-direct.wav'
            _wav(ideal_file, ideal)
            if len(ideal) != plan['target_codes'] * 960 * 2:
                raise ValueError('Direct diagnostic changed the registered target duration')
            record['grades'][f'{grade}-direct'] = {
                'plan': plan, 'status': 'captured', 'route': 'direct-conditioning-diagnostic',
                'file': str(ideal_file.relative_to(args.out)), 'sha256': digest(ideal_file), 'samples': len(ideal) // 2,
                'exact_codes': len(labels), 'target_codes': len(labels), 'residual_mse': 0.,
            }
            anchor = warp_frames(frames, plan['frame_map'], plan['target_frames'])
            # Keep the original bounded inverse and exact code priority. The
            # predeclared refinement gives the source residual more weight.
            fitted = fit(core.m2, anchor, scale, labels, residual, 128, .025, 12., code_margin=.20, initial=prior['frames'])
            geometry = list(native_windows(len(fitted), core.m2.ad.la))
            with torch.no_grad():
                actual, _, observed = components(engine, core, fitted, geometry)
                exact = int((actual == labels).sum())
                error = float(torch.nn.functional.mse_loss(observed[0].T, residual))
            pcm, batches = render(engine, core, fitted, geometry, seed)
            file = args.out / 'audio' / f'{row["id"]}-{grade}-refined.wav'
            _wav(file, pcm)
            feature = args.out / 'features' / f'{row["id"]}-{grade}-refined.safetensors'
            save_file({**{key: value.cpu().contiguous() for key, value in prior.items() if key != 'frames'},
                       'frames': fitted.detach().cpu().contiguous()}, str(feature))
            record['grades'][f'{grade}-refined'] = {
                'plan': plan, 'status': 'captured', 'route': 'native-refined', 'file': str(file.relative_to(args.out)),
                'sha256': digest(file), 'samples': len(pcm) // 2, 'frame_file': str(feature.relative_to(args.out)),
                'frame_sha256': digest(feature), 'exact_codes': exact, 'target_codes': len(labels),
                'residual_mse': error, 'adapter_plans': geometry, 'decoder_batches': batches,
            }
            print(f'probe {row["id"]} {grade}: prior residual MSE {take["residual_mse"]:.6f}; refined {error:.6f}; exact native codes {exact}/{len(labels)}', flush=True)
        rows.append(record)
        atomic_json(args.out / 'summary.json', {
            'scope': 'Matched diagnostic of exact original conditioning, direct retimed conditioning and native inverse refinement. Direct conditioning is explanatory only and cannot qualify for training.',
            'diagnostic': True, 'registration_sha256': args.registration_sha256,
            'previous_sha256': args.previous_sha256, 'selected_audit_sha256': args.audit_sha256,
            'selected_e2_sha256': previous['selected_e2_sha256'], 'rows': rows,
        })


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('previous', 'registration', 'out', 'audit', 'model', 'upstream'):
        parser.add_argument('--' + name, required=True, type=Path)
    for name in ('previous-sha256', 'registration-sha256', 'audit-sha256', 'gpu'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--memory-mib', required=True, type=int)
    capture(parser.parse_args())
