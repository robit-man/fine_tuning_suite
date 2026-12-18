"""Decompose emitted waveform fitting errors by phase, voicing and frequency."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from safetensors.torch import load_file

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.native_packet_phase_loss import packet_phase_vector
from training_suite.training.sophon_voice.native_texture_loss import periodic_correlation, spectral_texture


def texture_errors(observed, data):
    difference = observed - data['reference_texture']
    # Each analysis resolution measures seven relative energy bands and two
    # spectral flatness values. Preserve the two flatness regions separately.
    channels = {'low': (0, 1), 'speech': (2, 3, 4), 'high': (5, 6),
                'speech_flatness': (7,), 'high_flatness': (8,)}
    regions = {'voiced': data['voiced_mask'],
               'unvoiced': data['texture_mask'] & ~data['voiced_mask']}
    result = {}
    for region, mask in regions.items():
        if not mask.any():
            continue
        for label, indices in channels.items():
            selected = [9 * resolution + channel for resolution in range(3) for channel in indices]
            residual = difference[selected][:, mask]
            result[f'{region}_{label}_absolute_db'] = float(residual.abs().mean())
            result[f'{region}_{label}_signed_db'] = float(residual.mean())
    return result


def measure(member, data, bands, original):
    if digest(Path(member['file'])) != member['sha256']:
        raise ValueError('Actual emitted waveform changed')
    if original:
        texture = data['original_texture']
        periodicity = data['original_periodicity']
        phase = data['original_phase']
    else:
        audio = torch.from_numpy(pcm16(Path(member['file']), member['sha256']).copy()).float()
        if audio.numel() != member['samples']:
            raise ValueError('Actual emitted waveform changed sample clock')
        texture = spectral_texture(audio)
        periodicity = periodic_correlation(audio, data['original_pitch'])
        vectors = [packet_phase_vector(audio, tuple(band)) for band in bands]
        if any(value is None and data['phase_mask'][index] for index, value in enumerate(vectors)):
            raise ValueError('A supported original phase measurement disappeared')
        phase = torch.stack([value if value is not None else torch.zeros(2) for value in vectors])
    result = texture_errors(texture, data)
    voiced = data['voiced_mask']
    if voiced.any():
        residual = periodicity[voiced] - data['reference_periodicity'][voiced]
        result['periodicity_mse'] = float(residual.square().mean())
        result['periodicity_signed'] = float(residual.mean())
    phase_residual = phase - data['reference_phase']
    return {'sha256': member['sha256'], 'texture': result,
            'phase_residual': [value.tolist() if supported else None
                               for value, supported in zip(phase_residual, data['phase_mask'], strict=True)]}


def summarize(records, groups, bands):
    cohorts = defaultdict(list)
    for record in records:
        cohorts[record['kind']].append(record)
    summary = {}
    for kind, items in cohorts.items():
        summary[kind] = {}
        for arm in items[0]['arms']:
            rows = [item['arms'][arm] for item in items]
            metrics = defaultdict(list)
            for row in rows:
                for name, value in row['texture'].items():
                    metrics[name].append(value)
            measured = {'cases': len(rows), 'texture': {name: {'cases': len(values), 'mean': mean(values)}
                                                     for name, values in metrics.items()}, 'phase': {}}
            for index, band in enumerate(bands):
                pairs = [row['phase_residual'][index] for row in rows if row['phase_residual'][index] is not None]
                if not pairs:
                    continue
                vector = np.mean(pairs, axis=0)
                phase = {'cases': len(pairs), 'mean_vector_db': vector.tolist(),
                         'coherent_amplitude_db': float(2 * np.linalg.norm(vector))}
                original = groups[kind]['coherent_phase'].get(str(index))
                if original:
                    direction = np.array(original['mean_residual'])
                    norm = np.linalg.norm(direction)
                    if norm > 0:
                        unit = direction / norm
                        along = float(vector @ unit)
                        phase['remaining_original_phase_ratio'] = along / norm
                        phase['orthogonal_amplitude_db'] = float(2 * np.linalg.norm(vector - along * unit))
                measured['phase'][f'{band[0]}-{band[1]}'] = phase
            summary[kind][arm] = measured
    return summary


def run(args):
    verify_manifest(args.root / 'render-evidence.sha256')
    verify_manifest(args.texture / 'evidence.sha256')
    plan = read_pinned(args.root / 'registration.json', digest(args.root / 'registration.json'))
    capture = read_pinned(args.root / 'capture.json', digest(args.root / 'capture.json'))
    supervision = read_pinned(args.texture / 'targets.json', digest(args.texture / 'targets.json'))
    rows = {row['id']: row for row in plan['rows']}
    targets = {row['id']: row for row in supervision['rows']}
    if (any(row['partition'] != 'fit' for row in rows.values())
            or capture['registration_sha256'] != digest(args.root / 'registration.json')
            or set(rows) != {row['id'] for row in capture['rows']}
            or capture['original_pcm_exact'] != len(rows) or not set(rows) <= set(targets)):
        raise ValueError('A complete original fitting-only PCM capture is required')
    identity = {'render_evidence_sha256': digest(args.root / 'render-evidence.sha256'),
                'texture_evidence_sha256': digest(args.texture / 'evidence.sha256'),
                'metric_sha256': digest(Path(__file__))}
    journal = args.out / 'cases'
    journal.mkdir(parents=True, exist_ok=True)
    results = []
    torch.set_num_threads(args.threads)
    with torch.no_grad():
        for take in capture['rows']:
            name = take['id']
            target = targets[name]
            members = {'approved': take['approved'], **take['arms']}
            path = journal / f'{name}.json'
            if target['approved_sha256'] != members['approved']['sha256']:
                raise ValueError('Matched waveform target describes a different baseline')
            if path.exists():
                record = read_pinned(path, digest(path))
                if (record['identity'] != identity or record['arms'].keys() != members.keys()
                        or any(record['arms'][arm]['sha256'] != member['sha256']
                               or digest(Path(member['file'])) != member['sha256'] for arm, member in members.items())):
                    raise ValueError('Prior waveform objective measurement changed')
            else:
                feature = Path(target['feature_file'])
                if digest(feature) != target['feature_sha256']:
                    raise ValueError('Measured authentic source feature changed')
                data = load_file(str(feature), device='cpu')
                record = {'identity': identity, 'id': name, 'kind': rows[name]['kind'],
                          'arms': {arm: measure(member, data, supervision['bands'], arm == 'approved')
                                   for arm, member in members.items()}}
                temporary = path.with_suffix('.tmp')
                if temporary.exists():
                    temporary.unlink()
                write_json(temporary, record)
                temporary.replace(path)
            results.append(record)
            print(f'case {len(results)}/{len(rows)} {name}', flush=True)
    write_json(args.out / 'objective-audit.json', {
        'scope': 'Fitting-only actual waveform objective decomposition. Quantifies learned phase suppression and rotation, '
                 'and relative spectral shape by jointly supported voicing and band. Independent ASR, speaker, phase, '
                 'HNR, held and listener gates are separate.', **identity,
        'summary': summarize(results, supervision['groups'], supervision['bands']), 'rows': results})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('root', 'texture', 'out'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--threads', type=int, default=2)
    run(cli.parse_args())
