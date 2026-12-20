"""Build fitting-only band harmonicity targets and score an actual interim PCM capture."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.native_band_harmonicity import BANDS, band_harmonicity


def samples(path, pin, count):
    audio = torch.from_numpy(pcm16(Path(path), pin).copy()).float()
    return torch.nn.functional.pad(audio, (0, max(0, count - audio.numel())))[:count]


def metrics(correlation, reference, mask):
    rows = []
    for observed, target, active in zip(correlation, reference, mask, strict=True):
        residual = observed[active] - target[active]
        rows.append({'frames': int(active.sum()), 'signed_sum': float(residual.sum()),
                     'squared_sum': float(residual.square().sum())})
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['kind']].append(row)
    summary = {}
    for kind, group in groups.items():
        arms = defaultdict(list)
        for row in group:
            for arm, bands in row['arms'].items():
                arms[arm].append(bands)
        summary[kind] = {}
        for arm, cases in arms.items():
            bands = []
            for band, members in zip(BANDS, zip(*cases, strict=True), strict=True):
                frames = sum(member['frames'] for member in members)
                bands.append({'band_hz': band, 'cases': sum(member['frames'] > 0 for member in members),
                              'frames': frames,
                              'signed_error': sum(member['signed_sum'] for member in members) / frames if frames else None,
                              'mse': sum(member['squared_sum'] for member in members) / frames if frames else None})
            summary[kind][arm] = bands
    return summary


def run(args):
    for root in (args.texture, args.bandwidth):
        verify_manifest(root / 'evidence.sha256')
    verify_manifest(args.interim / 'render-evidence.sha256')
    registration = read_pinned(args.texture / 'registration.json', digest(args.texture / 'registration.json'))
    texture = read_pinned(args.texture / 'targets.json', digest(args.texture / 'targets.json'))
    bandwidth = read_pinned(args.bandwidth / 'targets.json', digest(args.bandwidth / 'targets.json'))
    capture = read_pinned(args.interim / 'capture.json', digest(args.interim / 'capture.json'))
    interim_registration = read_pinned(args.interim / 'registration.json', digest(args.interim / 'registration.json'))
    roster = {row['id']: row for row in registration['rows']}
    targets = {row['id']: row for row in texture['rows']}
    support = {row['id']: row for row in bandwidth['rows']}
    interim = {row['id']: row for row in capture['rows']}
    if (set(roster) != set(targets) or set(roster) != set(support) or
            not set(interim) <= set(roster) or
            set(interim) != {row['id'] for row in interim_registration['rows']} or
            capture['original_pcm_exact'] != len(interim) or
            capture['registration_sha256'] != digest(args.interim / 'registration.json') or
            bandwidth['texture_evidence_sha256'] != digest(args.texture / 'evidence.sha256')):
        raise ValueError('Matched original source, interim or bandwidth roster changed')
    identity = {'texture_evidence_sha256': digest(args.texture / 'evidence.sha256'),
                'bandwidth_evidence_sha256': digest(args.bandwidth / 'evidence.sha256'),
                'interim_render_evidence_sha256': digest(args.interim / 'render-evidence.sha256'),
                'metric_sha256': digest(Path(__file__))}
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ('targets', 'records'):
        (args.out / name).mkdir(exist_ok=True)
    torch.set_num_threads(args.threads)
    results = []
    # Complete the fixed interim panel first so actual measurements can be
    # reviewed while the remaining fitting-only source targets are prepared.
    order = [*interim, *(name for name in roster if name not in interim)]
    with torch.no_grad():
        for name in order:
            row, target, supported = roster[name], targets[name], support[name]
            approved = row['approved_pcm']
            if (row['partition'] != 'fit' or approved['sha256'] != target['approved_sha256'] or
                    approved['sha256'] != supported['approved_sha256'] or
                    target['reference_sha256'] != supported['source_sha256']):
                raise ValueError('A fitting source or original native waveform changed')
            record_path = args.out / 'records' / f'{name}.json'
            if record_path.exists():
                record = read_pinned(record_path, digest(record_path))
                if record['identity'] != identity or digest(Path(record['feature_file'])) != record['feature_sha256']:
                    raise ValueError('Completed band harmonicity evidence changed')
            else:
                feature_path = Path(target['feature_file'])
                if digest(feature_path) != target['feature_sha256']:
                    raise ValueError('Original matched stable voiced clock changed')
                data = load_file(str(feature_path), device='cpu')
                source_path = row['source'] if row['mode'] == 'same-voice' else approved['file']
                original = samples(approved['file'], approved['sha256'], approved['samples'])
                reference = samples(source_path, target['reference_sha256'], approved['samples'])
                cutoff = supported['cutoff_hz']
                original_corr, original_active = band_harmonicity(original, data['original_pitch'], cutoff)
                ref_corr, ref_active = band_harmonicity(reference, data['reference_pitch'], cutoff)
                mask = original_active & ref_active & data['voiced_mask'][None, :]
                arms = {'approved': metrics(original_corr, ref_corr, mask)}
                members = {'approved': approved['sha256'], 'reference': target['reference_sha256']}
                if name in interim:
                    replay = interim[name]
                    if replay['approved'] != approved:
                        raise ValueError('Interim original PCM differs from the fitting source')
                    for arm, emitted in replay['arms'].items():
                        if emitted['samples'] != approved['samples'] or not emitted['original_pitch_exact']:
                            raise ValueError('Interim native pitch or sample clock changed')
                        audio = samples(emitted['file'], emitted['sha256'], emitted['samples'])
                        observed, _ = band_harmonicity(audio, data['original_pitch'], cutoff)
                        arms[arm] = metrics(observed, ref_corr, mask)
                        members[arm] = emitted['sha256']
                feature = args.out / 'targets' / f'{name}.safetensors'
                save_file({'original_band_correlation': original_corr.contiguous(),
                           'reference_band_correlation': ref_corr.contiguous(),
                           'band_voiced_mask': mask.contiguous()}, str(feature))
                record = {'identity': identity, 'id': name, 'kind': row['kind'],
                          'cutoff_hz': cutoff, 'members': members, 'arms': arms,
                          'feature_file': str(feature), 'feature_sha256': digest(feature)}
                temporary = record_path.with_suffix('.tmp')
                write_json(temporary, record)
                temporary.replace(record_path)
            results.append(record)
            print(f'case {len(results)}/{len(roster)} {name}', flush=True)
            if len(results) == len(interim):
                write_json(args.out / 'interim-summary.json',
                           {'scope': 'Actual fixed interim fitting-only PCM, original versus candidate band-wise '
                                     'pitch-period correlation error against the same authentic source. '
                                     'Only jointly active stable voiced regions within measured source bandwidth.',
                            **identity, 'cases': len(interim), 'summary': summarize(results)})
    write_json(args.out / 'targets.json',
               {'scope': 'Fitting-only band-resolved periodicity on original and authentic supported PCM. '
                         'Preserve separate native rehearsal targets, no protected input.',
                **identity, 'bands': BANDS, 'rows': results,
                'summary': summarize([{**row, 'arms': {'approved': row['arms']['approved']}} for row in results])})
    pins = [args.out / 'targets.json', args.out / 'interim-summary.json', Path(__file__)]
    (args.out / 'evidence.sha256').write_text(''.join(f'{digest(path)}  {path}\n' for path in pins))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('texture', 'bandwidth', 'interim', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    run(parser.parse_args())
