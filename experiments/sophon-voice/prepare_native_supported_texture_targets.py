"""Audit authentic source recording bandwidth and prepare supported texture targets."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from scipy.signal import welch
from safetensors.torch import load_file, save_file
import torch

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from prepare_native_waveform_texture_targets import matched_clock
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.native_supported_texture import partitioned_texture


def bandwidth(audio):
    """Find a sharp persistent spectral cutoff above the measured noise floor."""
    size = min(len(audio), 2048)
    if size < 512:
        return 12001, []
    frequency, power = welch(audio, 24000, nperseg=size, noverlap=size // 2)
    total = max(float(power.sum()), 1e-20)
    edges = np.arange(2000, 12001, 500)
    levels = np.asarray([10. * np.log10(max(float(power[(frequency >= low) & (frequency < high)].sum()) / total, 1e-12))
                         for low, high in zip(edges[:-1], edges[1:], strict=True)])
    # A genuine hard cutoff has a contiguous upper stopband at the noise
    # floor and an abrupt drop from supported speech frequencies below it.
    # Natural low high-band energy alone does not meet this condition.
    for i in range(4, len(levels) - 1):
        lower = float(levels[i - 4:i].max())
        upper = float(levels[i:].max())
        if upper <= -65. and lower >= -55. and lower - upper >= 18.:
            return int(edges[i]), levels.tolist()
    return 12001, levels.tolist()


def run(args):
    base = args.texture
    verify_manifest(base / 'evidence.sha256')
    plan = read_pinned(base / 'registration.json', digest(base / 'registration.json'))
    original = read_pinned(base / 'targets.json', digest(base / 'targets.json'))
    rows = {row['id']: row for row in original['rows']}
    if original['registration_sha256'] != digest(base / 'registration.json') or set(rows) != {row['id'] for row in plan['rows']}:
        raise ValueError('Original authentic fitting target roster changed')
    args.out.mkdir(parents=True, exist_ok=True)
    features = args.out / 'features'
    features.mkdir(exist_ok=True)
    records = args.out / 'records'
    records.mkdir(exist_ok=True)
    identity = {'texture_evidence_sha256': digest(base / 'evidence.sha256'),
                'metric_sha256': digest(Path(__file__))}
    result = []
    torch.set_num_threads(args.threads)
    for row in plan['rows']:
        name = row['id']
        target = rows[name]
        approved = row['approved_pcm']
        if row['partition'] != 'fit' or approved['sha256'] != target['approved_sha256']:
            raise ValueError('Protected or mismatched source entered bandwidth supervision')
        path = records / f'{name}.json'
        if path.exists():
            record = read_pinned(path, digest(path))
            if record['identity'] != identity or record['source_sha256'] != target['reference_sha256']:
                raise ValueError('Previously prepared bandwidth target changed')
            if record.get('feature_file') and digest(Path(record['feature_file'])) != record['feature_sha256']:
                raise ValueError('Previously prepared supported texture changed')
        else:
            directed = row['mode'] == 'same-voice'
            source = Path(row['source'] if directed else approved['file'])
            source_pin = row['source_sha256'] if directed else approved['sha256']
            actual = pcm16(source, source_pin)
            cutoff, levels = bandwidth(actual) if directed else (12001, [])
            record = {'identity': identity, 'id': name, 'kind': row['kind'], 'style': row.get('style'),
                      'source_sha256': source_pin, 'approved_sha256': approved['sha256'], 'cutoff_hz': cutoff,
                      'relative_500hz_levels_db_from_2000hz': levels}
            if cutoff < 12001:
                source_wave = matched_clock(torch.from_numpy(actual.copy()).float(), approved['samples'])
                stock = torch.from_numpy(pcm16(Path(approved['file']), approved['sha256']).copy()).float()
                feature_path = Path(target['feature_file'])
                if digest(feature_path) != target['feature_sha256']:
                    raise ValueError('Original measured waveform texture changed')
                data = load_file(str(feature_path), device='cpu')
                with torch.no_grad():
                    reference, _, supported, unsupported = partitioned_texture(source_wave, cutoff)
                    _, stock_high, stock_supported, stock_unsupported = partitioned_texture(stock, cutoff)
                if (not torch.equal(supported, stock_supported) or not torch.equal(unsupported, stock_unsupported)
                        or reference.shape != data['reference_texture'].shape):
                    raise ValueError('Supported source texture changed native sample clock')
                feature = features / f'{name}.safetensors'
                save_file({'supported_reference': reference.contiguous(), 'unsupported_original': stock_high.contiguous(),
                           'supported_mask': supported, 'unsupported_mask': unsupported}, str(feature))
                record.update(feature_file=str(feature), feature_sha256=digest(feature))
            temporary = path.with_suffix('.tmp')
            if temporary.exists():
                temporary.unlink()
            write_json(temporary, record)
            temporary.replace(path)
        result.append(record)
        print(f'case {len(result)}/{len(plan["rows"])} {name} cutoff={record["cutoff_hz"]}', flush=True)
    groups = defaultdict(list)
    for record in result:
        groups[record['kind']].append(record)
    summary = {kind: {'cases': len(group), 'limited': sum(row['cutoff_hz'] < 12001 for row in group),
                      'cutoffs': dict(Counter(row['cutoff_hz'] for row in group)),
                      'median_cutoff_hz': median(row['cutoff_hz'] for row in group)} for kind, group in groups.items()}
    write_json(args.out / 'targets.json', {'scope': 'Fitting-only actual source spectral support; learn from observable frequencies '
        'and anchor the unrecorded complementary spectrum to exact original native waveform. Original independent qualification gates unchanged.',
        **identity, 'groups': summary, 'rows': result})
    print(summary, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--texture', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--threads', type=int, default=2)
    run(cli.parse_args())
