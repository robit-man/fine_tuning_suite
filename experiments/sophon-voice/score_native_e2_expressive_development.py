"""Score actual publisher-directed changes on a fixed native E2 development panel."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_voiced_grain import inventory, window
from score_e2_word_progress import verify_manifest
from score_native_audibility import measures
from score_native_e2_level_calibration import profile


AXES = (
    'duration_s', 'speech_frame_p75_dbfs', 'voiced_fraction',
    'median_pitch_st', 'pitch_range_st', 'median_hnr_db',
)


def load(path):
    return read_pinned(path, digest(path))


def inspect(take):
    file = Path(take['file'])
    signal = pcm16(file, take['sha256'])
    if len(signal) != take['samples']:
        raise ValueError('Frozen actual expressive output sample clock changed')
    result = measures(signal, {}, words(take['text']))
    data = inventory(file, take['sha256'])
    voiced = data['pitch'] > 0.
    f0 = data['pitch'][voiced]
    harmonicity = window(data, 0., data['duration_s'])
    result.update(duration_s=data['duration_s'], voiced_fraction=float(voiced.mean()) if len(voiced) else None,
                  median_pitch_st=float(12. * np.log2(np.median(f0))) if len(f0) else None,
                  pitch_range_st=float(12. * np.log2(np.quantile(f0, .9) / np.quantile(f0, .1))) if len(f0) else None,
                  median_hnr_db=harmonicity['hnr_median_db'] if harmonicity else None,
                  speech_frame_p75_dbfs=profile(str(file), take['sha256'], {})['speech_frame_p75_dbfs'])
    return result


def score(root):
    verify_manifest(root / 'render-evidence.sha256')
    reg = load(root / 'registration.json')
    arms = ('source-reference', 'base', 'warmstart', 'provider-rich-final')
    captures = {}
    for arm in arms:
        record = load(root / arm / 'summary.json')
        if record['registration_sha256'] != digest(root / 'registration.json') or record['arm'] != arm:
            raise ValueError('Fixed expressive panel render no longer matches original registration')
        captures[arm] = {row['id']: row for row in record['rows']}
        if set(captures[arm]) != {row['id'] for row in reg['rows']}:
            raise ValueError('Incomplete expressive development source/route coverage')
    cache = {}
    metrics = {}
    for number, item in enumerate(reg['rows'], 1):
        key = item['id']
        metrics[key] = {}
        for arm in arms:
            take = captures[arm][key]
            if take['sha256'] not in cache:
                cache[take['sha256']] = inspect(take)
            elif digest(Path(take['file'])) != take['sha256']:
                raise ValueError('Duplicate waveform identity changed')
            metrics[key][arm] = cache[take['sha256']]
        print(f'prosody {number}/{len(reg["rows"])} {item["mode"]} {item["style"]}', flush=True)
    groups = defaultdict(list)
    for item in reg['rows']:
        groups[item['mode'], item['actor'], item['family'], item['category']].append(item)
    differences = []
    for key, group in groups.items():
        plain = [row for row in group if row['style'] == 'neutral']
        if len(plain) != 1:
            raise ValueError('Expected one matched neutral reading per original actor/script/route')
        neutral = plain[0]['id']
        for item in group:
            if item['id'] == neutral:
                continue
            directed = item['id']
            deltas = {}
            for arm in arms:
                x, y = metrics[neutral][arm], metrics[directed][arm]
                deltas[arm] = {axis: y[axis] - x[axis] if x[axis] is not None and y[axis] is not None else None
                               for axis in AXES}
            differences.append({'mode': key[0], 'actor': key[1], 'family': key[2], 'category': key[3],
                                'style': item['style'], 'neutral': neutral, 'directed': directed,
                                'deltas': deltas})
    by_style = defaultdict(list)
    for row in differences:
        by_style[row['mode'], row['style']].append(row)
    summary = {}
    for (mode, style), rows in sorted(by_style.items()):
        values = summary.setdefault(mode, {})[style] = {}
        for arm in arms:
            report = values[arm] = {}
            for axis in AXES:
                source = [row['deltas']['source-reference'][axis] for row in rows]
                target = [row['deltas'][arm][axis] for row in rows]
                paired = [(a, b) for a, b in zip(source, target, strict=True) if a is not None and b is not None]
                directional = [(a, b) for a, b in paired if a != 0.]
                report[axis] = {'pairs': len(rows), 'pair_supported': len(paired),
                                'original_directional': sum(a is not None and a != 0. for a in source),
                                'same_direction': sum(a * b > 0. for a, b in directional),
                                'median_abs_source_delta_error': median(abs(a - b) for a, b in paired) if paired else None}
    write_json(root / 'expressive-acoustics.json', {
        'scope': 'Actual independent original human and generated absolute PCM, with publisher-directed same-reader and same-text acoustic contrasts. Duration, original level, Praat pitch/voicing and HNR, packet modulation and peaks. Acoustic response evidence only; laughter or emotion recognition and human perceptual naturalness are separate.',
        'registration_sha256': digest(root / 'registration.json'),
        'render_evidence_sha256': digest(root / 'render-evidence.sha256'),
        'original_recordings': len(reg['rows']) // 2, 'actual_routes_per_arm': len(reg['rows']),
        'unique_waveforms': len(cache), 'pairs': len(differences), 'summary': summary,
        'rows': [{'id': item['id'], 'actor': item['actor'], 'mode': item['mode'], 'style': item['style'],
                  'waveforms': {arm: captures[arm][item['id']]['sha256'] for arm in arms},
                  'metrics': metrics[item['id']]} for item in reg['rows']],
        'contrasts': differences})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    score(parser.parse_args().root)
