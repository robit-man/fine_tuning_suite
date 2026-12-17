"""Compare source-relative acoustic pitch, voicing and level-independent spectral shape."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median

import librosa
import numpy as np
from scipy.stats import spearmanr

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from score_e2_word_progress import verify_manifest


RATE = 24000
HOP = 240
FFT = 1024


def load(path):
    return read_pinned(path,digest(path))


def acoustic_profile(path, pin):
    signal = pcm16(Path(path), pin).astype(np.float32)
    pitch, voiced, _ = librosa.pyin(signal, sr=RATE, fmin=65, fmax=475, frame_length=1536, hop_length=HOP)
    power = np.abs(librosa.stft(signal, n_fft=FFT, hop_length=HOP))**2
    energy = librosa.feature.rms(y=signal, frame_length=FFT, hop_length=HOP)[0]
    count = min(len(pitch), len(energy), power.shape[1])
    threshold = max(1e-6, min(10**(-45/20), float(energy[:count].max())/10))
    active = (energy[:count] >= threshold)
    valid = active & voiced[:count] & np.isfinite(pitch[:count])
    frequency = pitch[:count][valid]
    bands = librosa.filters.mel(sr=RATE, n_fft=FFT, n_mels=80, fmin=80, fmax=10000) @ power[:, :count]
    db = 10*np.log10(np.maximum(bands, 1e-10))
    selected = db[:, valid if valid.any() else active]
    if not selected.size:
        raise ValueError('Expected audible waveform frames')
    shape = np.mean(selected, axis=1)
    shape -= shape.mean()
    return {'voiced_fraction': float(valid.sum()/max(active.sum(), 1)),
            'pitch_hz': float(np.median(frequency)) if len(frequency) else None,
            'pitch_span_semitones': float(12*np.log2(np.quantile(frequency, .9)/np.quantile(frequency, .1))) if len(frequency) else None,
            'spectral_shape_db': shape.tolist()}


def difference(original, actual):
    pitch = None
    span = None
    if original['pitch_hz'] and actual['pitch_hz']:
        pitch = float(12*np.log2(actual['pitch_hz']/original['pitch_hz']))
        span = actual['pitch_span_semitones']-original['pitch_span_semitones']
    error = np.asarray(actual['spectral_shape_db'])-np.asarray(original['spectral_shape_db'])
    return {'pitch_delta_semitones': pitch, 'pitch_span_delta_semitones': span,
            'voiced_fraction_delta': actual['voiced_fraction']-original['voiced_fraction'],
            'spectral_shape_rmse_db': float(np.sqrt(np.mean(error**2)))}


def score(args):
    args.out.mkdir(exist_ok=True)
    roots = args.root
    for root in roots:
        verify_manifest(root/'render-evidence.sha256')
        verify_manifest(root/'speaker-evidence.sha256')
    first = roots[0]
    groups = defaultdict(list)
    for row in load(first/'registration.json')['rows']:
        if row['group'] in ('human-same-voice', 'provider-same-voice'):
            groups[row['group'], row['speaker']].append(row)
    rows = [row for group in groups.values() for row in sorted(group, key=lambda r:sha256(r['source_sha256'].encode()).digest())[:args.per_speaker]]
    ids = {row['id'] for row in rows}
    captures = {'base': load(first/'base/summary.json')}
    pins = {'base': digest(first/'base/summary.json')}
    identities = {}
    for root in roots:
        if digest(root/'registration.json') != digest(first/'registration.json'):
            raise ValueError('Acoustic shape cohort changed')
        arm = load(root/'qualification-contract.json')['arm']
        captures[arm] = load(root/arm/'summary.json')
        pins[arm] = digest(root/arm/'summary.json')
        for r in load(root/'speaker.json')['rows']:
            if r['id'] in ids and r['reference_type'] == 'original-source':
                identities[r['id'],r['arm']] = r['cam']
    by_arm = {arm:{r['id']:r for r in capture['rows']} for arm,capture in captures.items()}
    profiles = {}

    def profile(path, pin):
        if pin not in profiles:
            profiles[pin] = acoustic_profile(path,pin)
        return profiles[pin]

    results = []
    for row in rows:
        original = profile(row['source'], row['source_sha256'])
        for arm, group in by_arm.items():
            take = group[row['id']]
            actual = profile(take['file'], take['sha256'])
            results.append({'id': row['id'], 'speaker': row['speaker'], 'group': row['group'], 'arm': arm, 'sha256': take['sha256'],
                            'source_sha256':row['source_sha256'], 'source_cam': identities[row['id'],arm],
                            **difference(original,actual)})
        print(f'acoustic {len(results)}/{len(rows)*len(captures)}',flush=True)
    summary = {}
    for group in sorted({row['group'] for row in results}):
        summary[group] = {}
        base = {row['id']:row for row in results if row['group']==group and row['arm']=='base'}
        for arm in captures:
            members = [row for row in results if row['group']==group and row['arm']==arm]
            pitch = [abs(r['pitch_delta_semitones']) for r in members if r['pitch_delta_semitones'] is not None]
            shape = [r['spectral_shape_rmse_db'] for r in members]
            value = {'cases':len(members), 'pitch_supported_cases':len(pitch), 'absolute_pitch_error_median_semitones':median(pitch) if pitch else None,
                     'spectral_shape_rmse_median_db':median(shape), 'voicing_fraction_abs_error_median':median(abs(r['voiced_fraction_delta']) for r in members)}
            if arm != 'base':
                cam_delta = [r['source_cam']-base[r['id']]['source_cam'] for r in members]
                shape_delta = [r['spectral_shape_rmse_db']-base[r['id']]['spectral_shape_rmse_db'] for r in members]
                rho = float(spearmanr(cam_delta,shape_delta).statistic)
                value['source_cam_change_vs_shape_error_change_spearman'] = rho if np.isfinite(rho) else None
            summary[group][arm] = value
    write_json(args.out/'acoustic-shape.json', {'scope':'Fitting-independent deterministic per-speaker sample from actual matched native source and candidate PCM. Pinned waveform, pYIN voiced-frame pitch and level-independent original spectral shape diagnostics. Associated CAM differences are observational, not perceptual or causal qualification.',
        'registration_sha256':digest(first/'registration.json'),'capture_sha256':pins,'per_speaker':args.per_speaker,
        'pitch_method':{'librosa':librosa.__version__,'fmin':65,'fmax':475,'hop_samples':HOP},'summary':summary,'rows':results})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--root',type=Path,action='append',required=True)
    cli.add_argument('--per-speaker',type=int,default=4)
    score(cli.parse_args())
