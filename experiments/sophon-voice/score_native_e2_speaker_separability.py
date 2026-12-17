"""Measure speaker discrimination against independent original enrollment recordings."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np
import onnxruntime as ort
import soundfile
import torch
import torchaudio.compliance.kaldi as kaldi
from speechbrain.inference.classifiers import EncoderClassifier
from torchaudio.functional import resample

from audit_opening_breath import digest, write_json
from score_e2_word_progress import verify_manifest
from score_native_voice_enrollment_calibration import load


def score(args):
    args.out.mkdir(exist_ok=True)
    for name, pin in load(args.teacher_manifest)['files'].items():
        if digest(args.teacher/name) != pin:
            raise ValueError('Original speaker model changed')
    if digest(args.cam) != args.cam_sha256:
        raise ValueError('Independent CAM++ speaker model changed')
    for root in args.root:
        verify_manifest(root/'render-evidence.sha256')
    first = args.root[0]
    registration = load(first/'registration.json')
    rows = [row for row in registration['rows'] if row['group'] in ('human-same-voice', 'provider-same-voice')]
    identifiers = {row['id'] for row in rows}
    if not rows or len(rows) != len(identifiers):
        raise ValueError('Expected complete unique same-voice source comparisons')

    torch.set_num_threads(2)
    ecapa = EncoderClassifier.from_hparams(source=str(args.teacher), savedir=str(args.out/'teacher'),
        overrides={'pretrained_path': str(args.teacher)}, run_opts={'device': 'cpu'}).eval().requires_grad_(False)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    cam = ort.InferenceSession(str(args.cam), sess_options=opts, providers=['CPUExecutionProvider'])
    input_name = cam.get_inputs()[0].name
    model_pin = sha256((digest(args.teacher_manifest)+args.cam_sha256).encode()).hexdigest()
    vector_dir = args.out/'speaker-vectors'
    vector_dir.mkdir(exist_ok=True)
    write_json(args.out/'vector-model.json', {'model_pin': model_pin, 'teacher_manifest_sha256': digest(args.teacher_manifest), 'cam_sha256': args.cam_sha256})
    cache_dirs = [vector_dir]
    for root in args.cache:
        if load(root/'vector-model.json')['model_pin'] != model_pin:
            raise ValueError('Archived speaker vectors use a different model')
        cache_dirs.append(root/'speaker-vectors')
    embeddings = {}
    reused = 0

    def vector(file, pin):
        nonlocal reused
        if pin in embeddings:
            return embeddings[pin]
        if digest(Path(file)) != pin:
            raise ValueError('Original PCM speaker measurement input changed')
        for directory in cache_dirs:
            path = directory/f'{pin}.npz'
            if path.is_file():
                with np.load(path) as stored:
                    if stored['source_sha256'].item() != pin or stored['model_pin'].item() != model_pin:
                        raise ValueError('Archived speaker vector provenance changed')
                    values = stored['cam'], stored['ecapa']
                    if any(value.ndim != 1 or not np.isfinite(value).all() for value in values):
                        raise ValueError('Archived speaker vector is invalid')
                    embeddings[pin] = values
                reused += 1
                return embeddings[pin]
        audio, rate = soundfile.read(file, dtype='float32')
        if rate != 24000 or audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError('Expected original mono 24 kHz PCM')
        wave = resample(torch.from_numpy(audio)[None], rate, 16000)
        with torch.no_grad():
            e = torch.nn.functional.normalize(ecapa.encode_batch(wave).flatten(), dim=0).cpu().numpy()
            fb = kaldi.fbank(wave, num_mel_bins=80, dither=0, sample_frequency=16000)
            fb -= fb.mean(0, keepdim=True)
        c, = cam.run(None, {input_name: fb[None].numpy()})
        c = c.reshape(-1)
        c /= np.linalg.norm(c)
        if not np.isfinite(c).all() or not np.isfinite(e).all():
            raise ValueError('Non-finite original speaker features')
        np.savez(vector_dir/f'{pin}.npz', cam=c, ecapa=e, source_sha256=pin, model_pin=model_pin)
        embeddings[pin] = c, e
        return embeddings[pin]

    enrollments = defaultdict(dict)
    for row in rows:
        reference = row['reference']
        if reference['speaker'] != row['speaker'] or reference['family'] == row['family'] or reference['text'] == row['text'] or reference['source_sha256'] == row['source_sha256']:
            raise ValueError('Expected independent different-text/family same-speaker enrollment')
        enrollments[row['group'], row['speaker']][reference['source_sha256']] = reference['source']
    centroids = {}
    for key, sources in enrollments.items():
        values = [vector(file, pin) for pin, file in sources.items()]
        averages = [np.mean([value[axis] for value in values], axis=0) for axis in range(2)]
        centroids[key] = tuple(value/np.linalg.norm(value) for value in averages)

    def compare(take, row, arm):
        estimate = vector(take['file'], take['sha256'])
        key = row['group'], row['speaker']
        result = {'id': row['id'], 'group': row['group'], 'speaker': row['speaker'], 'arm': arm, 'sha256': take['sha256']}
        for axis, name in enumerate(('cam', 'ecapa')):
            own = float(estimate[axis]@centroids[key][axis])
            other = max(float(estimate[axis]@v[axis]) for candidate, v in centroids.items() if candidate[0] == key[0] and candidate != key)
            result[name] = {'own': own, 'best_other': other, 'margin': own-other}
        return result

    results = [compare({'file': row['source'], 'sha256': row['source_sha256']}, row, 'original-source') for row in rows]
    by_id = {row['id']: row for row in rows}
    original = load(first/'base/summary.json')
    captures = {'base': original}
    pins = {'base': digest(first/'base/summary.json')}
    for root in args.root:
        contract = load(root/'qualification-contract.json')
        arm = contract['arm']
        if digest(root/'registration.json') != digest(first/'registration.json'):
            raise ValueError('Speaker discrimination cohort changed between checkpoints')
        candidate = load(root/arm/'summary.json')
        captures[arm] = candidate
        pins[arm] = digest(root/arm/'summary.json')
    for arm, capture in captures.items():
        selected = [row for row in capture['rows'] if row['id'] in identifiers]
        if len(selected) != len(identifiers):
            raise ValueError('Speaker discrimination panel is incomplete')
        for take in selected:
            results.append(compare(take, by_id[take['id']], arm))
            if len(results) % 25 == 0:
                print(f'speaker {len(results)}/{len(rows)*(1+len(captures))}', flush=True)
    groups = defaultdict(list)
    for row in results:
        groups[row['group'], row['arm']].append(row)
    summary = {}
    for (group, arm), members in groups.items():
        summary.setdefault(group, {})[arm] = {'cases': len(members), **{axis: {
            'own_median': median(row[axis]['own'] for row in members),
            'other_median': median(row[axis]['best_other'] for row in members),
            'median_margin': median(row[axis]['margin'] for row in members),
            'correct_nearest_speaker': sum(row[axis]['margin'] > 0 for row in members)} for axis in ('cam', 'ecapa')}}
    write_json(args.out/'speaker-separability.json', {'scope': 'Original measured provider/human source and actual generated same-voice PCM discrimination against independent different-text/family original speaker enrollment centroids. Frozen actual cohorts and unchanged original-level audio. Diagnostic only; existing paired speaker and lexical gates remain in force.',
        'registration_sha256': digest(first/'registration.json'), 'captures': pins, 'model_pin': model_pin,
        'enrollment_counts': {f'{g}/{s}': len(v) for (g,s),v in enrollments.items()}, 'distinct_vectors': len(embeddings), 'reused_vectors': reused, 'summary': summary, 'rows': results})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('out', 'teacher', 'teacher-manifest', 'cam'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--cam-sha256', required=True)
    cli.add_argument('--root', type=Path, action='append', required=True)
    cli.add_argument('--cache', type=Path, action='append', default=[])
    score(cli.parse_args())
