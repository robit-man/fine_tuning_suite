"""Score actual source and baseline speaker retention on registered original-level PCM."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile
import torch
import torchaudio.compliance.kaldi as kaldi
from speechbrain.inference.classifiers import EncoderClassifier
from torchaudio.functional import resample

from audit_opening_breath import digest, read_pinned, write_json


def load(path):
    return read_pinned(path, digest(path))


def score(args):
    root = args.root
    phase_only = load(root / 'qualification-contract.json').get('method') == 'phase-template'
    pins = load(args.teacher_manifest)
    for name, checksum in pins['files'].items():
        if digest(args.teacher / name) != checksum:
            raise ValueError('ECAPA speaker teacher checkpoint changed')
    if digest(args.cam) != args.cam_sha256:
        raise ValueError('Independent CAM++ speaker checkpoint changed')
    torch.set_num_threads(2)
    ecapa = EncoderClassifier.from_hparams(source=str(args.teacher), savedir=str(root / 'teacher'),
        overrides={'pretrained_path': str(args.teacher)}, run_opts={'device': 'cpu'}).eval().requires_grad_(False)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    cam = ort.InferenceSession(str(args.cam), sess_options=opts, providers=['CPUExecutionProvider'])
    input_name = cam.get_inputs()[0].name

    @lru_cache(maxsize=1024)
    def vector(file, checksum):
        if digest(Path(file)) != checksum:
            raise ValueError('Registered speaker PCM changed')
        audio, rate = soundfile.read(file, dtype='float32')
        if rate != 24000 or audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError('Speaker evaluation needs original mono PCM')
        waveform = resample(torch.from_numpy(audio)[None], 24000, 16000)
        with torch.no_grad():
            v = torch.nn.functional.normalize(ecapa.encode_batch(waveform).flatten(), dim=0).cpu().numpy()
            fb = kaldi.fbank(waveform, num_mel_bins=80, dither=0, sample_frequency=16000)
            fb -= fb.mean(0, keepdim=True)
        c, = cam.run(None, {input_name: fb[None].numpy()})
        c = c.reshape(-1)
        c /= np.linalg.norm(c)
        if not np.isfinite(v).all() or not np.isfinite(c).all():
            raise ValueError('Non-finite speaker features')
        return v, c

    plan = load(root / 'lexical/plan.json')
    cache, previous_pins = {}, []
    for previous in args.previous:
        old_plan = load(previous / 'lexical/plan.json')
        old_speaker = load(previous / 'speaker.json')
        if (old_speaker['plan_sha256'] != digest(previous / 'lexical/plan.json')
                or old_speaker['teacher_manifest_sha256'] != digest(args.teacher_manifest)
                or old_speaker['speaker_sha256'] != args.cam_sha256):
            raise ValueError('Previous speaker model or waveform plan changed')
        previous_pins.append(digest(previous / 'speaker.json'))
        old_pairs = {(row['id'],row['arm'],row['reference_type']):row
                     for row in old_plan['members'] + old_plan['reference_members']}
        if len(old_pairs) != len(old_speaker['rows']):
            raise ValueError('Previous identity comparison was incomplete')
        for result in old_speaker['rows']:
            row = old_pairs[result['id'],result['arm'],result['reference_type']]
            if result['target_sha256'] != row['target']['sha256']:
                raise ValueError('Previous speaker result waveform changed')
            cache[row['source']['sha256'],row['target']['sha256']] = {key:result[key] for key in ('cam','ecapa')}
    reused, rows, groups = 0, [], defaultdict(list)
    members = plan['members'] + plan['reference_members']
    for row in members:
        source, target = row['source'], row['target']
        pair = source['sha256'], target['sha256']
        if pair in cache:
            values = cache[pair]
            reused += 1
        elif pair[0] == pair[1]:
            values = {'ecapa': 1., 'cam': 1.}
        else:
            a, b = vector(row['source_path'], pair[0]), vector(row['target_path'], pair[1])
            values = {'ecapa':float(a[0] @ b[0]), 'cam':float(a[1] @ b[1])}
            cache[pair] = values
        result = {**{key:row[key] for key in ('id','arm','partition','group','reference_type')},
                  'target_sha256':pair[1], **values}
        rows.append(result)
        groups[(row['partition']+'-'+row['group']+'-'+row['reference_type'],row['arm'])].append(result)
        print(f'speaker {len(rows)}/{len(members)} {row["id"]} {row["arm"]}', flush=True)
    summary = {}
    for (group,arm), items in groups.items():
        summary.setdefault(group,{})[arm] = {'pairs':len(items),
            'median_cam':float(np.median([item['cam'] for item in items])),
            'median_ecapa':float(np.median([item['ecapa'] for item in items]))}
    scope = ('Actual original-level matched speaker and baseline comparisons. Both CAM++ and ECAPA are external to the fitting-derived phase template.'
             if phase_only else 'Actual original-level matched speaker and baseline comparisons. CAM++ is external to the joint acoustic optimizer; ECAPA is its frozen voice teacher measured again on held audio.')
    write_json(root / 'speaker.json', {
        'scope':scope,
        'plan_sha256':digest(root/'lexical/plan.json'),'teacher_manifest_sha256':digest(args.teacher_manifest),
        'speaker_sha256':args.cam_sha256,'summary':summary,'previous_speaker_sha256':previous_pins,
        'reused_pairs':reused,'rows':rows,
    })


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('root','teacher','teacher-manifest','cam'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--cam-sha256',required=True)
    cli.add_argument('--previous',type=Path,action='append',default=[])
    score(cli.parse_args())
