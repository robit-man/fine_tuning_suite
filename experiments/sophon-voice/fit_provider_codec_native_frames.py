"""Fit actual native Talker frame targets for independently qualified provider-code speech."""

from argparse import ArgumentParser
from pathlib import Path
import math
import os

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from audit_opening_breath import digest, read_pinned, words, write_json
from capture_native_word_mels import load_audited_engine
from compare_native_expression import verified_word_clocks, word_catalog
from fit_talker_code_targets import emit, fit, native_windows, warp_frames
from prepare_talker_codec_alignment import emitted_codes, minimum_talker_frames
from training_suite.training.sophon_voice.analysis_encoder import native_scale
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def load(path):
    return read_pinned(path, digest(path))


def align_frames(stock, source_clock, target_clock, duration, code_count):
    native_count = stock['latent_shape'][0]
    native_duration = stock['replay_samples'] / 24000.
    target_count = minimum_talker_frames(code_count)
    a, b = [0.], [0.]
    for index in sorted(source_clock.keys() & target_clock.keys()):
        source, target = source_clock[index], target_clock[index]
        left = (source['start_s'] + source['end_s']) / 2.
        right = (target['start_s'] + target['end_s']) / 2.
        if b[-1] < left < native_duration and a[-1] < right < duration:
            a.append(right)
            b.append(left)
    reliable = len(a) - 1
    if reliable < 2 or reliable / max(1, len(words(stock['tagged_text']))) < .60:
        return None
    a.append(duration)
    b.append(native_duration)
    target_grid = (np.arange(target_count) + .5) * duration / target_count
    native_grid = (np.arange(native_count) + .5) * native_duration / native_count
    positions = np.interp(np.interp(target_grid, a, b), native_grid, np.arange(native_count))
    clock = stock['text_alignment']
    cursors = np.asarray(clock['pre_step_cursors'])[np.floor(positions + .5).astype(int)]
    return {'native_frame_map': positions.tolist(), 'word_aligned_cursors': cursors.tolist(),
            'reliable_words': reliable, 'target_frames': target_count, 'target_codes': code_count}


def register(args):
    decision = load(args.teacher / 'grade-decision.json')
    capture = read_pinned(args.teacher / 'capture/summary.json', decision['capture_sha256'])
    ident = {row['id']: row for row in capture['rows']}
    plan = load(args.teacher / 'lexical/plan.json')
    clocks = {}
    for key, item in plan['archives'].items():
        path = Path(item['root'])
        if digest(path / 'clock-evidence.sha256') != item['pin']:
            raise ValueError('Native source word clock changed')
        clocks[key] = verified_word_clocks(path, word_catalog(path))
    if plan['new_unique_wavs']:
        path = args.teacher / 'lexical'
        clocks['new'] = verified_word_clocks(path, word_catalog(path))
    lexical = {row['id']: row for row in plan['members']}
    chosen = {}
    for pair in decision['pairs']:
        if pair['qualified'] and pair['partition'] in ('fit', 'internal-calibration'):
            for name in (pair['neutral'], pair['directed']):
                chosen[name] = ident[name]
    result, rejected = [], []
    for name, row in chosen.items():
        member = lexical[name]
        source, target = member['source'], member['target']
        source_clock = clocks[source['archive']][source['name']][1]
        target_clock = clocks[target['archive']][target['name']][1]
        native_path = Path(row['native_source'])
        stock = load(native_path.with_suffix('.json'))
        tensor = native_path.with_suffix('.safetensors')
        if digest(tensor) != stock['latent_sha256'] or stock['waveform_sha256'] != row['native_sha256']:
            raise ValueError('Original native frame anchor changed')
        aligned = align_frames(stock, source_clock, target_clock, row['pcm_samples']/24000., row['codec_frames'])
        if aligned is None:
            rejected.append({'id': name, 'partition': row['partition'], 'reason': 'Insufficient shared independently matched stock and teacher word centers'})
            continue
        result.append({'id': name, 'partition': row['partition'], 'family': row['family'], 'style': row['requested_style'],
                       'strength': row['requested_strength'], 'text': row['text'], 'native_source': row['native_source'],
                       'native_sha256': row['native_sha256'], 'native_frames': stock['latent_shape'][0],
                       'native_latent_file': str(tensor), 'native_latent_sha256': stock['latent_sha256'],
                       'target_file': row['file'], 'target_sha256': row['pcm_sha256'], 'target_features': row['feature_file'],
                       'target_features_sha256': row['feature_sha256'], 'text_alignment': {**stock['text_alignment'],
                            'training_target_cursors': aligned['word_aligned_cursors']}, **aligned})
    write_json(args.out / 'registration.json', {'scope': 'Only fully independently qualified native voice provider-code pairs on existing fitting and internal-calibration partitions. Per-utterance inverse frame fitting is a representational diagnostic, not shared model optimization. Original word-anchored duration and all final native emitted frames retained.',
               'teacher_decision_sha256': digest(args.teacher / 'grade-decision.json'), 'rows': result, 'rejected': rejected,
               'fit': sum(row['partition']=='fit' for row in result), 'internal_calibration':sum(row['partition']=='internal-calibration' for row in result)})


def capture(args):
    registration = load(args.root / 'registration.json')
    audit = load(args.audit)
    # The native model is only used as the frozen emitted-frame renderer and
    # actual adapter; all optimizable tensors are independent utterance frames.
    anchor_root = Path(registration['rows'][0]['native_source']).parent
    identity = load(anchor_root / 'source.json')
    engine, core = load_audited_engine(args, identity)
    _, scale = native_scale(args.model / 'talker220/model.safetensors', audit)
    scale = scale.cuda()
    args.out.mkdir(mode=0o700)
    (args.out / 'features').mkdir(mode=0o700)
    (args.out / 'audio').mkdir(mode=0o700)
    write_json(args.out / 'ready.json', {'pid': os.getpid(), 'gpu': args.gpu, 'memory_mib': args.memory_mib})
    result=[]
    for row in registration['rows']:
        source, target = Path(row['native_latent_file']), Path(row['target_features'])
        if digest(source) != row['native_latent_sha256'] or digest(target) != row['target_features_sha256']:
            raise ValueError('Changed admitted inverse-fit tensors')
        frames = load_file(source, device='cuda')['frames'].float()
        codes = load_file(target, device='cuda')['speech_token'].flatten().long()
        if len(codes) != row['target_codes'] or int(codes.max()) >= core.m2.emb.num_embeddings:
            raise ValueError('Unexpected qualified code target shape')
        seed = warp_frames(frames, row['native_frame_map'], row['target_frames'])
        fitted = fit(core.m2, seed, scale, codes, None, 24, .055, 0., code_margin=.15)
        residual_target = torch.zeros((len(codes)*2, 80), device=codes.device)
        refined = fit(core.m2, seed, scale, codes, residual_target, 32, .04, .2, code_margin=.25, initial=fitted)
        takes = {}
        with torch.no_grad():
            for arm, values in (('word-warped', seed), ('code-fit', fitted), ('code-residual-fit', refined)):
                logits, _, detail = emit(core.m2, values, len(codes))
                geometry = list(native_windows(len(values), core.m2.ad.la))
                count = emitted_codes(len(values))
                pcm = replay_latents(core, engine, 'en', values, geometry, [1]*math.ceil(2*count/16))
                if len(pcm) != count*960*2:
                    raise ValueError('Inverse candidate changed actual native codec sample clock')
                name = f'{row["id"]}-{arm}'
                wav = args.out / 'audio' / f'{name}.wav';_wav(wav, pcm)
                feature = args.out / 'features' / f'{name}.safetensors';save_file({'frames':values.cpu().contiguous()}, str(feature))
                takes[arm] = {'file':str(wav),'sha256':digest(wav),'samples':len(pcm)//2,'frame_file':str(feature),'frame_sha256':digest(feature),
                              'exact_codes':int((logits.argmax(-1)==codes).sum()),'target_codes':len(codes),'native_emitted_codes':count,
                              'residual_rms':float(detail.square().mean().sqrt()),'adapter_plans':geometry,'decoder_batches':[1]*math.ceil(2*count/16)}
                print(f'fit {row["id"]} {arm} {takes[arm]["exact_codes"]}/{len(codes)}',flush=True)
        result.append({**row,'takes':takes})
    write_json(args.out / 'summary.json', {'scope':'Actual supervised code and zero-residual inverse-fit targets with original native renderer, all causal final chunks and exact native output length retained. No shared model weights changed; actual independent word/voice/affect qualification required.',
               'registration_sha256':digest(args.root/'registration.json'),'rows':result})


if __name__ == '__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('register','capture'))
    parser.add_argument('--out',type=Path,required=True)
    for name in ('teacher','root','audit','model','upstream'):
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--gpu')
    parser.add_argument('--memory-mib',type=int)
    args=parser.parse_args()
    if args.phase=='register':register(args)
    else:capture(args)
