"""Diagnose pre-lookahead projection across actual committed native speech-code boundaries."""

from argparse import ArgumentParser
from pathlib import Path
from copy import deepcopy
import os

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from native_paired_pitch_streaming import strict_control_precision
from probe_native_causal_decoder_batches import read_pcm, render as render_stock
from training_suite.training.sophon_voice.latent_targets import _wav


def load(path):
    return read_pinned(path, digest(path))


def committed_projection(pla, embeddings, *, tile=32):
    """Project emitted code embeddings with two preceding and three following committed codes.

    Each output uses a fixed-size convolution window. At a nonterminal stream
    prefix only outputs with all future context are final. Startup masks the
    causal hidden history exactly as the released PreLookaheadLayer does.
    """
    if embeddings.ndim != 3 or embeddings.shape[0] != 1 or not embeddings.shape[1]:
        raise ValueError('Expected one nonempty committed code stream')
    past = pla.conv2.kernel_size[0] - 1
    future = pla.pre_lookahead_len
    count = embeddings.shape[1]
    padded = F.pad(embeddings[0].T, (past, future))
    windows = padded.unfold(-1, past + future + 1, 1).transpose(0, 1)
    outputs = []
    for first in range(0, count, tile):
        actual = min(tile, count - first)
        part = windows[first:first + actual].contiguous()
        if actual < tile:
            part = torch.cat((part, part[-1:].expand(tile - actual, -1, -1)))
        hidden = F.leaky_relu(pla.conv1(part))
        valid = torch.arange(first, first + tile, device=hidden.device)[:, None] + torch.arange(-past, 1, device=hidden.device)[None]
        hidden = hidden.masked_fill(~(valid >= 0)[:, None, :], 0.)
        outputs.append(pla.conv2(hidden)[:actual, :, 0])
    return torch.cat(outputs)[None] + embeddings


def register(args):
    expanded = load(args.terminal / 'registration.json')
    inverse = load(args.inverse / 'capture/summary.json')
    rows = []
    for case in expanded['rows']:
        if case['partition'] not in ('fit', 'internal-calibration'):
            continue
        root = Path(case['causal_root']) / 'capture'
        name = case['name']
        manifest = root / f'{name}.json'
        if not manifest.is_file():
            # Contextual expansions are preserved as the separate broader mel
            # corpus. This diagnostic uses the complete archived native frames.
            continue
        stock = load(manifest)
        frames = root / f'{name}.safetensors'
        source = root / f'{name}.wav'
        if digest(frames) != stock['latent_sha256'] or digest(source) != case['source_pcm']:
            raise ValueError('Changed original native frame/PCM archive')
        rows.append({**{key:case[key] for key in ('id','family','partition','text')},'group':'stock',
                     'frames':str(frames),'frames_sha256':stock['latent_sha256'],'source':str(source),'source_sha256':case['source_pcm'],
                     'language':stock['language'],'adapter_plans':stock['native_adapter_plans'],'decoder_batches':stock['native_decoder_batches'],
                     'identity':str(root/'source.json')})
    for case in inverse['rows']:
        take = case['takes']['code-residual-fit']
        rows.append({**{key:case[key] for key in ('id','family','partition','text')},'group':'inverse',
                     'frames':take['frame_file'],'frames_sha256':take['frame_sha256'],'source':take['file'],'source_sha256':take['sha256'],
                     'language':'en','adapter_plans':take['adapter_plans'],'decoder_batches':take['decoder_batches'],
                     'identity':str(Path(case['native_source']).parent/'source.json'),
                     'teacher':case['target_file'],'teacher_sha256':case['target_sha256'],'teacher_features':case['target_features'],
                     'teacher_features_sha256':case['target_features_sha256']})
    write_json(args.out / 'registration.json', {'scope':'Complete archived fitting and internal native frames plus thirteen fitting-only inverse frames. No separate-validation or diagnostic scripts. Fixed actual committed code histories, no oracle codes substituted into rendered candidates.',
               'terminal_registration_sha256':digest(args.terminal/'registration.json'),'inverse_capture_sha256':digest(args.inverse/'capture/summary.json'),'rows':rows})


def components(engine, core, frames, plans):
    codes, window, residual = [], [], []
    for first, end, start, stop in plans:
        vectors = frames[None, first:end].float()
        logits, mu, detail = core.m2(vectors)
        reference, = engine.ad_batch(core, [vectors])
        if not torch.equal(mu, reference):
            raise ValueError('Actual committed-frame adapter route changed')
        begin, finish = 4 * (start - first), 4 * (stop - first)
        keep = engine.keep65(4 * start, 4 * (stop - start))[::2]
        selected = logits[0, :, begin:finish].argmax(0)[keep]
        local = mu[:, :, begin * 2:finish * 2][:, :, keep.repeat_interleave(2)]
        detail = detail[:, begin * 2:finish * 2, :][:, keep.repeat_interleave(2), :].transpose(1, 2)
        codes.append(selected)
        window.append(local.float())
        residual.append(detail.float())
    return torch.cat(codes), torch.cat(window, -1), torch.cat(residual, -1)


def decode(engine, core, language, conditioning):
    stream = engine.Render(core, language)
    stream.pend = conditioning
    stream.u = 1
    pieces = []
    while (block := stream.take(True, 1)) is not None:
        features, final = block
        mel, = engine.e2b_all(core.eb, [(stream.v2, features)])
        offset, done = stream.after_mel(mel, final)
        waveform, = engine.EN._hift_batch(core.hift, [(stream, offset, done)])
        pieces.append(stream.after_wav(waveform, offset))
    return (np.clip(np.concatenate(pieces), -1., 1.) * 32767).astype('<i2').tobytes()


def capture(args):
    registration = load(args.root / 'registration.json')
    identity = load(Path(registration['rows'][0]['identity']))
    engine, core = load_audited_engine(args, identity)
    if core.m2.soft_g != 0.:
        raise ValueError('Committed code projection requires native hard embedding path')
    projector = deepcopy(core.m2.pla).float().eval()
    args.out.mkdir(mode=0o700)
    (args.out/'audio').mkdir(mode=0o700)
    write_json(args.out/'ready.json', {'pid':os.getpid(),'gpu':args.gpu,'memory_mib':args.memory_mib})
    output = []
    for row in registration['rows']:
        frames_path, source_path = Path(row['frames']), Path(row['source'])
        if digest(frames_path) != row['frames_sha256'] or digest(source_path) != row['source_sha256']:
            raise ValueError('Changed committed native frame evidence')
        frames = load_file(frames_path, device='cuda')['frames']
        source = read_pcm(source_path)
        entry = {'language':row['language'],'native_adapter_plans':row['adapter_plans'],'native_decoder_batches':row['decoder_batches']}
        baseline = render_stock(engine, core, frames, entry, 'causal-both')
        if baseline != source:
            raise ValueError(f'Actual chronological source replay changed for {row["id"]}')
        codes, window, residual = components(engine, core, frames, row['adapter_plans'])
        if len(source) != codes.numel() * 960 * 2:
            raise ValueError('Actual committed speech code clock differs from original PCM')
        native = decode(engine, core, row['language'], window)
        if native != source:
            raise ValueError(f'Original window conditioning replay changed for {row["id"]}')
        embedding = core.m2.emb(codes[None]).float()
        with strict_control_precision():
            projection = committed_projection(projector, embedding)
            direct = projector(embedding)
            difference = float((projection-direct).abs().max())
            print(f'projection {row["id"]} maximum difference {difference:.8g}', flush=True)
            if not torch.allclose(projection, direct, atol=1e-4, rtol=1e-4):
                raise ValueError('Fixed-shape FP32 committed code projection differs from released convolution')
            for cut in range(5, len(codes), 8):
                prefix = committed_projection(projector, embedding[:, :cut])
                stable = cut - projector.pre_lookahead_len
                if not torch.equal(projection[:, :stable], prefix[:, :stable]):
                    raise ValueError('Committed code projection depends on uncommitted future')
        projected = projection.repeat_interleave(2, dim=1).transpose(1, 2).float()
        candidates = {'window-zero':window-residual,'committed-zero':projected,
                      'committed-half':projected + residual*.5,'committed-full':projected+residual}
        takes = {}
        for arm, conditioning in candidates.items():
            pcm = decode(engine, core, row['language'], conditioning)
            if len(pcm) != len(source):
                raise ValueError('Committed code projection changed full PCM duration')
            wav = args.out/'audio'/f'{row["id"]}-{arm}.wav'
            _wav(wav, pcm)
            takes[arm] = {'file':str(wav),'sha256':digest(wav),'samples':len(pcm)//2}
            print(f'render {row["id"]} {arm}',flush=True)
        summary = {**row,'takes':takes,'codes':len(codes),'fixed_projection_max_error':difference,
                   'window_vs_committed_rms':float((window-residual-projected).square().mean().sqrt()),
                   'residual_rms':float(residual.square().mean().sqrt()),'prefixes_checked':len(range(5,len(codes),8))}
        if row['group']=='inverse':
            target = Path(row['teacher_features'])
            if digest(target) != row['teacher_features_sha256']:
                raise ValueError('Original independent target speech code changed')
            labels = load_file(target, device='cuda')['speech_token'].flatten()
            summary['exact_codes'] = int((codes[:len(labels)]==labels).sum())
            summary['target_codes'] = len(labels)
        output.append(summary)
    write_json(args.out/'summary.json', {'scope':'Original emitted codes and residual from each actual adapter window. Test prefix-invariant global pre-lookahead on committed codes alone, half and full residual. Original sample clock retained, teacher codes never injected. Exact original replay verified for every source.',
               'registration_sha256':digest(args.root/'registration.json'),'rows':output})


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('register','capture'))
    parser.add_argument('--out',required=True,type=Path)
    for name in ('terminal','inverse','root','audit','model','upstream'):
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--gpu')
    parser.add_argument('--memory-mib',type=int)
    args=parser.parse_args()
    if args.phase=='register':register(args)
    else:
        with torch.inference_mode():capture(args)
