"""Test fixed-context streaming E2 commits on the complete fitting-only source roster."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
import os

import numpy as np
import torch
from safetensors.torch import save_file

from audit_chunk_seams import envelope, pcm16
from audit_opening_breath import digest, read_pinned, write_json
from compare_provider_packet_phase import BANDS, HOP, vector_summary
from fit_native_e2_acoustic_retention import identity
from fit_native_e2_packet_phase_retention import core_for, make_item, render, save_audio
from fit_native_e2_true_transcript import actual_pcm
from native_hift_source import render_native_source
from native_phone_supervision import posterior, retention_kl
from prepare_native_e2_transcript_teacher import TranscriptTeacher
from render_e2_packet_lookahead import lookahead_mel
from score_e2_word_progress import verify_manifest
from training_suite.evals.transcription import word_error_counts


ARMS = {'approved': (16, 0), 'commit8-preview8': (8, 8), 'commit4-preview12': (4, 12)}
PERIODS = (16, 8, 4)


def overlap_mels(engine, core, features, stride, preview):
    import e2v2_kvc as kvc
    import e2v2_stream as native

    if stride + preview != 16 or 192 % stride:
        raise ValueError('Every solve must use the original 16-frame total future block and 192-frame past context')
    native._PS.clear()
    kvc._PKV.clear()
    stream = engine.Render(core, 'en').v2
    if stream.cfg != 0 or stream.nt != 2 or stream.ch != 16 or stream.left != 12:
        raise ValueError('Expected original two-step native E2 geometry')
    # Reuse original KVC solver and absolute noise timeline. Only the newly
    # committed prefix changes. Preview features never enter committed PCM.
    stream.ch, stream.left = stride, 192 // stride
    return lookahead_mel(kvc, stream, features, preview)


def components(level, period):
    if len(level) < 2 * period:
        return None
    index = np.arange(len(level))
    phase = (index + .5) * 2 * np.pi / period
    position = (index - index.mean()) / max(1., np.ptp(index))
    design = np.column_stack((np.ones(len(index)), position, np.cos(phase), np.sin(phase)))
    cos, sin = np.linalg.lstsq(design, level, rcond=None)[0][-2:]
    return {'cos_db': float(cos), 'sin_db': float(sin), 'amplitude_db': float(2 * np.hypot(cos, sin))}


def phase_bands(audio):
    result = {}
    for name, limits in BANDS.items():
        level = envelope(audio, limits)[HOP // 2::HOP]
        result[name] = {str(period): components(level, period) for period in PERIODS}
    return result


def phase_residual(source, observed):
    cos = observed['cos_db'] - source['cos_db']
    sin = observed['sin_db'] - source['sin_db']
    return {'cos_db': cos, 'sin_db': sin, 'amplitude_db': float(2 * np.hypot(cos, sin))}


def pooled(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['kind']].append(row)
    report = {}
    for kind, cases in groups.items():
        report[kind] = {}
        for arm in ARMS:
            items = [row['arms'][arm] for row in cases]
            result = {'cases': len(items), 'teacher_exact': sum(row['edits'] == 0 for row in items),
                'teacher_edits': sum(row['edits'] for row in items), 'approved_identity_ge_98': sum(row['approved_identity'] >= .98 for row in items),
                'median_identity': median(row['approved_identity'] for row in items), 'median_offline_render_s': median(row['render_s'] for row in items),
                'bands': {}}
            for band in BANDS:
                result['bands'][band] = {}
                for period in map(str, PERIODS):
                    pairs = [(row['source_phase'][band][period], row['arms'][arm]['phase'][band][period]) for row in cases]
                    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
                    result['bands'][band][period] = {'source': vector_summary([a for a, _ in pairs]),
                        'actual': vector_summary([b for _, b in pairs]), 'residual': vector_summary([phase_residual(a, b) for a, b in pairs])}
            report[kind][arm] = result
    return report


@torch.no_grad()
def run(args):
    verify_manifest(args.source_fit / 'evidence.sha256')
    verify_manifest(args.teacher / 'evidence.sha256')
    registration = read_pinned(args.out / 'registration.json', args.plan_sha256)
    prior = read_pinned(args.source_fit / 'fit.json', digest(args.source_fit / 'fit.json'))
    if (prior['plan_sha256'] != args.plan_sha256 or prior['audit_sha256'] != digest(args.audit)
            or any(row['partition'] != 'fit' for row in registration['rows'])):
        raise ValueError('Overlap context diagnostic must use the same fitting-only approved source roster')
    target_summary = read_pinned(args.targets, registration['gain_targets_sha256'])
    targets = {row['id']: row for row in target_summary['rows']}
    core, engine, speaker, phones, anchors = core_for(args)
    teacher = TranscriptTeacher(args.teacher, 'cuda')
    write_json(args.out / 'ready.json', {'gpu': args.gpu, 'pid': os.getpid(), 'cases': len(registration['rows'])})
    for arm in ARMS:
        (args.out / arm / 'audio').mkdir(parents=True)
        (args.out / arm / 'features').mkdir()
    results = []
    for row in registration['rows']:
        name = row['id']
        item = make_item(row, targets[name], core, engine, anchors, speaker, phones)
        core.prompts['en'], core.spk['en'] = item['prompt'], item['spk']
        torch.cuda.synchronize()
        start = perf_counter()
        original_mel, original_pcm = render(core, engine, item, False)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        original_pin = save_audio(args.out / 'approved' / 'audio' / f'{name}.wav', original_pcm)
        if original_pin != digest(args.source_fit / 'before' / f'{name}.wav'):
            raise ValueError(f'Approved actual baseline changed: {name}')
        original_identity, original_phones = identity(speaker, original_pcm), posterior(phones, original_pcm)
        # Verify that the common overlap implementation really represents the
        # original solver when it commits the full packet with zero preview.
        if not results:
            zero = overlap_mels(engine, core, item['mu'], 16, 0)
            if not torch.equal(zero, original_mel):
                raise ValueError('Zero-preview overlap path differs from the original native E2 output')
        source = pcm16(Path(row['source']), row['source_sha256'])
        tokens = teacher.tokens(row['text'])
        arms = {}
        for arm, (stride, preview) in ARMS.items():
            if arm == 'approved':
                mel, audio, render_s = original_mel, original_pcm, elapsed
            else:
                torch.manual_seed(int(row['source_sha256'][:8], 16))
                torch.cuda.synchronize()
                start = perf_counter()
                mel = overlap_mels(engine, core, item['mu'], stride, preview)
                audio = render_native_source(core.hift, mel, item['windows'], pitch_reference=mel)
                torch.cuda.synchronize()
                render_s = perf_counter() - start
            if mel.shape != original_mel.shape or audio.numel() != original_pcm.numel():
                raise ValueError('Overlap context changed native speech frame or PCM clock')
            dest = args.out / arm / 'audio' / f'{name}.wav'
            pin = original_pin if arm == 'approved' else save_audio(dest, audio)
            features = args.out / arm / 'features' / f'{name}.safetensors'
            save_file({'mel': mel.detach().cpu().contiguous()}, str(features))
            logit = teacher.logits(actual_pcm(audio))
            decoded = teacher.decoded(logit)
            edits, count = word_error_counts(row['text'], decoded)
            arms[arm] = {'file': str(dest), 'sha256': pin, 'mel_file': str(features), 'mel_sha256': digest(features),
                'samples': audio.numel(), 'phase': phase_bands(pcm16(dest, pin)), 'render_s': render_s,
                'approved_identity': float(identity(speaker, audio) @ original_identity),
                'approved_phone_kl': float(retention_kl(posterior(phones, audio), original_phones)),
                'teacher_ctc': float(teacher.loss(logit, tokens)), 'decoded': decoded, 'edits': edits, 'words': count}
        results.append({'id': name, 'kind': row['kind'], 'mode': row['mode'], 'source_sha256': row['source_sha256'],
            'source_phase': phase_bands(source), 'arms': arms})
        print(f'case {len(results)}/{len(registration["rows"])} {name}', flush=True)
    write_json(args.out / 'result.json', {'scope': 'Actual fitting-only native E2 overlap-save geometry comparison. Same original approved weights, absolute speech feature/noise clock and past context; solve 16-frame blocks and commit only 8 or4 with remaining preview. Original HiFT output clock and own pitch preserved. Measure all three potential artifact periods, original speaker and training-only recognizer on genuine fitting samples. Offline render times; no live deployment.',
        'registration_sha256': args.plan_sha256, 'teacher_evidence_sha256': digest(args.teacher / 'evidence.sha256'),
        'geometry': ARMS, 'summary': pooled(results), 'rows': results})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('source-fit', 'teacher', 'targets', 'out', 'model', 'audit', 'upstream', 'speaker-teacher', 'speaker-manifest', 'phones'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--plan-sha256', required=True)
    cli.add_argument('--gpu', required=True)
    cli.add_argument('--memory-mib', type=int, required=True)
    run(cli.parse_args())
