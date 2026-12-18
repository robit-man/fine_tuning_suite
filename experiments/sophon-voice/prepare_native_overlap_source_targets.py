"""Build authentic source-concordant low-band targets from paired native overlap solves."""

from argparse import ArgumentParser
from pathlib import Path
from collections import defaultdict
from statistics import median
from time import perf_counter
import os

import torch
from safetensors.torch import load_file, save_file
from torchaudio.functional import melscale_fbanks

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from compare_provider_packet_phase import BANDS, vector_summary
from fit_native_e2_acoustic_retention import identity
from fit_native_e2_packet_phase_retention import core_for, make_item, render, save_audio, wave_payload
from fit_native_e2_true_transcript import actual_pcm
from native_hift_replay import pcm16_bytes
from native_hift_source import render_native_source
from native_phone_supervision import posterior, retention_kl
from prepare_native_e2_transcript_teacher import TranscriptTeacher
from probe_native_e2_overlap_context import PERIODS, phase_bands, phase_residual
from score_e2_word_progress import verify_manifest
from training_suite.evals.transcription import word_error_counts


ARMS = ('source-concordant-300', 'source-concordant-600')


def mel(item, key='mel', device='cpu'):
    path = Path(item['mel_file'])
    if digest(path) != item['mel_sha256']:
        raise ValueError('Actual native overlap mel changed')
    return load_file(path, device=device)[key].reshape(1, 80, -1).float()


def prepare(args):
    overlap = args.overlap
    verify_manifest(overlap / 'evidence.sha256')
    registration = read_pinned(overlap / 'registration.json', digest(overlap / 'registration.json'))
    actual = read_pinned(overlap / 'result.json', digest(overlap / 'result.json'))
    targets = read_pinned(args.targets, registration['gain_targets_sha256'])
    originals = {row['id']: row for row in targets['rows']}
    renders = {row['id']: row for row in actual['rows']}
    if actual['registration_sha256'] != digest(overlap / 'registration.json') or len(renders) != len(registration['rows']):
        raise ValueError('Complete fitting-only overlap geometry evidence is required')
    # Exact configuration of the audited native source mel extractor. Use
    # the original Slaney filter peaks to select the physically measured
    # bands and their first-order harmonics, not particular words or cues.
    bank = melscale_fbanks(n_freqs=961, f_min=0., f_max=12000., n_mels=80, sample_rate=24000,
                          mel_scale='slaney', norm='slaney').T
    centers = bank.argmax(dim=1).float() * 12.5
    masks = {arm: (centers <= cutoff).reshape(1, 80, 1) for arm, cutoff in zip(ARMS, (300., 600.), strict=True)}
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    (args.out / 'features').mkdir()
    rows = []
    for row in registration['rows']:
        key = row['id']
        if row['partition'] != 'fit':
            raise ValueError('Protected source entered overlap target construction')
        measured = renders[key]
        original = mel(measured['arms']['approved'])
        item = originals[key]
        path = Path(item['feature_file'])
        if (digest(path) != item['feature_sha256'] or item['source_sha256'] != row['source_sha256']
                or item['target_sha256'] != row['target_sha256']):
            raise ValueError('Original authentic measured source target changed')
        if row['mode'] == 'same-voice':
            gold = load_file(path)['gain_aware_mel'].float()
        else:
            gold = original
        short = mel(measured['arms']['commit8-preview8'])
        shorter = mel(measured['arms']['commit4-preview12'])
        if (short.shape != original.shape or shorter.shape != original.shape or gold.shape != original.shape
                or not all(torch.isfinite(value).all() for value in (original, short, shorter, gold))):
            raise ValueError('Original measured speech conditioning clock changed')
        delta_a, delta_b, authentic = short - original, shorter - original, gold - original
        # Both independently shifted contexts must move toward the genuine
        # measured source at each native frame. Use only their common amount,
        # bounded by the authentic source error. No held waveform involved.
        agreement = (delta_a * authentic > 0.) & (delta_b * authentic > 0.)
        common = authentic.sign() * torch.minimum(torch.minimum(delta_a.abs(), delta_b.abs()), authentic.abs()) * agreement
        output, statistics = {'approved': original.contiguous()}, {}
        for arm, mask in masks.items():
            candidate = original + common * mask
            if not torch.equal(candidate[:, ~mask.flatten()], original[:, ~mask.flatten()]):
                raise ValueError('Unselected original mel channels changed')
            before = (original - gold).square().mean()
            after = (candidate - gold).square().mean()
            if after > before + 1e-7:
                raise ValueError('Source-concordant target moved away from authentic measurement')
            output[arm] = candidate.contiguous()
            statistics[arm] = {'selected_channels': int(mask.sum()), 'changed_elements': int((candidate != original).sum()),
                'mel_mse_before': float(before), 'mel_mse_after': float(after),
                'max_abs_change': float((candidate - original).abs().max())}
        dest = args.out / 'features' / f'{key}.safetensors'
        save_file(output, str(dest))
        rows.append({'id': key, 'mode': row['mode'], 'kind': row['kind'], 'source_sha256': row['source_sha256'],
            'target_feature_sha256': item['feature_sha256'], 'overlap_approved_sha256': measured['arms']['approved']['sha256'],
            'file': str(dest), 'sha256': digest(dest), 'statistics': statistics})
    report = {'scope': 'Actual fitting-only measured source-concordant low-band targets. Original approved and both actual overlap mel directions plus measured gain-aware authentic source. Intersect signed displacement toward source, bounded by their respective amounts. All high channels and original whole native default rehearsal remain exact. Actual emitted qualification separate.',
              'registration_sha256': digest(overlap / 'registration.json'), 'overlap_evidence_sha256': digest(overlap / 'evidence.sha256'),
              'gain_targets_sha256': registration['gain_targets_sha256'], 'centers_hz': centers.tolist(), 'cases': len(rows), 'rows': rows}
    write_json(args.out / 'targets.json', report)
    directed = [row for row in rows if row['mode'] == 'same-voice']
    print({'cases': len(rows), 'same_voice': len(directed), 'native_rehearsal': len(rows)-len(directed),
        'targets': {arm: {'channels': int(mask.sum()), 'changed_examples': sum(row['statistics'][arm]['changed_elements'] > 0 for row in directed),
                         'median_improvement_mse': median(row['statistics'][arm]['mel_mse_before']-row['statistics'][arm]['mel_mse_after'] for row in directed)} for arm, mask in masks.items()}}, flush=True)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['kind']].append(row)
    summary = {}
    for kind, items in groups.items():
        summary[kind] = {}
        for arm in ('approved', *ARMS):
            takes = [row['arms'][arm] for row in items]
            value = {'cases': len(takes), 'edits': sum(row['edits'] for row in takes),
                'exact': sum(row['edits'] == 0 for row in takes), 'paired_identity_ge_98': sum(row['approved_identity'] >= .98 for row in takes),
                'nonregressing_words': sum(row['arms'][arm]['edits'] <= row['arms']['approved']['edits'] for row in items), 'bands': {}}
            for band in BANDS:
                value['bands'][band] = {}
                for period in map(str, PERIODS):
                    pairs = [(row['source_phase'][band][period], row['arms'][arm]['phase'][band][period]) for row in items]
                    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
                    measured = vector_summary([phase_residual(a, b) for a, b in pairs])
                    if measured['count']:
                        measured['coherent_phase_ms'] *= int(period) / PERIODS[0]
                    value['bands'][band][period] = measured
            summary[kind][arm] = value
    return summary


@torch.no_grad()
def capture(args):
    verify_manifest(args.overlap / 'evidence.sha256')
    verify_manifest(args.source_fit / 'evidence.sha256')
    verify_manifest(args.teacher / 'evidence.sha256')
    plan = read_pinned(args.out / 'targets.json', args.targets_sha256)
    if digest(args.overlap / 'evidence.sha256') != plan['overlap_evidence_sha256']:
        raise ValueError('Original overlap geometry evidence changed')
    registration = read_pinned(args.overlap / 'registration.json', plan['registration_sha256'])
    prior = read_pinned(args.overlap / 'result.json', digest(args.overlap / 'result.json'))
    original = read_pinned(args.targets, plan['gain_targets_sha256'])
    targets = {row['id']: row for row in original['rows']}
    references = {row['id']: row for row in prior['rows']}
    prepared = {row['id']: row for row in plan['rows']}
    core, engine, speaker, phones, anchors = core_for(args)
    teacher = TranscriptTeacher(args.teacher, 'cuda')
    write_json(args.out / 'ready.json', {'gpu': args.gpu, 'pid': os.getpid(), 'cases': len(registration['rows'])})
    for arm in ARMS:
        (args.out / arm / 'audio').mkdir(parents=True)
    results = []
    for row in registration['rows']:
        key = row['id']
        reference = references[key]
        approved = reference['arms']['approved']
        arms = {'approved': approved}
        file = Path(prepared[key]['file'])
        if digest(file) != prepared[key]['sha256'] or digest(Path(approved['file'])) != approved['sha256']:
            raise ValueError('Registered source-concordant or original approved feature changed')
        features = load_file(file, device='cuda')
        if row['mode'] != 'same-voice':
            for arm in ARMS:
                if not torch.equal(features[arm], features['approved']):
                    raise ValueError('Original native rehearsal was changed in source-concordant target')
                arms[arm] = {**approved, 'exact_approved_reuse': True}
        else:
            item = make_item(row, targets[key], core, engine, anchors, speaker, phones)
            original_mel, original_pcm = render(core, engine, item, False)
            if not torch.equal(original_mel, features['approved']):
                raise ValueError('Actual approved baseline mel differs from prepared fitting target')
            if pcm16_bytes(original_pcm) != wave_payload(Path(approved['file'])):
                raise ValueError('Original actual approved waveform replay differs')
            original_identity, original_phones = identity(speaker, original_pcm), posterior(phones, original_pcm)
            tokens = teacher.tokens(row['text'])
            for arm in ARMS:
                torch.manual_seed(int(row['source_sha256'][:8], 16))
                torch.cuda.synchronize()
                start = perf_counter()
                target = features[arm]
                audio = render_native_source(core.hift, target, item['windows'], pitch_reference=target)
                torch.cuda.synchronize()
                render_s = perf_counter() - start
                if audio.numel() != original_pcm.numel():
                    raise ValueError('Source-concordant mel changed original PCM clock')
                dest = args.out / arm / 'audio' / f'{key}.wav'
                pin = save_audio(dest, audio)
                logits = teacher.logits(actual_pcm(audio))
                decoded = teacher.decoded(logits)
                edits, count = word_error_counts(row['text'], decoded)
                arms[arm] = {'file': str(dest), 'sha256': pin, 'samples': audio.numel(), 'render_s': render_s,
                    'phase': phase_bands(pcm16(dest, pin)), 'approved_identity': float(identity(speaker, audio) @ original_identity),
                    'approved_phone_kl': float(retention_kl(posterior(phones, audio), original_phones)),
                    'teacher_ctc': float(teacher.loss(logits, tokens)), 'decoded': decoded, 'edits': edits, 'words': count}
        results.append({'id': key, 'kind': row['kind'], 'mode': row['mode'], 'source_phase': reference['source_phase'], 'arms': arms})
        print(f'case {len(results)}/{len(registration["rows"])} {key}', flush=True)
    write_json(args.out / 'result.json', {'scope': 'Actual original native HiFT own-pitch waveform replay of authentic source-concordant low-band overlap targets. Same original approved E2 mel clock, native rehearsal exact PCM reuse, original speaker and training-only transcript measurements plus all three artifact periods. Fitting-only, requires independent held qualification and shared native weight training.',
        'targets_sha256': args.targets_sha256, 'registration_sha256': plan['registration_sha256'], 'summary': summarize(results), 'rows': results})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('prepare', 'capture'))
    for name in ('overlap', 'targets', 'out', 'source-fit', 'teacher', 'model', 'audit', 'upstream', 'speaker-teacher', 'speaker-manifest', 'phones'):
        cli.add_argument('--'+name, type=Path, required=name in ('overlap', 'targets', 'out'))
    cli.add_argument('--targets-sha256')
    cli.add_argument('--gpu')
    cli.add_argument('--memory-mib', type=int)
    args = cli.parse_args()
    prepare(args) if args.mode == 'prepare' else capture(args)
