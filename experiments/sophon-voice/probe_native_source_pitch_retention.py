"""Measure a source-concordant mel displacement and native pitch retention separately."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
import os

import torch
from safetensors.torch import load_file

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


GEOMETRIES = {'quarter-own': [.25, False], 'quarter-retained': [.25, True],
              'half-own': [.5, False], 'half-retained': [.5, True]}


def register(args):
    verify_manifest(args.source_targets / 'evidence.sha256')
    verify_manifest(args.overlap / 'evidence.sha256')
    source = args.source_targets / 'targets.json'
    targets = read_pinned(source, digest(source))
    registration = read_pinned(args.overlap / 'registration.json', targets['registration_sha256'])
    if len(targets['rows']) != len(registration['rows']) or any(row['partition'] != 'fit' for row in registration['rows']):
        raise ValueError('Require complete original fitting-only roster')
    plan = {'scope': 'Prospective complete fitting-only factorial acoustic comparison. Use one-quarter or one-half of the source-concordant first seven mel-channel displacement; compare own native F0 inference to exact original pitch reference. Original native HiFT clock and stochastic seed retained. Fixed pitch is an architectural diagnostic, and shared weight training/held qualification follow.',
            'overlap_evidence_sha256': digest(args.overlap / 'evidence.sha256'),
            'source_evidence_sha256': digest(args.source_targets / 'evidence.sha256'),
            'targets_sha256': digest(source), 'registration_sha256': targets['registration_sha256'],
            'gain_targets_sha256': targets['gain_targets_sha256'], 'geometries': GEOMETRIES,
            'rows': [row['id'] for row in registration['rows']],
            'new_pcm': sum(row['mode'] == 'same-voice' for row in registration['rows']) * len(GEOMETRIES)}
    args.out.mkdir(mode=0o700, exist_ok=True)
    path = args.out / 'registration.json'
    if path.exists():
        if read_pinned(path, digest(path)) != plan:
            raise ValueError('Source pitch diagnostic registration changed')
    else:
        write_json(path, plan)
    print({'cases': len(plan['rows']), 'new_pcm': plan['new_pcm']}, flush=True)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['kind']].append(row)
    summary = {}
    for kind, items in groups.items():
        summary[kind] = {}
        for arm in ('approved', *GEOMETRIES):
            takes = [row['arms'][arm] for row in items]
            value = {'cases': len(takes), 'edits': sum(row['edits'] for row in takes),
                     'paired_identity_ge_98': sum(row['approved_identity'] >= .98 for row in takes),
                     'median_identity': median(row['approved_identity'] for row in takes),
                     'nonregressing_words': sum(row['arms'][arm]['edits'] <= row['arms']['approved']['edits'] for row in items),
                     'median_pitch_abs_hz': median(row.get('pitch_abs_hz', 0.) for row in takes), 'bands': {}}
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
    plan = read_pinned(args.out / 'registration.json', args.plan_sha256)
    if plan['geometries'] != GEOMETRIES:
        raise ValueError('Registered source pitch geometries changed')
    for root, key in ((args.source_targets, 'source_evidence_sha256'), (args.overlap, 'overlap_evidence_sha256')):
        verify_manifest(root / 'evidence.sha256')
        if digest(root / 'evidence.sha256') != plan[key]:
            raise ValueError('Registered original acoustic evidence changed')
    verify_manifest(args.source_fit / 'evidence.sha256')
    verify_manifest(args.teacher / 'evidence.sha256')
    targets = read_pinned(args.source_targets / 'targets.json', plan['targets_sha256'])
    registration = read_pinned(args.overlap / 'registration.json', plan['registration_sha256'])
    prior = read_pinned(args.source_targets / 'result.json', digest(args.source_targets / 'result.json'))
    original = read_pinned(args.targets, plan['gain_targets_sha256'])
    if [row['id'] for row in registration['rows']] != plan['rows']:
        raise ValueError('Original fitting roster changed')
    measured = {row['id']: row for row in prior['rows']}
    prepared = {row['id']: row for row in targets['rows']}
    references = {row['id']: row for row in original['rows']}
    core, engine, speaker, phones, anchors = core_for(args)
    teacher = TranscriptTeacher(args.teacher, 'cuda')
    write_json(args.out / 'ready.json', {'gpu': args.gpu, 'pid': os.getpid(), 'cases': len(plan['rows'])})
    for arm in GEOMETRIES:
        (args.out / arm / 'audio').mkdir(parents=True)
    results = []
    for row in registration['rows']:
        name = row['id']
        reference = measured[name]
        approved = reference['arms']['approved']
        feature_file = Path(prepared[name]['file'])
        if digest(feature_file) != prepared[name]['sha256'] or digest(Path(approved['file'])) != approved['sha256']:
            raise ValueError('Prepared target or exact original waveform changed')
        features = load_file(feature_file, device='cuda')
        base = features['approved']
        delta = features['source-concordant-300'] - base
        arms = {'approved': approved}
        if row['mode'] != 'same-voice':
            if bool(delta.any()):
                raise ValueError('Native default rehearsal target changed')
            for arm in GEOMETRIES:
                arms[arm] = {**approved, 'exact_approved_reuse': True}
        else:
            item = make_item(row, references[name], core, engine, anchors, speaker, phones)
            original_mel, original_pcm = render(core, engine, item, False)
            if not torch.equal(base, original_mel) or pcm16_bytes(original_pcm) != wave_payload(Path(approved['file'])):
                raise ValueError('Actual original native render changed')
            original_identity, original_phone = identity(speaker, original_pcm), posterior(phones, original_pcm)
            seed = int(row['source_sha256'][:8], 16)
            tokens = teacher.tokens(row['text'])
            pitches = []
            torch.manual_seed(seed)
            check = render_native_source(core.hift, base, item['windows'], pitch_reference=base,
                                         observe_pitch=lambda _, pitch: pitches.append(pitch.detach().flatten()))
            if pcm16_bytes(check) != pcm16_bytes(original_pcm):
                raise ValueError('Original pitch replay changed native PCM')
            original_pitch = torch.cat(pitches)
            for arm, (fraction, retain) in GEOMETRIES.items():
                target = base + fraction * delta
                actual_pitch = []
                torch.manual_seed(seed)
                torch.cuda.synchronize()
                started = perf_counter()
                audio = render_native_source(core.hift, target, item['windows'], pitch_reference=base if retain else target,
                                             observe_pitch=lambda _, pitch: actual_pitch.append(pitch.detach().flatten()))
                torch.cuda.synchronize()
                elapsed = perf_counter() - started
                pitch = torch.cat(actual_pitch)
                if audio.numel() != original_pcm.numel() or pitch.shape != original_pitch.shape:
                    raise ValueError('Acoustic diagnostic changed original native sample clock')
                if retain and not torch.equal(pitch, original_pitch):
                    raise ValueError('Original pitch retention diagnostic changed pitch')
                path = args.out / arm / 'audio' / f'{name}.wav'
                pin = save_audio(path, audio)
                logits = teacher.logits(actual_pcm(audio))
                transcript = teacher.decoded(logits)
                edits, count = word_error_counts(row['text'], transcript)
                arms[arm] = {'file': str(path), 'sha256': pin, 'samples': audio.numel(), 'render_s': elapsed,
                             'pitch_abs_hz': float((pitch-original_pitch).abs().mean()),
                             'phase': phase_bands(pcm16(path, pin)), 'approved_identity': float(identity(speaker, audio) @ original_identity),
                             'approved_phone_kl': float(retention_kl(posterior(phones, audio), original_phone)),
                             'teacher_ctc': float(teacher.loss(logits, tokens)), 'decoded': transcript, 'edits': edits, 'words': count}
        results.append({'id': name, 'kind': row['kind'], 'mode': row['mode'], 'source_phase': reference['source_phase'], 'arms': arms})
        print(f'case {len(results)}/{len(plan["rows"])} {name}', flush=True)
    write_json(args.out / 'result.json', {'scope': plan['scope'], 'registration_sha256': args.plan_sha256,
               'summary': summarize(results), 'rows': results})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'capture'))
    for name in ('source-targets', 'overlap', 'out', 'targets', 'source-fit', 'teacher', 'model', 'audit', 'upstream',
                 'speaker-teacher', 'speaker-manifest', 'phones'):
        cli.add_argument('--'+name, type=Path, required=name in ('source-targets', 'overlap', 'out'))
    cli.add_argument('--plan-sha256')
    cli.add_argument('--gpu')
    cli.add_argument('--memory-mib', type=int)
    args = cli.parse_args()
    (register if args.mode == 'register' else capture)(args)
