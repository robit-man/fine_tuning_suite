"""Fit approved native E2 with actual written-source transcript gradients and voice retention."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import os

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from audit_opening_breath import digest, read_pinned, write_json
from compare_provider_packet_phase import BANDS
from fit_native_e2_acoustic_retention import checkpoint_weights, identity
from fit_native_e2_coherent_phase import direction, result_values, summary
from fit_native_e2_packet_phase_retention import core_for, make_item, render, save_audio, wave_payload
from fit_native_e2_projected_rehearsal_pilot import combine_gradients
from fit_native_e2_supervised_flow import SEED, install
from native_hift_replay import pcm16_bytes
from native_phone_supervision import posterior, retention_kl
from prepare_native_e2_gain_targets import level_loss, speech_packet_power
from prepare_native_e2_transcript_teacher import TranscriptTeacher
from score_e2_word_progress import verify_manifest
from training_suite.evals.transcription import word_error_counts
from training_suite.training.sophon_voice.native_packet_phase_loss import packet_phase_vector


def actual_pcm(audio):
    return torch.trunc(audio.detach().float().clamp(-1., 1.) * 32767.) / 32768.


def losses(core, engine, item, stock, speaker, phones, teacher, gradient):
    mel, audio = render(core, engine, item, gradient)
    if gradient:
        embedding = checkpoint(identity, speaker, audio, use_reentrant=False)
        phone = checkpoint(posterior, phones, audio, use_reentrant=False)
    else:
        embedding, phone = identity(speaker, audio), posterior(phones, audio)
    stock_identity = embedding @ stock['identity']
    stock_phone = retention_kl(phone, stock['phones'])
    mel_error = F.mse_loss(mel, stock['mel'])
    transition = F.l1_loss(mel.diff(dim=-1), stock['mel'].diff(dim=-1))
    level = level_loss(audio, stock['power'])
    phase_values = {}
    phase_guard = []
    for name, limits in BANDS.items():
        if name in stock['approved_phase']:
            observed = packet_phase_vector(audio, limits)
            if observed is None:
                raise ValueError('Candidate lost original native phase support')
            phase_values[name] = observed
            phase_guard.append(F.smooth_l1_loss(observed, stock['approved_phase'][name]))
    guard = mel_error + .5 * transition + 2. * level + 3. * (1. - stock_identity) + .125 * stock_phone
    if phase_guard:
        guard = guard + .25 * torch.stack(phase_guard).mean()
    transcript = None
    primary = audio.sum() * 0.
    if gradient and stock['directed']:
        # Differentiate the separately trained recognizer at the actual PCM
        # values. Free its activations prior to the native waveform backward.
        pulse = actual_pcm(audio).requires_grad_(True)
        logits = teacher.logits(pulse)
        lexical = teacher.loss(logits, stock['tokens'])
        signal, = torch.autograd.grad(lexical, pulse)
        if not torch.isfinite(signal).all():
            raise ValueError('Nonfinite true transcript teacher waveform gradient')
        transcript = float(lexical.detach())
        primary = (audio * signal.detach()).sum()
        del pulse, logits, lexical, signal
    record = {'stock_mel': mel_error, 'stock_transition': transition, 'stock_level': level,
        'stock_identity': stock_identity, 'stock_phone': stock_phone, 'source_identity': embedding @ item['identity'],
        'source_phone': retention_kl(phone, item['phones']), 'guard': guard}
    result = result_values(item['row']['id'], record, phase_values, stock)
    result.update(directed=stock['directed'], transcript_ctc=transcript)
    if not gradient:
        logits = teacher.logits(actual_pcm(audio))
        decoded = teacher.decoded(logits)
        edits, count = word_error_counts(item['row']['text'], decoded)
        result.update(decoded=decoded, edits=edits, words=count,
                      transcript_ctc=float(teacher.loss(logits, stock['tokens'])))
    return primary, guard, result, audio


@torch.no_grad()
def evaluate(core, engine, items, stocks, speaker, phones, teacher, label, output=None):
    rows = []
    for key, item in items.items():
        _, _, result, audio = losses(core, engine, item, stocks[key], speaker, phones, teacher, False)
        if output is not None:
            result['pcm_sha256'] = save_audio(output / f'{key}.wav', audio)
        rows.append(result)
        print(f'validate {label} {len(rows)}/{len(items)} {key} edits={result["edits"]}', flush=True)
    return rows


def score(rows):
    values = summary(rows)
    directed = [row for row in rows if row['directed']]
    values.update(directed=len(directed), transcript_ctc=sum(row['transcript_ctc'] for row in directed) / len(directed),
                  exact=sum(row['edits'] == 0 for row in rows), directed_exact=sum(row['edits'] == 0 for row in directed),
                  edits=sum(row['edits'] for row in rows), directed_edits=sum(row['edits'] for row in directed))
    return values


def guards(rows, baseline, original, best):
    measured = score(rows)
    reference = {row['id']: row for row in baseline}
    return {
        'true_source_transcript_loss_improved': measured['transcript_ctc'] < best['transcript_ctc'],
        'no_original_case_edit_regression': all(row['edits'] <= reference[row['id']]['edits'] for row in rows),
        'all_approved_speaker_identity_retained': measured['stock_identity_ge_98'] == len(rows),
        # The independent phase metric's verified differentiable approximation
        # error is at most 0.280 dB. Keep both coherent populations within it.
        'no_coherent_packet_phase_regression': all(measured['bands'][band]['coherent_residual_amplitude_db'] <=
            original['bands'][band]['coherent_residual_amplitude_db'] + .28 for band in BANDS),
    }


def fit(args):
    verify_manifest(args.source_fit / 'evidence.sha256')
    verify_manifest(args.teacher / 'evidence.sha256')
    registration = read_pinned(args.out / 'registration.json', args.plan_sha256)
    measurements = read_pinned(args.teacher / 'measurement.json', digest(args.teacher / 'measurement.json'))
    prior = read_pinned(args.source_fit / 'fit.json', digest(args.source_fit / 'fit.json'))
    if (measurements['registration_sha256'] != args.plan_sha256 or prior['plan_sha256'] != args.plan_sha256
            or prior['audit_sha256'] != digest(args.audit) or measurements['teacher_sha256'] != digest(args.teacher / 'teacher.json')
            or any(row['partition'] != 'fit' for row in registration['rows'])):
        raise ValueError('Actual fitting transcript supervision registration changed')
    measured = {row['id']: row for row in measurements['rows']}
    directed = {row['id'] for row in measurements['rows'] if row['mode'] == 'same-voice' and row['true_source_exact']}
    if not directed or set(measured) != {row['id'] for row in registration['rows']}:
        raise ValueError('No authentic transcript-supported fitting source or incomplete measurement')
    targets = read_pinned(args.targets, registration['gain_targets_sha256'])
    target_by_id = {row['id']: row for row in targets['rows']}
    core, engine, speaker, phones, anchors = core_for(args)
    teacher = TranscriptTeacher(args.teacher, 'cuda')
    write_json(args.out / 'ready.json', {'gpu': args.gpu, 'pid': os.getpid(), 'groups': len(registration['groups']),
        'directed': len(directed), 'stage': 'native_and_frozen_transcript_models_resident'})
    (args.out / 'before').mkdir()
    (args.out / 'after').mkdir()
    (args.out / 'epochs').mkdir()
    stocks, items = {}, {}
    for row in registration['rows']:
        key = row['id']
        item = make_item(row, target_by_id[key], core, engine, anchors, speaker, phones)
        with torch.no_grad():
            mel, audio = render(core, engine, item, False)
            original_pin = save_audio(args.out / 'before' / f'{key}.wav', audio)
            if original_pin != measured[key]['arms']['approved']['sha256'] or original_pin != digest(args.source_fit / 'before' / f'{key}.wav'):
                raise ValueError(f'Exact original approved waveform changed in transcript fit: {key}')
            approved_phase, source_phase = {}, {}
            if row['mode'] == 'same-voice':
                for name, limits in BANDS.items():
                    actual = packet_phase_vector(audio, limits)
                    authentic = packet_phase_vector(item['source_wave'], limits)
                    if actual is not None and authentic is not None:
                        approved_phase[name], source_phase[name] = actual, authentic
            stocks[key] = {'mel': mel.detach(), 'identity': identity(speaker, audio), 'phones': posterior(phones, audio),
                'power': speech_packet_power(audio).detach(), 'approved_phase': approved_phase, 'source_phase': source_phase,
                'tokens': teacher.tokens(row['text']), 'directed': key in directed}
        items[key] = item
        print(f'prepare {len(items)}/{len(registration["rows"])} {key}', flush=True)
    adapters = install(core.dec.estimator)
    parameters = [parameter for module in adapters.values() for parameter in (module.down.weight, module.up.weight)]
    first = registration['rows'][0]['id']
    with torch.no_grad():
        mel, audio = render(core, engine, items[first], False)
        if not torch.equal(mel, stocks[first]['mel']) or pcm16_bytes(audio) != wave_payload(args.out / 'before' / f'{first}.wav'):
            raise ValueError('Zero true-transcript adapter changed exact original PCM')
    write_json(args.out / 'zero-check.json', {'gpu': args.gpu, 'id': first, 'zero_exact': True})
    before = evaluate(core, engine, items, stocks, speaker, phones, teacher, 'reference')
    original, best = score(before), score(before)
    if original['stock_identity_ge_98'] != len(items):
        raise ValueError('Original approved fitting voice identity must be retained')
    torch.manual_seed(SEED)
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=.0001, foreach=False)
    n = len(registration['groups'])
    total = n * args.epochs
    attempted, accepted, history = 0, 0, []
    for epoch in range(args.epochs):
        saved = [parameter.detach().clone() for parameter in parameters]
        state = deepcopy(optimizer.state_dict())
        rate = optimizer.param_groups[0]['lr']
        records = []
        for group in registration['groups']:
            directions, group_rows = [], []
            for key in group:
                primary, guard, result, _ = losses(core, engine, items[key], stocks[key], speaker, phones, teacher, True)
                update, dot = direction(primary, guard, parameters, stocks[key]['directed'])
                directions.append(update)
                group_rows.append({**result, 'guard_dot': dot})
            combined, rehearsal_dot = combine_gradients(directions[:3], directions[3], True)
            optimizer.zero_grad(set_to_none=True)
            offset = 0
            for parameter in parameters:
                count = parameter.numel()
                parameter.grad = combined[offset:offset + count].reshape_as(parameter).clone()
                offset += count
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            attempted += 1
            records.append({'update': attempted, 'source_rehearsal_dot': rehearsal_dot, 'rows': group_rows})
            print(f'group {attempted}/{total} transcript_supported={sum(row["directed"] for row in group_rows)}', flush=True)
        evaluated = evaluate(core, engine, items, stocks, speaker, phones, teacher, f'epoch-{epoch+1}')
        result = guards(evaluated, before, original, best)
        observed = score(evaluated)
        if all(result.values()):
            best = observed
            accepted += n
        else:
            with torch.no_grad():
                for parameter, value in zip(parameters, saved, strict=True):
                    parameter.copy_(value)
            optimizer.load_state_dict(state)
            for group in optimizer.param_groups:
                group['lr'] = max(1e-6, rate * .5)
        record = {'epoch': epoch + 1, 'rate': rate, 'accepted': all(result.values()), 'gates': result, 'actual_summary': observed}
        write_json(args.out / 'epochs' / f'epoch-{epoch+1}.json', {**record, 'actual_updates': records, 'actual_validation': evaluated})
        history.append(record)
        print(f'epoch {epoch+1}/{args.epochs} accepted={record["accepted"]} edits={observed["edits"]} true CTC={observed["transcript_ctc"]:.5f}', flush=True)
    after = evaluate(core, engine, items, stocks, speaker, phones, teacher, 'final', args.out / 'after')
    final = score(after)
    result = guards(after, before, original, original)
    result['nonzero_accepted_updates'] = accepted > 0
    path = args.out / 'transcript-retention.safetensors'
    checkpoint_weights(adapters, path)
    write_json(args.out / 'fit.json', {'scope': 'Actual native E2 LoRA on the approved acoustic model using independent HuBERT true-transcript CTC on authentic source-supported fitting speech. Exact original PCM, original speaker, phones, level, native mel and packet phase rehearsal, transactional full-fitting-epoch rollback. Independent external word, voice, physical and perceptual held qualification required.',
        'plan_sha256': args.plan_sha256, 'audit_sha256': digest(args.audit), 'teacher_evidence_sha256': digest(args.teacher / 'evidence.sha256'),
        'checkpoint_sha256': digest(path), 'zero_exact': True, 'groups': n, 'attempted_updates': attempted, 'accepted_updates': accepted,
        'fitting_gates': result, 'summary': {'before': original, 'after': final}, 'history': history, 'before': before, 'after': after})
    print({'before': original, 'after': final, 'attempted_updates': attempted, 'accepted_updates': accepted, 'fitting_gates': result}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('source-fit', 'teacher', 'targets', 'out', 'model', 'audit', 'upstream', 'speaker-teacher', 'speaker-manifest', 'phones'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--plan-sha256', required=True)
    cli.add_argument('--gpu', required=True)
    cli.add_argument('--memory-mib', type=int, required=True)
    cli.add_argument('--learning-rate', type=float, default=.000025)
    cli.add_argument('--epochs', type=int, default=3)
    fit(cli.parse_args())
