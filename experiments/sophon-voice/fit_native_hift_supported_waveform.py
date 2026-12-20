"""Train native waveform corrections with source-bandwidth and per-case retention."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import os

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_hift_waveform_balanced import combined_descent
from fit_native_hift_waveform_texture import BANDS, feature_metrics, speech_spectrum
from score_e2_word_progress import verify_manifest
from training_suite.evals.transcription import word_error_counts
from training_suite.training.sophon_voice.native_band_harmonicity import band_harmonicity
from training_suite.training.sophon_voice.native_hift_context import NativeHiFTContextCorrection, NativeHiFTContextInput
from training_suite.training.sophon_voice.native_packet_phase_loss import packet_phase_vector
from training_suite.training.sophon_voice.native_supported_texture import supported_texture_losses
from training_suite.training.sophon_voice.native_texture_loss import periodic_correlation


def register(args):
    for root in (args.previous, args.supported, args.audit, args.teacher, args.qualification):
        verify_manifest(root / 'evidence.sha256')
    prior = read_pinned(args.previous / 'registration.json', digest(args.previous / 'registration.json'))
    trained = read_pinned(args.previous / 'fit.json', digest(args.previous / 'fit.json'))
    decision = read_pinned(args.qualification / 'decision.json', digest(args.qualification / 'decision.json'))
    support = read_pinned(args.supported / 'targets.json', digest(args.supported / 'targets.json'))
    audit = read_pinned(args.audit / 'objective-audit.json', digest(args.audit / 'objective-audit.json'))
    capture = read_pinned(args.qualification / 'capture.json', digest(args.qualification / 'capture.json'))
    if (trained['registration_sha256'] != digest(args.previous / 'registration.json')
            or trained['checkpoint_sha256'] != digest(args.previous / 'context-correction.safetensors')
            or decision['checkpoint_sha256'] != trained['checkpoint_sha256']
            or decision['capture_sha256'] != digest(args.qualification / 'capture.json')
            or audit['render_evidence_sha256'] != digest(args.qualification / 'render-evidence.sha256')
            or support['texture_evidence_sha256'] != prior['texture_evidence_sha256']
            or capture['original_pcm_exact'] != len(prior['rows'])
            or {r['id'] for r in support['rows']} != {r['id'] for r in prior['rows']}
            or any(row['partition'] != 'fit' for row in prior['rows'])):
        raise ValueError('Prior actual native waveform, source bandwidth or full fitting result changed')
    registration = {**prior, 'scope': 'Actual full-corpus native waveform fit from the learned context trunk with exact zero output. '
                    'Match genuine supported source frequencies and retain original output spectrum where source recording '
                    'bandwidth is absent. Separate per-cohort stable voiced periodicity, source phase, CTC margin and speaker '
                    'retention gradients; protect risky individual samples and backtrack each actual quantized waveform update '
                    'against its same-group original-word and paired identity margins. Unchanged F0/excitation and original '
                    'sample clock. All original independent qualification gates remain unchanged.',
                    'previous_fit': str(args.previous), 'previous_fit_evidence_sha256': digest(args.previous / 'evidence.sha256'),
                    'previous_checkpoint_sha256': trained['checkpoint_sha256'],
                    'previous_capture': str(args.qualification),
                    'previous_render_evidence_sha256': digest(args.qualification / 'render-evidence.sha256'),
                    'prior_qualification_evidence_sha256': digest(args.qualification / 'evidence.sha256'),
                    'objective_audit': str(args.audit), 'objective_audit_evidence_sha256': digest(args.audit / 'evidence.sha256'),
                    'supported': str(args.supported), 'supported_evidence_sha256': digest(args.supported / 'evidence.sha256'),
                    'supported_targets_sha256': digest(args.supported / 'targets.json'),
                    'teacher': str(args.teacher), 'teacher_evidence_sha256': digest(args.teacher / 'evidence.sha256'),
                    'learning_rate': .055, 'epochs': 1, 'identity_risk_floor': .995, 'identity_guard_floor': .985,
                    'line_search_fractions': [1., .5, .25, .125],
                    'strengths': {'quarter-supported': .25, 'half-supported': .5, 'full-supported': 1.},
                    'gradient_weights': {'phase': 2., 'texture': 1.4, 'harmonicity': .9, 'lexical': 1.5,
                                         'speaker': 1.2, 'retention': 1., 'native': 2., 'risk': .7}}
    if args.band_targets:
        verify_manifest(args.band_targets / 'evidence.sha256')
        bands = read_pinned(args.band_targets / 'targets.json', digest(args.band_targets / 'targets.json'))
        if (bands['texture_evidence_sha256'] != prior['texture_evidence_sha256']
                or bands['bandwidth_evidence_sha256'] != digest(args.supported / 'evidence.sha256')
                or {row['id'] for row in bands['rows']} != {row['id'] for row in prior['rows']}):
            raise ValueError('Band-specific authentic fitting targets changed')
        rendered = {row['id']: row for row in capture['rows']}
        risk = defaultdict(list)
        for arm, candidate in decision['candidates'].items():
            for row in candidate['rows']:
                name = row['id']
                path = args.qualification / 'scored-cases' / f'{name}.json'
                record = read_pinned(path, digest(path))
                original = record['arms']['approved']
                if (record['identity']['registration_sha256'] != decision['registration_sha256']
                        or record['identity']['capture_sha256'] != decision['capture_sha256']
                        or original['sha256'] != rendered[name]['approved']['sha256']
                        or record['arms'][arm]['sha256'] != row['sha256']
                        or record['arms'][arm]['edits'] != row['edits']
                        or record['arms'][arm]['approved_identity'] != row['approved_identity']):
                    raise ValueError('Prior exact fitting word or voice evidence changed')
                if row['edits'] > original['edits'] or row['approved_identity'] < .98:
                    risk[name].append({'arm': arm, 'original_edits': original['edits'], 'edits': row['edits'],
                                       'identity': row['approved_identity'], 'case_sha256': digest(path)})
        names = sorted(risk)
        groups = []
        for index, group in enumerate(prior['groups']):
            replay = [names[(2 * index + offset) % len(names)] for offset in range(min(2, len(names)))]
            groups.append({**group, 'guard_replay': replay})
        registration.update(scope=registration['scope'] + ' Direct source-supported band-wise periodicity targets on stable voiced frames; '
                            'rotating additional rehearsal from actual prior fitting-only word/voice misses, strengthened lexical and identity retention.',
                            band_targets=str(args.band_targets), band_evidence_sha256=digest(args.band_targets / 'evidence.sha256'),
                            band_targets_sha256=digest(args.band_targets / 'targets.json'), prior_fitting_risk=dict(risk),
                            groups=groups, learning_rate=.04, identity_risk_floor=.997, identity_guard_floor=.99,
                            strengths={'quarter-band': .25, 'half-band': .5, 'full-band': 1.},
                            gradient_weights={**registration['gradient_weights'], 'band': 2.2, 'lexical': 1.9,
                                              'speaker': 1.6, 'native': 2.5, 'risk': 1.0})
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / 'registration.json', registration)
    print({'cases': len(prior['rows']), 'groups': len(prior['groups']), 'source_bandwidth': support['groups']}, flush=True)


def emitted_pcm(audio):
    """Exact native PCM16 forward values with a straight-through gradient."""
    measured = (audio.detach().clamp(-1., 1.) * 32767.).trunc() / 32768.
    return measured + (audio - audio.detach())


def phase_and_harmonicity(audio, data, desired):
    terms = []
    for index, band in enumerate(BANDS):
        if data['phase_mask'][index]:
            observed = packet_phase_vector(audio, band)
            if observed is None:
                raise ValueError('Supported phase measurement disappeared')
            terms.append(F.smooth_l1_loss(observed, desired[index]))
    phase = torch.stack(terms).mean() if terms else audio.sum() * 0.
    voiced = data['voiced_mask']
    observed = periodic_correlation(audio, data['original_pitch'])
    if not voiced.any():
        return phase, audio.sum() * 0.
    current, reference = observed[voiced], data['reference_periodicity'][voiced]
    harmonicity = (F.smooth_l1_loss(current, reference) + .25 *
                   F.smooth_l1_loss(torch.atanh(current.clamp(-.98, .98)), torch.atanh(reference.clamp(-.98, .98))))
    return phase, harmonicity


def band_loss(audio, pitch, cutoff, reference, mask):
    observed, _ = band_harmonicity(audio, pitch, cutoff)
    terms = []
    for current, target, active in zip(observed, reference, mask, strict=True):
        if active.any():
            current, target = current[active], target[active]
            terms.append(F.smooth_l1_loss(current, target) + .25 * F.smooth_l1_loss(
                torch.atanh(current.clamp(-.98, .98)), torch.atanh(target.clamp(-.98, .98))))
    return torch.stack(terms).mean() if terms else audio.sum() * 0.


def lexical_margin(logits, reference, blank):
    """Protect narrow phonetic decisions around the original CTC boundaries."""
    best = reference.topk(2, dim=-1)
    token = best.indices[:, 0:1]
    wanted = (best.values[:, 0] - best.values[:, 1]).clamp(max=1.5)
    actual = logits.gather(-1, token).squeeze(-1)
    competitors = logits.scatter(-1, token, float('-inf')).amax(-1)
    weight = 1. + 3. * (token.squeeze(-1) != blank).float()
    return (weight * (wanted - (actual - competitors)).clamp_min(0.).square()).sum() / weight.sum()


def fit(args):
    from speechbrain.inference.classifiers import EncoderClassifier
    from torch.nn.utils import parametrize

    from fit_opening_codes import reserve_device
    from fit_native_e2_acoustic_retention import identity, waveform_windows
    from fit_native_e2_packet_phase_retention import wave_payload
    from fit_native_e2_supervised_flow import SEED
    from native_hift_replay import DecodeWindow, pcm16_bytes, render_with_excitation
    from native_hift_source import prepare_native_source, render_native_source
    from native_phone_supervision import phone_teacher, posterior, retention_kl
    from prepare_native_e2_gain_targets import level_loss, speech_packet_power
    from prepare_native_e2_transcript_teacher import TranscriptTeacher
    from probe_native_e2_waveform_gradients import vector
    from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets

    plan = read_pinned(args.out / 'registration.json', args.plan_sha256)
    previous, source, texture, teacher_root = (Path(plan[key]) for key in ('previous_fit', 'source_fit', 'texture', 'teacher'))
    feature_fit = Path(plan['initial_feature_fit'])
    for root, key in ((previous, 'previous_fit_evidence_sha256'), (source, 'source_fit_evidence_sha256'),
                      (texture, 'texture_evidence_sha256'), (teacher_root, 'teacher_evidence_sha256'),
                      (feature_fit, 'initial_feature_evidence_sha256')):
        verify_manifest(root / 'evidence.sha256')
        if digest(root / 'evidence.sha256') != plan[key]:
            raise ValueError('Pinned actual native supervision changed')
    supported_root = Path(plan['supported'])
    verify_manifest(supported_root / 'evidence.sha256')
    if digest(supported_root / 'evidence.sha256') != plan['supported_evidence_sha256']:
        raise ValueError('Pinned authentic supported texture changed')
    support = read_pinned(supported_root / 'targets.json', plan['supported_targets_sha256'])
    support_rows = {row['id']: row for row in support['rows']}
    band_rows = {}
    if plan.get('band_targets'):
        band_root = Path(plan['band_targets'])
        verify_manifest(band_root / 'evidence.sha256')
        if digest(band_root / 'evidence.sha256') != plan['band_evidence_sha256']:
            raise ValueError('Pinned band harmonicity evidence changed')
        band_rows = {row['id']: row for row in read_pinned(
            band_root / 'targets.json', plan['band_targets_sha256'])['rows']}
    capture = Path(plan['previous_capture'])
    verify_manifest(capture / 'render-evidence.sha256')
    if digest(capture / 'render-evidence.sha256') != plan['previous_render_evidence_sha256']:
        raise ValueError('Prior actual waveform capture changed')
    texture_targets = read_pinned(texture / 'targets.json', plan['texture_targets_sha256'])
    targets = {row['id']: row for row in texture_targets['rows']}
    rows = {row['id']: row for row in read_pinned(texture / 'registration.json', texture_targets['registration_sha256'])['rows']}
    feature_plan = read_pinned(feature_fit / 'registration.json', digest(feature_fit / 'registration.json'))
    model_path = Path((source / 'model.path').read_text().strip())
    audit = read_pinned(source / 'model-audit.json', plan['source_model_audit_sha256'])
    if _verified_sources(args.upstream, audit['source_revision']) != audit['upstream_sources']:
        raise ValueError('Original native model source changed')
    verify_speech_assets(model_path, audit)
    reserve_device(args.gpu, args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(model_path), S220_NT='2', E2V2_KVC='1', S220_E2B_ALL='1',
                      E2V2_CFG='0', E2V2_OUT_GAIN='0.5', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import sys
    sys.path.insert(0, str(args.upstream)); sys.path.insert(0, str(args.upstream / 'sophon_expressive'))
    from sophon_expressive.e2_model import load_all
    torch.manual_seed(SEED)
    adapter, decoder, speaker_reference, hift, config = load_all('cpu')
    del adapter, decoder, speaker_reference
    if config['soft_g'] != 0:
        raise ValueError('Original native hard speech code path changed')
    hift = hift.cuda().eval().requires_grad_(False)
    for module in hift.modules():
        if parametrize.is_parametrized(module, 'weight'):
            parametrize.remove_parametrizations(module, 'weight')
    prepare_native_source(hift)
    base = hift.conv_pre
    correction = NativeHiFTContextCorrection(**plan['model']).cuda()
    initial = previous / 'context-correction.safetensors'
    if digest(initial) != plan['previous_checkpoint_sha256']:
        raise ValueError('Prior actual trained correction checkpoint changed')
    correction.load_state_dict(load_file(initial, device='cuda'), strict=True)
    with torch.no_grad():
        correction.output.weight.zero_()
        correction.output.bias.zero_()
    corrected = NativeHiFTContextInput(base, correction, 1.).eval()
    speaker_manifest = read_pinned(args.speaker_manifest, digest(args.speaker_manifest))
    for name, pin in speaker_manifest['files'].items():
        if digest(args.speaker_teacher / name) != pin:
            raise ValueError('Original native speaker teacher changed')
    speaker = EncoderClassifier.from_hparams(source=str(args.speaker_teacher), savedir=str(args.out / 'speaker'),
        overrides={'pretrained_path': str(args.speaker_teacher)}, run_opts={'device': 'cuda'}).eval().requires_grad_(False)
    phones = phone_teacher(args.phones, read_pinned(args.phones, digest(args.phones))).cuda().eval().requires_grad_(False)
    teacher = TranscriptTeacher(teacher_root, 'cuda')
    parameters = list(correction.parameters())
    history = []
    state_path = args.out / 'optimizer.pt'
    if state_path.exists():
        saved = torch.load(state_path, map_location='cpu', weights_only=True)
        if saved['plan_sha256'] != args.plan_sha256:
            raise ValueError('Source-supported waveform resume would change fitting plan')
        correction.load_state_dict(saved['model'], strict=True)
        history = saved['history']
    for group_index, group in enumerate(plan['groups'], 1):
        if group_index <= len(history):
            continue
        grouped = defaultdict(lambda: defaultdict(list))
        records = []
        retained = []
        risks = {}
        for name in dict.fromkeys([*group['directed'], group['native'], *group.get('guard_replay', [])]):
            row, target = rows[name], targets[name]
            original = row['approved_pcm']
            mel_path, target_path = Path(row['mel_file']), Path(target['feature_file'])
            if (digest(mel_path) != row['mel_sha256'] or digest(Path(original['file'])) != original['sha256']
                    or digest(target_path) != target['feature_sha256'] or original['sha256'] != target['approved_sha256']):
                raise ValueError('Original native waveform supervision changed')
            mel_data = load_file(str(mel_path), device='cuda')
            mel = mel_data['approved'].float()
            data = load_file(str(target_path), device='cuda')
            bandwidth = support_rows[name]
            if (bandwidth['approved_sha256'] != original['sha256'] or bandwidth['source_sha256'] != target['reference_sha256']):
                raise ValueError('Supported source and original waveform target changed')
            cutoff = bandwidth['cutoff_hz']
            if cutoff < 12001:
                feature = Path(bandwidth['feature_file'])
                if digest(feature) != bandwidth['feature_sha256']:
                    raise ValueError('Supported source spectrum changed')
                data.update(load_file(str(feature), device='cuda'))
            else:
                data.update(supported_reference=data['reference_texture'], unsupported_original=torch.zeros_like(data['reference_texture']),
                            supported_mask=torch.ones(data['reference_texture'].shape[0], device='cuda', dtype=torch.bool),
                            unsupported_mask=torch.zeros(data['reference_texture'].shape[0], device='cuda', dtype=torch.bool))
            hift.conv_pre = base
            windows = waveform_windows(hift, mel.shape[-1], mel.device)
            excitation = {}
            def observe(window, signal):
                excitation[(window.start, window.stop, window.final)] = signal.detach()
            with torch.no_grad():
                original_audio = render_native_source(hift, mel, windows, pitch_reference=mel, observe_excitation=observe)
                if pcm16_bytes(original_audio) != wave_payload(Path(original['file'])):
                    raise ValueError('Actual original native PCM changed')
                fixed = [[DecodeWindow(w.start, w.stop, excitation[(w.start, w.stop, w.final)], w.final, w.slices)
                          for w in batch] for batch in windows]
                if not torch.equal(render_with_excitation(hift, mel, fixed), original_audio):
                    raise ValueError('Fixed original native excitation changed PCM')
                original_quantized = emitted_pcm(original_audio)
                reference_identity = identity(speaker, original_quantized)
                reference_phones = posterior(phones, original_quantized)
                reference_logits = teacher.logits(original_quantized).log_softmax(-1)
                original_edits, _ = word_error_counts(row['text'], teacher.decoded(reference_logits))
                reference_level = speech_packet_power(original_quantized)
                reference_spectrum = speech_spectrum(original_quantized)
                tokens = None
                transcript_support = 'supported'
                try:
                    tokens = teacher.tokens(row['text'])
                    shortest = tokens.numel() + int((tokens[1:] == tokens[:-1]).sum())
                    if shortest > len(reference_logits):
                        tokens = None
                        transcript_support = 'transcript exceeds emitted CTC clock'
                except ValueError as error:
                    transcript_support = str(error)
                desired = data['original_phase'].clone()
                for index in range(len(BANDS)):
                    measured = texture_targets['groups'][row['kind']]['coherent_phase'].get(str(index))
                    if measured:
                        desired[index] -= torch.tensor(measured['mean_residual'], device=mel.device)
                if not records and group_index == len(history) + 1 and not (args.out / 'ready.json').exists():
                    if not history:
                        hift.conv_pre = corrected
                        before = render_with_excitation(hift, mel, fixed)
                        if not torch.equal(before, original_audio) or pcm16_bytes(before) != wave_payload(Path(original['file'])):
                            raise ValueError('Learned trunk zero-output start did not reproduce original exact native PCM')
                    write_json(args.out / 'ready.json', {'gpu': args.gpu, 'pid': os.getpid(), 'original_pcm_exact': True,
                                                           'zero_output_exact': not history, 'completed_groups': len(history)})
            hift.conv_pre = corrected
            audio = emitted_pcm(render_with_excitation(hift, mel, fixed, recompute=True))
            phase, harmonicity = phase_and_harmonicity(audio, data, desired)
            texture_loss, preserve_band = supported_texture_losses(audio, cutoff, data)
            band = None
            if band_rows:
                measure = band_rows[name]
                path = Path(measure['feature_file'])
                if (measure['members']['approved'] != original['sha256']
                        or measure['members']['reference'] != target['reference_sha256']
                        or measure['cutoff_hz'] != cutoff or digest(path) != measure['feature_sha256']):
                    raise ValueError('Original band-harmonicity target changed')
                band_data = load_file(str(path), device='cuda')
                if band_data['band_voiced_mask'].any():
                    band = checkpoint(band_loss, audio, data['original_pitch'], cutoff,
                                      band_data['reference_band_correlation'], band_data['band_voiced_mask'],
                                      use_reentrant=False)
            paired = checkpoint(identity, speaker, audio, use_reentrant=False) @ reference_identity
            phone = checkpoint(posterior, phones, audio, use_reentrant=False)
            logits = checkpoint(teacher.logits, audio, use_reentrant=False)
            margin = lexical_margin(logits, reference_logits, teacher.blank)
            lexical = retention_kl(logits.log_softmax(-1), reference_logits) + .5 * margin + .25 * retention_kl(phone, reference_phones)
            if tokens is not None:
                lexical = lexical + .1 * teacher.loss(logits, tokens)
            speaker_loss = 1. - paired
            retention = 2. * level_loss(audio, reference_level) + .5 * F.l1_loss(speech_spectrum(audio), reference_spectrum) + preserve_band
            current_edits, _ = word_error_counts(row['text'], teacher.decoded(logits.detach()))
            risk_lexical = current_edits > original_edits or float(margin.detach()) > .003
            risk_speaker = float(paired.detach()) < plan['identity_risk_floor']
            if row['mode'] == 'same-voice':
                losses = {'phase': phase, 'texture': texture_loss, f'harmonicity:{row["kind"]}': harmonicity,
                          'lexical': lexical, 'speaker': speaker_loss, 'retention': retention}
            else:
                losses = {'native': phase + texture_loss + harmonicity + lexical + retention + 3.*speaker_loss
                          + 4. * F.l1_loss(audio, original_quantized)}
            if band is not None:
                if row['mode'] == 'same-voice':
                    losses[f'band:{row["kind"]}'] = band
                else:
                    losses['native'] = losses['native'] + 2. * band
            for index, (task, loss) in enumerate(losses.items(), 1):
                gradient = vector(loss, parameters, retain=index < len(losses))
                if not torch.isfinite(gradient).all():
                    raise ValueError(f'Nonfinite actual native {task} gradient')
                grouped[task][row['kind']].append(gradient)
                if (task == 'lexical' and risk_lexical) or (task == 'speaker' and risk_speaker):
                    risks[f'risk:{task}:{name}'] = gradient
            retained.append({'name': name, 'text': row['text'], 'mel': mel, 'fixed': fixed,
                             'reference_identity': reference_identity, 'original_edits': original_edits,
                             'before_edits': current_edits, 'before_identity': float(paired.detach())})
            records.append({'id': name, 'phase': float(phase.detach()), 'texture': float(texture_loss.detach()),
                            'harmonicity': float(harmonicity.detach()), 'band_harmonicity': float(band.detach()) if band is not None else None,
                            'lexical': float(lexical.detach()),
                            'identity': float(paired.detach()), 'transcript_support': transcript_support,
                            'cutoff_hz': cutoff, 'margin_loss': float(margin.detach()), 'original_gpu_teacher_edits': original_edits,
                            'before_gpu_teacher_edits': current_edits, 'risk_lexical': risk_lexical, 'risk_speaker': risk_speaker})
        gradients = {task: torch.stack([torch.stack(values).mean(0) for values in by_kind.values()]).mean(0)
                     for task, by_kind in grouped.items()}
        gradients.update(risks)
        weights = {task: plan['gradient_weights'][task.split(':', 1)[0]] for task in gradients}
        update, products, directional = combined_descent(gradients, weights)
        fractions = plan['line_search_fractions'] if directional and float(update.norm()) > 0 else []
        before_parameters = [parameter.detach().clone() for parameter in parameters]
        attempts = []
        accepted_fraction = 0.
        with torch.no_grad():
            for fraction in fractions:
                offset = 0
                for parameter, original_value in zip(parameters, before_parameters, strict=True):
                    size = parameter.numel()
                    parameter.copy_(original_value - plan['learning_rate'] * fraction * update[offset:offset + size].reshape_as(parameter))
                    offset += size
                hift.conv_pre = corrected
                outcomes = []
                for item in retained:
                    waveform = emitted_pcm(render_with_excitation(hift, item['mel'], item['fixed']))
                    actual_identity = float(identity(speaker, waveform) @ item['reference_identity'])
                    edits, _ = word_error_counts(item['text'], teacher.decoded(teacher.logits(waveform)))
                    floor = min(plan['identity_guard_floor'], item['before_identity'])
                    passed = actual_identity >= floor - 1e-6 and edits <= max(item['original_edits'], item['before_edits'])
                    outcomes.append({'id': item['name'], 'identity': actual_identity, 'edits': edits, 'passed': passed})
                attempts.append({'fraction': fraction, 'rows': outcomes})
                if all(row['passed'] for row in outcomes):
                    accepted_fraction = fraction
                    break
            if not accepted_fraction:
                for parameter, original_value in zip(parameters, before_parameters, strict=True):
                    parameter.copy_(original_value)
        accepted = accepted_fraction > 0.
        history.append({'group': group_index, 'accepted': accepted, 'directional_products': products,
                        'step_fraction': accepted_fraction, 'update_norm': float(update.norm()) * accepted_fraction,
                        'guard_attempts': attempts, 'rows': records})
        temporary = state_path.with_suffix('.tmp')
        torch.save({'plan_sha256': args.plan_sha256, 'model': correction.state_dict(), 'history': history}, temporary)
        temporary.replace(state_path)
        print(f'group {group_index}/{len(plan["groups"])} accepted={accepted} fraction={accepted_fraction:g} update={float(update.norm())*accepted_fraction:.6f} '
              f'phase={np.mean([r["phase"] for r in records]):.6f} harmonicity={np.mean([r["harmonicity"] for r in records]):.6f}', flush=True)
    if not any(row['accepted'] and row['update_norm'] > 0 for row in history):
        raise ValueError('Every actual native multiobjective update was rejected')
    metrics = feature_metrics(correction, feature_plan)
    final = args.out / 'context-correction.safetensors'
    save_file({key: value.detach().cpu().contiguous() for key, value in correction.state_dict().items()}, str(final))
    write_json(args.out / 'fit.json', {'scope': plan['scope'], 'registration_sha256': args.plan_sha256,
        'checkpoint_sha256': digest(final), 'training_cases': len(plan['rows']), 'optimizer_updates': len(history),
        'accepted_updates': sum(row['accepted'] for row in history), 'model': plan['model'], 'strengths': plan['strengths'],
        'geometry': plan['geometry'], 'peak_reserved_mib': torch.cuda.max_memory_reserved() / 1024**2,
        'history': history, 'rows': metrics})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'fit'))
    for name in ('previous', 'supported', 'qualification', 'audit', 'teacher', 'band-targets', 'out', 'upstream', 'speaker-teacher', 'speaker-manifest', 'phones'):
        cli.add_argument('--' + name, type=Path, required=name == 'out')
    cli.add_argument('--plan-sha256')
    cli.add_argument('--gpu')
    cli.add_argument('--memory-mib', type=int)
    args = cli.parse_args()
    (register if args.mode == 'register' else fit)(args)
