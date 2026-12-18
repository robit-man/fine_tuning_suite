"""Continue the full-band native correction with separate acoustic and lexical gradients."""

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
from fit_native_hift_waveform_texture import BANDS, feature_metrics, speech_spectrum
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.native_hift_context import NativeHiFTContextCorrection, NativeHiFTContextInput
from training_suite.training.sophon_voice.native_packet_phase_loss import packet_phase_vector
from training_suite.training.sophon_voice.native_texture_loss import periodic_correlation, spectral_texture


def register(args):
    verify_manifest(args.previous / 'evidence.sha256')
    verify_manifest(args.audit / 'evidence.sha256')
    verify_manifest(args.teacher / 'evidence.sha256')
    verify_manifest(args.capture / 'render-evidence.sha256')
    prior = read_pinned(args.previous / 'registration.json', digest(args.previous / 'registration.json'))
    trained = read_pinned(args.previous / 'fit.json', digest(args.previous / 'fit.json'))
    audit = read_pinned(args.audit / 'objective-audit.json', digest(args.audit / 'objective-audit.json'))
    captured = read_pinned(args.capture / 'capture.json', digest(args.capture / 'capture.json'))
    if (trained['registration_sha256'] != digest(args.previous / 'registration.json')
            or trained['checkpoint_sha256'] != digest(args.previous / 'context-correction.safetensors')
            or captured['checkpoint_sha256'] != trained['checkpoint_sha256']
            or audit['render_evidence_sha256'] != digest(args.capture / 'render-evidence.sha256')
            or captured['original_pcm_exact'] != len(prior['rows'])
            or any(row['partition'] != 'fit' for row in prior['rows'])):
        raise ValueError('Prior actual native waveform and objective audit changed')
    # The broad measured phase gains and periodicity regressions motivate a
    # continuation with independent gradients. Use every original fitting row.
    registration = {**prior, 'scope': 'Full-corpus actual native PCM continuation from the measured full-band waveform fit. '
                    'Separate group-balanced phase, voiced/unvoiced spectral shape, stable voiced harmonicity, true '
                    'transcript/posterior, original voice/level and native rehearsal gradients. Project the preferred '
                    'descent direction to the intersection of their first-order non-increase constraints. '
                    'Unchanged original native F0, excitation and PCM clock. Independent fitting and held checks required.',
                    'previous_fit': str(args.previous), 'previous_fit_evidence_sha256': digest(args.previous / 'evidence.sha256'),
                    'previous_checkpoint_sha256': trained['checkpoint_sha256'], 'previous_capture': str(args.capture),
                    'previous_render_evidence_sha256': digest(args.capture / 'render-evidence.sha256'),
                    'objective_audit': str(args.audit), 'objective_audit_evidence_sha256': digest(args.audit / 'evidence.sha256'),
                    'teacher': str(args.teacher), 'teacher_evidence_sha256': digest(args.teacher / 'evidence.sha256'),
                    'learning_rate': .035, 'epochs': 1,
                    'strengths': {'quarter-balanced': .25, 'half-balanced': .5, 'full-balanced': 1.},
                    'gradient_weights': {'phase': 1., 'texture': 2., 'harmonicity': 3., 'lexical': 1., 'retention': 1., 'native': 1.}}
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / 'registration.json', registration)
    print({'cases': len(prior['rows']), 'groups': len(prior['groups']), 'prior_pcm': captured['original_pcm_exact']}, flush=True)


def acoustic_losses(audio, data, desired):
    phases = []
    for index, band in enumerate(BANDS):
        if data['phase_mask'][index]:
            observed = packet_phase_vector(audio, band)
            if observed is None:
                raise ValueError('Supported native phase measurement disappeared')
            phases.append(F.smooth_l1_loss(observed, desired[index]))
    phase = torch.stack(phases).mean() if phases else audio.sum() * 0.
    texture = spectral_texture(audio)
    voiced = data['voiced_mask']
    unvoiced = data['texture_mask'] & ~voiced
    terms = [F.smooth_l1_loss(texture[:, mask] / 10., data['reference_texture'][:, mask] / 10.)
             for mask in (voiced, unvoiced) if mask.any()]
    texture_loss = torch.stack(terms).mean() if terms else audio.sum() * 0.
    current = periodic_correlation(audio, data['original_pitch'])
    if voiced.any():
        # Fisher transformation expands the distinction between ringing/noisy
        # and strongly periodic voiced regions without forcing unvoiced sound.
        actual = torch.atanh(current[voiced].clamp(-.98, .98))
        reference = torch.atanh(data['reference_periodicity'][voiced].clamp(-.98, .98))
        harmonicity = F.smooth_l1_loss(actual, reference)
    else:
        harmonicity = audio.sum() * 0.
    return phase, texture_loss, harmonicity


def combined_descent(gradients, weights):
    """Project the preferred direction onto each normalized gradient halfspace."""
    names = [name for name, value in gradients.items() if float(value.norm()) > 1e-10]
    if not names:
        raise ValueError('Actual waveform objectives produced no gradient')
    unit = torch.stack([gradients[name] / gradients[name].norm() for name in names])
    gram = (unit @ unit.T).double().cpu().numpy()
    coefficients = np.array([weights[name] for name in names], dtype=np.float64)
    coefficients /= coefficients.sum()
    for _ in range(256):
        products = gram @ coefficients
        i = int(products.argmin())
        if products[i] >= -1e-7:
            break
        coefficients[i] -= products[i] / gram[i, i]
    products = gram @ coefficients
    # Some objectives may oppose one another. Keep the attempt visible and
    # avoid an update if a common direction could not be resolved.
    accepted = float(products.min()) >= -1e-5
    update = torch.as_tensor(coefficients, device=unit.device, dtype=unit.dtype) @ unit
    if not accepted:
        update.zero_()
    return update, {name: float(products[i]) for i, name in enumerate(names)}, accepted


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
    capture = Path(plan['previous_capture'])
    verify_manifest(capture / 'render-evidence.sha256')
    if digest(capture / 'render-evidence.sha256') != plan['previous_render_evidence_sha256']:
        raise ValueError('Prior actual waveform capture changed')
    prior_rows = {row['id']: row for row in read_pinned(capture / 'capture.json', digest(capture / 'capture.json'))['rows']}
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
            raise ValueError('Balanced waveform resume would change fitting plan')
        correction.load_state_dict(saved['model'], strict=True)
        history = saved['history']
    for group_index, group in enumerate(plan['groups'], 1):
        if group_index <= len(history):
            continue
        grouped = defaultdict(lambda: defaultdict(list))
        records = []
        for name in [*group['directed'], group['native']]:
            row, target = rows[name], targets[name]
            original = row['approved_pcm']
            mel_path, target_path = Path(row['mel_file']), Path(target['feature_file'])
            if (digest(mel_path) != row['mel_sha256'] or digest(Path(original['file'])) != original['sha256']
                    or digest(target_path) != target['feature_sha256'] or original['sha256'] != target['approved_sha256']):
                raise ValueError('Original native waveform supervision changed')
            mel_data = load_file(str(mel_path), device='cuda')
            mel = mel_data['approved'].float()
            data = load_file(str(target_path), device='cuda')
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
                reference_identity = identity(speaker, original_audio)
                reference_phones = posterior(phones, original_audio)
                reference_logits = teacher.logits(original_audio).log_softmax(-1)
                reference_level = speech_packet_power(original_audio)
                reference_spectrum = speech_spectrum(original_audio)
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
                        member = prior_rows[name]['arms']['full-waveform']
                        if digest(Path(member['file'])) != member['sha256'] or pcm16_bytes(before) != wave_payload(Path(member['file'])):
                            raise ValueError('Warm start did not reproduce actual previous full-strength native PCM')
                    write_json(args.out / 'ready.json', {'gpu': args.gpu, 'pid': os.getpid(), 'original_pcm_exact': True,
                                                           'prior_checkpoint_exact': not history, 'completed_groups': len(history)})
            hift.conv_pre = corrected
            audio = render_with_excitation(hift, mel, fixed, recompute=True)
            phase, texture_loss, harmonicity = acoustic_losses(audio, data, desired)
            paired = checkpoint(identity, speaker, audio, use_reentrant=False) @ reference_identity
            phone = checkpoint(posterior, phones, audio, use_reentrant=False)
            logits = checkpoint(teacher.logits, audio, use_reentrant=False)
            lexical = retention_kl(logits.log_softmax(-1), reference_logits) + .25 * retention_kl(phone, reference_phones)
            if tokens is not None:
                lexical = lexical + .1 * teacher.loss(logits, tokens)
            retention = 2. * level_loss(audio, reference_level) + 3. * (1. - paired) + .5 * F.l1_loss(speech_spectrum(audio), reference_spectrum)
            if row['mode'] == 'same-voice':
                losses = {'phase': phase, 'texture': texture_loss, 'harmonicity': harmonicity, 'lexical': lexical, 'retention': retention}
            else:
                losses = {'native': phase + texture_loss + harmonicity + lexical + retention + 4. * F.l1_loss(audio, original_audio)}
            for index, (task, loss) in enumerate(losses.items(), 1):
                gradient = vector(loss, parameters, retain=index < len(losses))
                if not torch.isfinite(gradient).all():
                    raise ValueError(f'Nonfinite actual native {task} gradient')
                grouped[task][row['kind']].append(gradient)
            records.append({'id': name, 'phase': float(phase.detach()), 'texture': float(texture_loss.detach()),
                            'harmonicity': float(harmonicity.detach()), 'lexical': float(lexical.detach()),
                            'identity': float(paired.detach()), 'transcript_support': transcript_support})
        gradients = {task: torch.stack([torch.stack(values).mean(0) for values in by_kind.values()]).mean(0)
                     for task, by_kind in grouped.items()}
        update, products, accepted = combined_descent(gradients, plan['gradient_weights'])
        offset = 0
        with torch.no_grad():
            for parameter in parameters:
                size = parameter.numel()
                parameter.sub_(plan['learning_rate'] * update[offset:offset + size].reshape_as(parameter))
                offset += size
        history.append({'group': group_index, 'accepted': accepted, 'directional_products': products,
                        'update_norm': float(update.norm()), 'rows': records})
        temporary = state_path.with_suffix('.tmp')
        torch.save({'plan_sha256': args.plan_sha256, 'model': correction.state_dict(), 'history': history}, temporary)
        temporary.replace(state_path)
        print(f'group {group_index}/{len(plan["groups"])} accepted={accepted} update={float(update.norm()):.6f} '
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
    for name in ('previous', 'capture', 'audit', 'teacher', 'out', 'upstream', 'speaker-teacher', 'speaker-manifest', 'phones'):
        cli.add_argument('--' + name, type=Path, required=name == 'out')
    cli.add_argument('--plan-sha256')
    cli.add_argument('--gpu')
    cli.add_argument('--memory-mib', type=int)
    args = cli.parse_args()
    (register if args.mode == 'register' else fit)(args)
