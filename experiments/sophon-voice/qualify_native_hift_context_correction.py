"""Qualify learned acoustic context weights on actual native causal HiFT PCM."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os
import sys

from audit_opening_breath import digest, read_pinned, write_json
from score_e2_word_progress import verify_manifest


def register(args):
    verify_manifest(args.fit / 'evidence.sha256')
    verify_manifest(args.source_fit / 'evidence.sha256')
    plan = read_pinned(args.fit / 'registration.json', digest(args.fit / 'registration.json'))
    trained = read_pinned(args.fit / 'fit.json', digest(args.fit / 'fit.json'))
    checkpoint = args.fit / 'context-correction.safetensors'
    capture = Path(plan['source_capture'])
    verify_manifest(capture / 'evidence.sha256')
    if (trained['registration_sha256'] != digest(args.fit / 'registration.json')
            or trained['checkpoint_sha256'] != digest(checkpoint)
            or trained['training_cases'] != len(plan['rows'])
            or trained['geometry'] != plan['geometry']
            or any(row['partition'] != 'fit' for row in plan['rows'])):
        raise ValueError('Native contextual correction fitting evidence changed')
    targets = read_pinned(capture / 'targets.json', plan['targets_sha256'])
    # Earlier pilot target features point to the complete matching emitted
    # diagnostic receipt; expanded captures include PCM pins directly.
    prior_pcm = {}
    if any('approved_pcm' not in row for row in targets['rows']):
        previous = read_pinned(capture / 'result.json', digest(capture / 'result.json'))
        if previous['targets_sha256'] != plan['targets_sha256']:
            raise ValueError('Original pilot emitted PCM evidence changed')
        prior_pcm = {row['id']: row['arms']['approved'] for row in previous['rows']}
    prepared = {row['id']: row for row in targets['rows']}
    rows = []
    for row in plan['rows']:
        item = prepared[row['id']]
        pcm = item['approved_pcm'] if 'approved_pcm' in item else prior_pcm[row['id']]
        if (item['source_sha256'] != row['source_sha256'] or pcm['sha256'] != item['overlap_approved_sha256']
                or digest(Path(pcm['file'])) != pcm['sha256'] or digest(Path(item['file'])) != item['sha256']):
            raise ValueError('Original approved fitting PCM or actual feature archive changed')
        rows.append({**row, 'mel_file': item['file'], 'mel_sha256': item['sha256'], 'approved_pcm': pcm})
    args.out.mkdir(mode=0o700, exist_ok=True)
    write_json(args.out / 'registration.json', {'scope': 'Actual native HiFT-only waveform comparison on the complete original fitting roster. '
        'Replay cached original E2 mels through original native F0 and causal window geometry, with exact approved PCM proven for every row. '
        'Two prospective learned context strengths, original high mel and unchanged native pitch. '
        'Complete training-only word and paired identity checks; protected held qualification separate.',
        'fit': str(args.fit), 'fit_evidence_sha256': digest(args.fit / 'evidence.sha256'),
        'fit_registration_sha256': digest(args.fit / 'registration.json'), 'checkpoint_sha256': digest(checkpoint),
        'source_fit': str(args.source_fit), 'source_fit_evidence_sha256': digest(args.source_fit / 'evidence.sha256'),
        'model_path': (args.source_fit / 'model.path').read_text().strip(), 'model_audit_sha256': digest(args.source_fit / 'model-audit.json'),
        'geometry': plan['geometry'], 'model': plan['model'], 'strengths': plan['strengths'], 'rows': rows})
    print({'cases': len(rows), 'new_candidate_pcm': len(rows)*len(plan['strengths']), 'exact_original_pcm': len(rows)}, flush=True)


def capture(args):
    import torch
    from safetensors.torch import load_file
    from torch.nn.utils import parametrize

    from fit_opening_codes import reserve_device
    from fit_native_e2_acoustic_retention import waveform_windows
    from fit_native_e2_packet_phase_retention import save_audio, wave_payload
    from fit_native_e2_supervised_flow import SEED
    from fit_native_hift_context_correction import window_spans
    from native_hift_replay import pcm16_bytes
    from native_hift_source import prepare_native_source, render_native_source
    from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
    from training_suite.training.sophon_voice.native_hift_context import NativeHiFTContextCorrection, NativeHiFTContextInput

    plan = read_pinned(args.out / 'registration.json', args.plan_sha256)
    fit, source = Path(plan['fit']), Path(plan['source_fit'])
    verify_manifest(fit / 'evidence.sha256'); verify_manifest(source / 'evidence.sha256')
    if (digest(fit / 'evidence.sha256') != plan['fit_evidence_sha256']
            or digest(source / 'evidence.sha256') != plan['source_fit_evidence_sha256']):
        raise ValueError('Pinned native acoustic fitting assets changed')
    model = Path(plan['model_path'])
    audit = read_pinned(source / 'model-audit.json', plan['model_audit_sha256'])
    if _verified_sources(args.upstream, audit['source_revision']) != audit['upstream_sources']:
        raise ValueError('Original audited native generator source changed')
    verify_speech_assets(model, audit)
    reserve_device(args.gpu, args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(model), S220_NT='2', E2V2_KVC='1', S220_E2B_ALL='1',
                      E2V2_CFG='0', E2V2_OUT_GAIN='0.5', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0, str(args.upstream));sys.path.insert(0, str(args.upstream / 'sophon_expressive'))
    from sophon_expressive.e2_model import load_all

    # Reproduce the exact original seeded construction, including the
    # non-serialized harmonic source noise table, while keeping the unrelated
    # frozen E2 model on CPU. Only the actual native vocoder is GPU resident.
    torch.manual_seed(SEED)
    adapter, decoder, speaker, hift, config = load_all('cpu')
    if config['soft_g'] != 0:
        raise ValueError('Unexpected native soft speech-code path')
    del adapter, decoder, speaker
    hift = hift.cuda().eval().requires_grad_(False)
    for module in hift.modules():
        if parametrize.is_parametrized(module, 'weight'):
            parametrize.remove_parametrizations(module, 'weight')
    prepare_native_source(hift)
    base = hift.conv_pre
    if (hift.f0_predictor.condnet[0].causal_padding != plan['geometry']['pitch_right_frames']
            or hift.conv_pre_look_right != plan['geometry']['conv_right_frames']):
        raise ValueError('Original native decoder/F0 window geometry changed')
    checkpoint = fit / 'context-correction.safetensors'
    if digest(checkpoint) != plan['checkpoint_sha256']:
        raise ValueError('Learned native contextual correction checkpoint changed')
    correction = NativeHiFTContextCorrection(**plan['model']).cuda().eval().requires_grad_(False)
    correction.load_state_dict(load_file(checkpoint, device='cuda'), strict=True)
    wrappers = {arm: NativeHiFTContextInput(base, correction, strength).eval() for arm, strength in plan['strengths'].items()}
    pitch_state = {name: value.detach().clone() for name, value in hift.f0_predictor.state_dict().items()}
    for arm in wrappers:
        (args.out / arm / 'audio').mkdir(parents=True)

    def replay(mel, windows, module):
        hift.conv_pre = module
        pitch = []
        def observe(window, prediction):
            pitch.append(sha256(prediction.detach().cpu().contiguous().numpy().tobytes()).hexdigest())
        audio = render_native_source(hift, mel, windows, observe_pitch=observe, pitch_reference=mel)
        return audio, pitch

    results = []
    with torch.no_grad():
        for row in plan['rows']:
            name = row['id'];prior = row['approved_pcm']
            if digest(Path(row['mel_file'])) != row['mel_sha256'] or digest(Path(prior['file'])) != prior['sha256']:
                raise ValueError('Original emitted PCM or feature file changed')
            mel = load_file(row['mel_file'], device='cuda')['approved'].float()
            windows = waveform_windows(hift, mel.shape[-1], mel.device)
            if [(w.start, w.stop) for batch in windows for w in batch] != list(window_spans(mel.shape[-1], plan['geometry'])):
                raise ValueError('Feature-training windows differ from actual native decoder geometry')
            audio, pitch = replay(mel, windows, base)
            if pcm16_bytes(audio) != wave_payload(Path(prior['file'])) or audio.numel() != prior['samples']:
                raise ValueError(f'Cached original E2 mel did not reproduce actual approved native PCM: {name}')
            if not results:
                zero = NativeHiFTContextInput(base, correction, 0.).eval()
                replayed, zero_pitch = replay(mel, windows, zero)
                if not torch.equal(replayed, audio) or pitch != zero_pitch:
                    raise ValueError('Zero native context correction changed original emitted PCM or pitch')
                write_json(args.out / 'ready.json', {'gpu': args.gpu, 'pid': os.getpid(), 'cases': len(plan['rows']),
                    'zero_exact': True, 'original_pcm_exact': True})
            record = {'id': name, 'approved': prior, 'pitch_sha256': pitch, 'arms': {}}
            for arm, module in wrappers.items():
                candidate, candidate_pitch = replay(mel, windows, module)
                if candidate_pitch != pitch or candidate.numel() != audio.numel():
                    raise ValueError('Learned context correction changed original native pitch or sample clock')
                path = args.out / arm / 'audio' / f'{name}.wav'
                record['arms'][arm] = {'file': str(path), 'sha256': save_audio(path, candidate), 'samples': candidate.numel(),
                                       'original_pitch_exact': True}
            results.append(record)
            print(f'render {len(results)}/{len(plan["rows"])} {name}', flush=True)
    if any(not torch.equal(pitch_state[name], tensor) for name, tensor in hift.f0_predictor.state_dict().items()):
        raise ValueError('Original native pitch predictor state changed')
    write_json(args.out / 'capture.json', {'scope': plan['scope'], 'registration_sha256': args.plan_sha256,
        'checkpoint_sha256': plan['checkpoint_sha256'], 'original_f0_state_exact': True,
        'original_pcm_exact': len(results), 'peak_reserved_mib': torch.cuda.max_memory_reserved()/1024**2, 'rows': results})


def score(args):
    import torch
    from speechbrain.inference.classifiers import EncoderClassifier

    from audit_chunk_seams import pcm16
    from fit_native_e2_acoustic_retention import identity
    from fit_native_e2_source_pitch import coherent_score, pass_guards, summarize
    from prepare_native_e2_transcript_teacher import TranscriptTeacher
    from probe_native_e2_overlap_context import phase_bands
    from compare_provider_packet_phase import BANDS
    from training_suite.evals.transcription import word_error_counts

    plan = read_pinned(args.out / 'registration.json', args.plan_sha256)
    verify_manifest(args.out / 'render-evidence.sha256')
    verify_manifest(args.teacher / 'evidence.sha256')
    rendered = read_pinned(args.out / 'capture.json', digest(args.out / 'capture.json'))
    if rendered['registration_sha256'] != args.plan_sha256 or rendered['original_pcm_exact'] != len(plan['rows']):
        raise ValueError('Complete original native PCM capture is required')
    torch.set_num_threads(args.threads)
    teacher = TranscriptTeacher(args.teacher, 'cpu')
    manifest = read_pinned(args.speaker_manifest, digest(args.speaker_manifest))
    for name, pin in manifest['files'].items():
        if digest(args.speaker_teacher / name) != pin:
            raise ValueError('Original native speaker teacher changed')
    speaker = EncoderClassifier.from_hparams(source=str(args.speaker_teacher), savedir=str(args.out / 'speaker'),
        overrides={'pretrained_path': str(args.speaker_teacher)}, run_opts={'device': 'cpu'}).eval().requires_grad_(False)
    measurement = read_pinned(args.teacher / 'measurement.json', digest(args.teacher / 'measurement.json'))
    if measurement['device'] != 'cpu' or measurement['teacher_sha256'] != digest(args.teacher / 'teacher.json'):
        raise ValueError('Existing training-only recognizer archive has different settings')
    cache = {(arm['sha256'], row['text']): {key: arm[key] for key in ('decoded', 'edits', 'words')}
             for row in measurement['rows'] for arm in row['arms'].values()}
    feature_fit = Path(plan['fit'])
    verify_manifest(feature_fit / 'evidence.sha256')
    if digest(feature_fit / 'evidence.sha256') != plan['fit_evidence_sha256']:
        raise ValueError('Actual native context feature fitting evidence changed')
    features = read_pinned(feature_fit / 'fit.json', digest(feature_fit / 'fit.json'))
    feature_rows = {row['id']: row for row in features['rows']}
    journal = args.out / 'scored-cases'
    journal.mkdir(exist_ok=True)
    score_identity = {'registration_sha256': args.plan_sha256, 'capture_sha256': digest(args.out / 'capture.json'),
                      'teacher_sha256': digest(args.teacher / 'teacher.json'), 'speaker_manifest_sha256': digest(args.speaker_manifest)}
    baseline, candidates = [], {arm: [] for arm in plan['strengths']}
    exact_asr_reuse = fresh_asr = 0
    by_id = {row['id']: row for row in rendered['rows']}
    with torch.no_grad():
        for row in plan['rows']:
            name = row['id'];take = by_id[name]
            prior = take['approved'];members = {'approved': prior, **take['arms']}
            target = feature_rows[name]
            original_mse, predicted_mse, prediction_power = (target[key] for key in (
                'baseline_target_mse', 'predicted_target_mse', 'correction_mse'))
            case_path = journal / f'{name}.json'
            if case_path.exists():
                case = read_pinned(case_path, digest(case_path))
                if (case['identity'] != score_identity or case['id'] != name or case['arms'].keys() != members.keys()
                        or any(case['arms'][arm]['sha256'] != member['sha256'] or digest(Path(member['file'])) != member['sha256']
                               for arm, member in members.items())):
                    raise ValueError('Completed native scoring case changed')
                records = case['arms']
            else:
                reference = pcm16(Path(prior['file']), prior['sha256'])
                embedding = identity(speaker, torch.from_numpy(reference.copy()).float())
                source = phase_bands(pcm16(Path(row['source']), row['source_sha256']))
                common = {'id': name, 'kind': row['kind'], 'mode': row['mode'], 'source_phase': source}
                records = {}
                for arm, item in members.items():
                    audio = reference if arm == 'approved' else pcm16(Path(item['file']), item['sha256'])
                    waveform = torch.from_numpy(audio.copy()).float()
                    key = (item['sha256'], row['text']);reused = key in cache
                    if not reused:
                        decoded = teacher.decoded(teacher.logits(waveform))
                        edits, count = word_error_counts(row['text'], decoded)
                        cache[key] = {'decoded': decoded, 'edits': edits, 'words': count}
                    # The CPU optimizer measured ||target||², ||prediction||²,
                    # and ||prediction-target||² on exactly the same windows.
                    # Recover the full-target MSE for either native strength.
                    strength = plan['strengths'].get(arm, 0.)
                    target_mse = max(0., original_mse + strength**2 * prediction_power
                                     - strength * (original_mse + prediction_power - predicted_mse))
                    records[arm] = {**common, **item, **cache[key], 'phase': phase_bands(audio), 'target_mse': target_mse,
                        'approved_identity': float(identity(speaker, waveform) @ embedding), 'pitch_abs_hz': 0.,
                        'exact_recognition_reuse': reused}
                temporary = case_path.with_suffix('.tmp')
                if temporary.exists():
                    temporary.unlink()
                write_json(temporary, {'identity': score_identity, 'id': name, 'arms': records})
                temporary.replace(case_path)
            for arm, record in records.items():
                key = (record['sha256'], row['text'])
                cache[key] = {key: record[key] for key in ('decoded', 'edits', 'words')}
                exact_asr_reuse += int(record['exact_recognition_reuse'])
                fresh_asr += int(not record['exact_recognition_reuse'])
                if arm == 'approved':
                    baseline.append(record)
                else:
                    candidates[arm].append(record)
            print(f'score {len(baseline)}/{len(plan["rows"])} {name}', flush=True)
    base_summary = summarize(baseline);base_score = coherent_score(base_summary)
    decisions = {}
    for arm, rows in candidates.items():
        gates, summary = pass_guards(rows, baseline, base_summary, base_score)
        gates['original_native_f0_exact'] = all(row['original_pitch_exact'] for row in rows)
        gates['native_rehearsal_320ms_retained'] = all(summary[kind]['bands'][band]['16']['coherent_amplitude_db'] <=
            base_summary[kind]['bands'][band]['16']['coherent_amplitude_db'] + .02
            for kind in summary if kind.startswith('default-') for band in BANDS
            if summary[kind]['bands'][band]['16']['count'])
        decisions[arm] = {'gates': gates, 'summary': summary, 'rows': rows, 'coherent_score': coherent_score(summary)}
    eligible = [arm for arm in decisions if all(decisions[arm]['gates'].values())]
    selected = min(eligible, key=lambda arm: decisions[arm]['coherent_score']) if eligible else None
    write_json(args.out / 'decision.json', {'scope': plan['scope'], 'registration_sha256': args.plan_sha256,
        'capture_sha256': digest(args.out / 'capture.json'), 'checkpoint_sha256': plan['checkpoint_sha256'],
        'baseline': base_summary, 'baseline_score': base_score, 'candidates': decisions, 'selected_candidate': selected,
        'logical_recognition_members': len(baseline) * (len(candidates)+1),
        'exact_recognition_reuses': exact_asr_reuse, 'distinct_new_recognition_members': fresh_asr})
    print({'selected_candidate': selected, 'gates': {arm: item['gates'] for arm,item in decisions.items()},
           'exact_asr_reuse': exact_asr_reuse, 'fresh_asr': fresh_asr}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'capture', 'score'))
    for name in ('fit', 'source-fit', 'out', 'upstream', 'teacher', 'speaker-teacher', 'speaker-manifest'):
        cli.add_argument('--' + name, type=Path, required=name == 'out')
    cli.add_argument('--plan-sha256');cli.add_argument('--gpu');cli.add_argument('--memory-mib', type=int)
    cli.add_argument('--threads', type=int, default=2)
    args = cli.parse_args()
    {'register': register, 'capture': capture, 'score': score}[args.mode](args)
