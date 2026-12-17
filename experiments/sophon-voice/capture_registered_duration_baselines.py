"""Recapture fitting-only neutral speech on the approved E2 and test published terminal weights."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import importlib
import os
from pathlib import Path
import sys

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets


def register(args):
    source = read_pinned(args.source, args.source_sha256)
    groups = {}
    for row in source['fitting_rows']:
        if row['partition'] != 'fit':
            raise ValueError('Only fitting speech is eligible for this baseline intake')
        text = row['text']
        pin = sha256(text.encode()).hexdigest()
        identifier = pin[:24]
        if identifier not in groups:
            groups[identifier] = {'id': identifier, 'text': text, 'seed': int(pin[:8], 16), 'targets': []}
        groups[identifier]['targets'].append(row['id'])
    report = {'scope': 'All distinct original fitting scripts, matched neutral native baseline and published punctuation component. Both use the approved E2, same voice and per-case seed. Preserve all source targets and misses. No held text or per-script runtime rule.',
              'source_sha256': args.source_sha256, 'audit_sha256': args.audit_sha256,
              'punctuation_sha256': args.punctuation_sha256, 'rows': list(groups.values())}
    args.out.mkdir(mode=0o700, exist_ok=True)
    path = args.out / 'registration.json'
    if path.exists():
        if read_pinned(path, digest(path)) != report:
            raise ValueError('Baseline intake registration changed')
    else:
        write_json(path, report)
    print(f'{len(groups)} distinct fitting scripts, {sum(len(row["targets"]) for row in groups.values())} registered style/script targets', flush=True)
    return report


def capture(args, plan):
    from host_talker_embeddings import keep_graph_weights_in_native_precision, use_host_embeddings
    from training_suite.training.sophon_voice.latent_targets import capture_targets, delivery_panel_digest

    audit = read_pinned(args.audit, args.audit_sha256)
    punctuation = read_pinned(args.punctuation, args.punctuation_sha256)
    if (_verified_sources(args.upstream, audit['source_revision']) != audit['upstream_sources']
            or punctuation['native_source_revision'] != audit['source_revision']
            or punctuation['base_talker_sha256'] != audit['assets']['talker220/model.safetensors']['sha256']
            or punctuation['voice_sha256'] != audit['conditioning']['sha256']
            or not all(punctuation['evidence']['gates'].values())):
        raise ValueError('The native baseline and optional punctuation component require their original qualified assets')
    verify_speech_assets(args.model, audit)
    source = (args.upstream / 'sophon_expressive').resolve()
    sys.path.insert(0, str(source))
    spec = importlib.import_module('talker220_model')
    if Path(spec.__file__).resolve() != source / 'talker220_model.py':
        raise ValueError('Native baseline Talker source changed')
    use_host_embeddings(spec)
    keep_graph_weights_in_native_precision(spec, decoder=True)
    panel = [(row['id'], 'en', row['text']) for row in plan['rows']]
    seeds = {row['id']: row['seed'] for row in plan['rows']}
    conditions = dict.fromkeys(seeds)
    identity = {'arm': args.arm, 'model': audit['model'], 'voice_sha256': audit['conditioning']['sha256'],
                'upstream_commit': audit['source_revision'], 'audit_sha256': args.audit_sha256,
                'weight_storage': 'host_embeddings_native_graph_precision', 'panel_sha256': digest(args.out / 'registration.json'),
                'delivery_panel_sha256': delivery_panel_digest(conditions, seeds),
                'selected_e2_sha256': audit['assets']['e2/model.safetensors']['sha256'],
                'punctuation_fit_sha256': args.punctuation_sha256 if args.arm == 'punctuation' else None}
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    result = capture_targets(upstream=args.upstream, model_dir=args.model, output=args.out / args.arm, panel=panel,
                             seed=20261218, lease_gpu=args.gpu, memory_mib=args.memory_mib, identity=identity,
                             max_audio_hours=.5, track_cursors=True, track_advance=True, track_text_memory=True,
                             independent_render_phase=True, delivery_conditions=conditions, case_seeds=seeds,
                             punctuation_fit=punctuation if args.arm == 'punctuation' else None)
    if result['completed'] != len(panel) or result['replay_exact'] != len(panel):
        raise ValueError('Every baseline case must retain an exact native replay')


def stage(args, plan):
    rows = []
    arms = ('stock', 'punctuation')
    captures = {arm: read_pinned(args.out / arm / 'summary.json', digest(args.out / arm / 'summary.json')) for arm in arms}
    expected = {row['id'] for row in plan['rows']}
    for arm, capture in captures.items():
        if ({row['id'] for row in capture['rows']} != expected
                or capture['completed'] != capture['replay_exact'] or capture['completed'] != len(expected)):
            raise ValueError(f'Incomplete {arm} baseline denominator')
    indexed = {arm: {row['id']: row for row in capture['rows']} for arm, capture in captures.items()}
    for row in plan['rows']:
        takes = {}
        for arm in arms:
            saved = indexed[arm][row['id']]
            waveform = args.out / arm / f'{row["id"]}.wav'
            frames = args.out / arm / f'{row["id"]}.safetensors'
            if (saved['tagged_text'] != row['text'] or digest(waveform) != saved['waveform_sha256']
                    or digest(frames) != saved['latent_sha256']):
                raise ValueError('Native baseline PCM, text or frames changed')
            body = saved['advance_dynamics'][:saved['latent_shape'][0]]
            forced = [step[0] for step in body if step[3] >= 19 and step[4] == step[1]+1 and step[5] == step[4]]
            takes[arm] = {'status': 'captured', 'file': str(waveform.relative_to(args.out)),
                          'sha256': saved['waveform_sha256'], 'samples': saved['replay_samples'],
                          'frames': str(frames.relative_to(args.out)), 'frames_sha256': saved['latent_sha256'],
                          'forced_advance_frames': forced, 'native_frames': saved['latent_shape'][0]}
        rows.append({**row, 'baseline': takes['stock'], 'grades': {'punctuation': takes['punctuation']}})
    write_json(args.out / 'summary.json', {'scope': plan['scope'], 'registration_sha256': digest(args.out / 'registration.json'),
                                         'captures': {arm: digest(args.out / arm / 'summary.json') for arm in arms}, 'rows': rows})


def score(args, plan):
    from compare_native_expression import verified_word_clocks, word_catalog

    root = args.out
    report = read_pinned(root / 'summary.json', digest(root / 'summary.json'))
    aliases = read_pinned(root / 'logical-audio.json', digest(root / 'logical-audio.json'))['aliases']
    clocks = verified_word_clocks(root, word_catalog(root))
    physical = {row['id']: row for row in read_pinned(root / 'audibility.json', digest(root / 'audibility.json'))['rows']}
    speaker = {row['id']: row for row in read_pinned(root / 'speaker.json', digest(root / 'speaker.json'))['rows']}
    rows = []
    for row in report['rows']:
        name = row['id']
        stock, candidate = aliases[f'{name}:baseline'], aliases[f'{name}:punctuation']
        a, w, _ = clocks[stock]; b, z, _ = clocks[candidate]
        before, after = physical[stock], physical[candidate]
        forces = [len(row['baseline']['forced_advance_frames']), len(row['grades']['punctuation']['forced_advance_frames'])]
        rows.append({'id': name, 'text': row['text'], 'targets': row['targets'], 'stock_edits': a, 'punctuation_edits': b,
                     'lost_supported_words': sorted(set(w)-set(z)), 'lost_final': before['final_word_supported'] and not after['final_word_supported'],
                     'stock_forced_advances': forces[0], 'punctuation_forced_advances': forces[1],
                     'original_peak_breach': before['full_scale_samples'] != 0 or before['oversampled_peak_dbfs'] > 0,
                     'candidate_peak_breach': after['full_scale_samples'] != 0 or after['oversampled_peak_dbfs'] > 0,
                     'same_pcm': row['baseline']['sha256'] == row['grades']['punctuation']['sha256'], 'speaker': speaker[name]})
    result = {'scope': 'Complete fitting-only matched neutral native baseline and published terminal component, both-clock word and original-level PCM checks. Independent held deployment gate remains separate.',
              'registered': len(plan['rows']), 'rows': rows,
              'identical': sum(row['same_pcm'] for row in rows),
              'stock_dual_exact': sum(not any(row['stock_edits']) for row in rows),
              'punctuation_dual_exact': sum(not any(row['punctuation_edits']) for row in rows),
              'stock_forced_advances': sum(row['stock_forced_advances'] for row in rows),
              'punctuation_forced_advances': sum(row['punctuation_forced_advances'] for row in rows),
              'lost_words': sum(bool(row['lost_supported_words']) for row in rows), 'lost_finals': sum(row['lost_final'] for row in rows)}
    write_json(root / 'baseline-decision.json', result)
    print({key: value for key, value in result.items() if key != 'rows'}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'capture', 'stage', 'score'))
    for name in ('source', 'audit', 'punctuation', 'model', 'upstream', 'out'):
        parser.add_argument('--' + name, type=Path, required=name in ('source', 'out'))
    for name in ('source-sha256', 'audit-sha256', 'punctuation-sha256', 'gpu'):
        parser.add_argument('--' + name, required=name != 'gpu')
    parser.add_argument('--arm', choices=('stock', 'punctuation'))
    parser.add_argument('--memory-mib', type=int)
    args = parser.parse_args()
    plan = register(args)
    if args.mode != 'register':
        {'capture': capture, 'stage': stage, 'score': score}[args.mode](args, plan)
