"""Admit unused, already labeled provider speech into the native acoustic curriculum."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from audit_opening_breath import digest, write_json
from prepare_native_e2_flow_targets import MEL_SOURCE_SHA256
from prepare_native_e2_source_supplement import extract, load, reserved
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.data import transcript_digest
from training_suite.evals.transcription import word_error_counts


def register(args):
    base = load(args.base/'registration.json')
    previous = load(args.previous/'registration.json')
    held_text, held_audio = reserved(args.p0, args.base, args.teacher)
    manifest = load(args.p0/'deployable/libritts-r/manifest.json')
    for item in manifest['samples']:
        if item['split'] != 'train':
            held_text.add(transcript_digest(item['text_verbatim']))
            held_audio.add(item['audio']['sha256'])
    labels = sorted(args.archives.glob('**/labeled-corpus.json'))
    for path in labels:
        for row in load(path)['rows']:
            if row['split'] != 'train':
                held_text.add(transcript_digest(row['text']))
                if row.get('sha256'):
                    held_audio.add(row['sha256'])

    seen = {row['source_sha256'] for row in base['rows']}
    references = defaultdict(list)
    voice_ids = {'george': 'JBFqnCBsd6RMkjVDRZzb', 'jessica': 'cgSgspJ2msm6clMCkdW9'}
    for row in base['rows']:
        if row['kind'] == 'provider' and row['partition'] == 'fit' and row['style'] == 'neutral' and row.get('samples', 0) >= 48000:
            if row.get('provider_voice_id') and row['speaker'] in voice_ids and row['provider_voice_id'] != voice_ids[row['speaker']]:
                raise ValueError('Registered same-speaker reference changed provider identity')
            references[row['speaker']].append(row)

    archive_pins = []
    candidates = []
    omitted = []
    expected_ctc = load(args.teacher/'lexical/ctc/summary.json')['aligner_sha256']
    expected_whisper = load(args.teacher/'lexical/whisper.json')['asr_model_sha256']
    for label in labels:
        path = label.parent
        labeled = load(label)
        eligible = []
        for row in labeled['rows']:
            reason = None
            pin = row.get('sha256')
            text = row['text']
            if row['split'] != 'train' or not row['synthetic'] or row['status'] != 'captured' or not row['lexical_exact_both']:
                reason = 'Not word-exact original synthetic fitting speech'
            elif pin in seen:
                reason = 'Current fitting source or previously enrolled duplicate'
            elif transcript_digest(text) in held_text or pin in held_audio:
                reason = 'Reserved evaluation text or original audio'
            elif not (path/'label-evidence.sha256').is_file():
                reason = 'No sealed independent source label receipt'
            if reason:
                omitted.append({'id': row['id'], 'archive': str(path), 'source_sha256': pin, 'reason': reason})
            else:
                seen.add(pin)
                eligible.append(row)
        if not eligible:
            continue
        verify_manifest(path/'label-evidence.sha256')
        if (labeled['corpus_sha256'] != digest(path/'corpus.json') or
                labeled['ctc_sha256'] != digest(path/'ctc/summary.json') or
                labeled['whisper_sha256'] != digest(path/'whisper.json')):
            raise ValueError(f'Archive source evidence changed: {path}')
        ctc_doc = load(path/'ctc/summary.json')
        whisper_doc = load(path/'whisper.json')
        if (ctc_doc['aligner_sha256'] != expected_ctc or whisper_doc['asr_model_sha256'] != expected_whisper or
                ctc_doc['device'] != 'cpu' or whisper_doc['device'] != 'cpu' or whisper_doc['temperature_fallback']):
            raise ValueError(f'Archive recognizers differ from the pinned source word clocks: {path}')
        ctc = {row['parent']: row for row in ctc_doc['rows']}
        whisper = {row['id']: row for row in whisper_doc['rows']}
        archive_pins.append({'archive': str(path), 'label_evidence_sha256': digest(path/'label-evidence.sha256'),
                             'eligible': len(eligible)})
        for row in eligible:
            name, pin, text = row['id'], row['sha256'], row['text']
            a, b = ctc[name], whisper[name]
            source = path/row['file']
            if digest(source) != pin or a['hash'] != pin or b['input_sha256'] != pin:
                raise ValueError(f'Archived provider waveform changed: {name}')
            if word_error_counts(text, a['decoded'])[0] or word_error_counts(text, b['transcript'])[0]:
                raise ValueError(f'Archived exact-word label disagrees with verified clocks: {name}')
            voice = row['speaker']
            if voice_ids.setdefault(voice, row['provider_voice_id']) != row['provider_voice_id']:
                raise ValueError(f'Archived provider speaker identity changed: {voice}')
            candidate = {'id': f'archive-{name}-{pin[:10]}', 'kind': 'provider', 'speaker': voice,
                         'provider_voice_id': row['provider_voice_id'], 'family': row['script_family'], 'text': text,
                         'style': row['requested_style'], 'requested_cue': row.get('requested_cue'),
                         'requested_strength': row['requested_strength'], 'partition': 'fit', 'source': str(source),
                         'source_sha256': pin, 'samples': row['samples'], 'word_clock_source': str(label),
                         'original_corpus_id': name, 'auditor_assigned_affect': row.get('auditor_assigned_affect'),
                         'onset_labels': row.get('onset_labels'), 'word_clock_transcripts': row.get('word_clock_transcripts')}
            candidates.append(candidate)
            if candidate['style'] == 'neutral' and candidate['samples'] >= 48000:
                references[voice].append(candidate)

    accepted = []
    for row in candidates:
        options = [ref for ref in references[row['speaker']] if ref['source_sha256'] != row['source_sha256'] and
                   ref['family'] != row['family'] and transcript_digest(ref['text']) != transcript_digest(row['text'])]
        if not options:
            omitted.append({'id': row['id'], 'source_sha256': row['source_sha256'], 'reason': 'No independent fitting-only same-speaker neutral reference'})
            continue
        reference = min(options, key=lambda ref: (abs(ref['samples'] - 96000), sha256((row['id']+ref['id']).encode()).digest()))
        keys = ('id', 'kind', 'speaker', 'family', 'text', 'style', 'source', 'source_sha256', 'samples', 'partition')
        accepted.append({**row, 'reference': {key: reference[key] for key in keys}})
    if len({row['source_sha256'] for row in accepted}) != len(accepted):
        raise ValueError('Duplicate provider archive targets')
    args.out.mkdir(exist_ok=True)
    write_json(args.out/'admission.json', {'scope': 'Unused fitting-only original provider PCM confirmed by both sealed independent source word clocks; preserve requested and audited cue/provenance labels and protect reserved texts and audio. No new provider requests.',
        'base_registration_sha256': digest(args.base/'registration.json'), 'archives': archive_pins,
        'codec_sha256': previous['codec_sha256'], 'speaker_sha256': previous['speaker_sha256'],
        'extractor_sha256': previous['extractor_sha256'], 'mel_source_sha256': MEL_SOURCE_SHA256,
        'rows': accepted, 'omitted': omitted, 'kind_counts': dict(Counter(row['kind'] for row in accepted)),
        'speaker_counts': dict(Counter(row['speaker'] for row in accepted)), 'style_counts': dict(Counter(row['style'] for row in accepted)),
        'protected_text_count': len(held_text), 'protected_audio_count': len(held_audio)})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'extract'))
    for name in ('out', 'archives', 'base', 'previous', 'p0', 'teacher', 'frontend', 'upstream'):
        cli.add_argument('--'+name, type=Path)
    args = cli.parse_args()
    register(args) if args.mode == 'register' else extract(args)
