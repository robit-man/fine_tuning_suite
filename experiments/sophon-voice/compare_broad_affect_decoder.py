"""Compare paired direct native delivery using identical text, voice and Talker, with stock versus approved E2."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import read_clocks, word_catalog
from training_suite.evals.transcription import word_error_counts


def verify_manifest(root, name):
    manifest = root / name
    for line in manifest.read_text().splitlines():
        expected, file = line.split(maxsplit=1)
        path = Path(file).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != expected:
            raise ValueError(f'Changed qualification artifact: {path}')
    return digest(manifest)


def load(root):
    evidence = verify_manifest(root, 'evidence.sha256')
    panel = read_pinned(root / 'registration.json', digest(root / 'registration.json'))
    capture = read_pinned(root / 'summary.json', digest(root / 'summary.json'))
    if capture['registration_sha256'] != digest(root / 'registration.json'):
        raise ValueError('Capture registration changed')
    rows = {row['id']: row for row in capture['rows']}
    if len(rows) != len(capture['rows']) or set(rows) != {row['id'] for row in panel['clips']}:
        raise ValueError('Incomplete or duplicate registered captures')
    catalog = word_catalog(root)
    captured = {key for key, row in rows.items() if row['status'] == 'captured'}
    if set(catalog) != captured:
        raise ValueError('Independent word clocks and captured waveform set differ')
    ctc, whisper = read_clocks(root, catalog)
    audio = read_pinned(root / 'audibility.json', digest(root / 'audibility.json'))
    physical = {row['id']: row for row in audio['rows']}
    if set(physical) != captured:
        raise ValueError('Physical scores must account for all captured clips')
    result = {}
    for clip in panel['clips']:
        key = clip['id']
        take = rows[key]
        if take['text'] != clip['text'] or take['cue'] != clip['cue']:
            raise ValueError(f'Registered direct input changed: {key}')
        if key not in captured:
            result[key] = {'captured': False, 'error': take.get('error')}
            continue
        file = root / catalog[key]['file']
        if catalog[key]['text'] != clip['text'] or digest(file) != take['sha256'] or not (
                take['sha256'] == ctc[key]['hash'] == whisper[key]['input_sha256'] == catalog[key]['waveform_sha256']):
            raise ValueError(f'Waveform/clock identity changed: {key}')
        decoded = [ctc[key]['decoded'], whisper[key]['transcript']]
        result[key] = {'captured': True, 'sha256': take['sha256'], 'samples': take['samples'],
                       'ctc_text': decoded[0], 'whisper_text': decoded[1],
                       'ctc_edits': word_error_counts(clip['text'], decoded[0])[0],
                       'whisper_edits': word_error_counts(clip['text'], decoded[1])[0],
                       'acoustic': physical[key]}
    return panel, result, evidence


def summarize(rows):
    result = {'registered': len(rows)}
    for arm in ('stock', 'approved'):
        captured = [row[arm] for row in rows if row[arm]['captured']]
        result[arm] = {'captured': len(captured), 'dual_exact': sum(item['acoustic']['both_transcripts_exact'] for item in captured),
                       'ctc_edits': sum(item['ctc_edits'] for item in captured), 'whisper_edits': sum(item['whisper_edits'] for item in captured),
                       'final_supported': sum(item['acoustic']['final_word_supported'] for item in captured)}
    pairs = [row for row in rows if row['stock']['captured'] and row['approved']['captured']]
    result['pairs'] = len(pairs)
    result['both_exact'] = sum(row['stock']['acoustic']['both_transcripts_exact'] and row['approved']['acoustic']['both_transcripts_exact'] for row in pairs)
    result['new_exact'] = sum(not row['stock']['acoustic']['both_transcripts_exact'] and row['approved']['acoustic']['both_transcripts_exact'] for row in pairs)
    result['lost_exact'] = sum(row['stock']['acoustic']['both_transcripts_exact'] and not row['approved']['acoustic']['both_transcripts_exact'] for row in pairs)
    result['lost_supported_final'] = sum(row['stock']['acoustic']['final_word_supported'] and not row['approved']['acoustic']['final_word_supported'] for row in pairs)
    result['gained_supported_final'] = sum(not row['stock']['acoustic']['final_word_supported'] and row['approved']['acoustic']['final_word_supported'] for row in pairs)
    result['identical_words_both_clocks'] = sum(all(row['stock'][field] == row['approved'][field] for field in ('ctc_text', 'whisper_text')) for row in pairs)
    result['identical_samples'] = sum(row['stock']['samples'] == row['approved']['samples'] for row in pairs)
    if pairs:
        result['median_sample_change'] = median(row['approved']['samples'] - row['stock']['samples'] for row in pairs)
    return result


def model_pins(root):
    pins = {}
    for line in (root / 'model-evidence.sha256').read_text().splitlines():
        expected, file = line.split(maxsplit=1)
        path = Path(file)
        key = next((part for part in ('model', 'presets') if part in path.parts), None)
        if key is None:
            raise ValueError('Unexpected registered native model path')
        relative = Path(*path.parts[path.parts.index(key):]).as_posix()
        if relative in pins or (root / relative).resolve() != path.resolve():
            raise ValueError('Native model registration differs from serving path')
        pins[relative] = expected
    return pins


def compare(args):
    stock_model, approved_model = model_pins(args.stock), model_pins(args.approved)
    decoder = 'model/e2/model.safetensors'
    if stock_model.keys() != approved_model.keys() or {key for key in stock_model if stock_model[key] != approved_model[key]} != {decoder}:
        raise ValueError('The matched native comparison must change only E2 weights')
    stock_panel, stock, stock_pin = load(args.stock)
    approved_panel, approved, approved_pin = load(args.approved)
    if stock_panel != approved_panel:
        raise ValueError('Native comparison must use the identical registered input panel')
    rows, grades = [], defaultdict(list)
    for clip in stock_panel['clips']:
        key = clip['id']
        row = {**clip, 'stock': stock[key], 'approved': approved[key]}
        rows.append(row)
        grades[clip['cue'][1] if clip['cue'] else 'neutral'].append(row)
    report = {'scope': 'Matched direct native 24 kHz PCM from identical registered Talker text, controls, voice and conditioning. The sole checkpoint substitution is the original E2 tensor file. Independent word estimates and measured sample counts; no physical listening claim.',
              'stock_evidence_sha256': stock_pin, 'approved_evidence_sha256': approved_pin,
              'stock_e2_sha256': stock_model[decoder], 'approved_e2_sha256': approved_model[decoder], 'summary': summarize(rows),
              'by_grade': {grade: summarize(items) for grade, items in grades.items()}, 'rows': rows}
    write_json(args.out, report)
    print(report['summary'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('stock', 'approved', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    compare(parser.parse_args())
