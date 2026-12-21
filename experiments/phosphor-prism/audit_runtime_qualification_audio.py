"""Independent original-PCM recognition for the frozen native voice panel."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from scipy.signal import resample_poly
from faster_whisper import WhisperModel

from run_runtime_qualification import atomic_json

MODEL = Path('/eval/speech-to-speech/cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf')
SETTINGS = {'language': 'en', 'beam_size': 3, 'vad_filter': False, 'condition_on_previous_text': False,
            'word_timestamps': True}


def words(text):
    text = re.sub(r'^\s*(?:\[affect=[^\]]+\]|<affect=[^>]+>)\s*', '', text, flags=re.I)
    text = re.sub(r'</affect>', '', text, flags=re.I)
    text = re.sub(r'</?(?:strong|em|b|i|u|mark)>', '', text, flags=re.I)
    return re.findall(r"\b[\w']+\b", text.casefold())


def compare(reference, result):
    expected, actual = words(reference), words(result.get('text', ''))
    # Word edit distance is a signal for review. Numeric speech formatting,
    # proper names and recognizer errors can also produce differences.
    previous = list(range(len(actual) + 1))
    for i, left in enumerate(expected, 1):
        current = [i]
        for j, right in enumerate(actual, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(left != right)))
        previous = current
    n = min(3, len(expected))
    return {'reference_words': len(expected), 'recognized_words': len(actual),
            'word_edit_rate': previous[-1] / max(1, len(expected)),
            'first_words_match': bool(n and actual[:n] == expected[:n]),
            'expected_first_words': expected[:n], 'recognized_first_words': actual[:n],
            'first_recognized_word_s': result['words'][0]['start'] if result.get('words') else None}


def pcm_signal(path, rate):
    if not path.is_file() or not path.stat().st_size:
        return None
    pcm = np.frombuffer(path.read_bytes(), dtype='<i2')
    samples = pcm.astype(np.float32) / 32768
    block = max(1, rate // 50)
    rms = np.array([float(np.sqrt(np.mean(samples[i:i+block] ** 2))) for i in range(0, len(samples), block)])
    threshold = max(10 ** (-50/20), float(rms.max()) * 10 ** (-35/20))
    audible = np.flatnonzero(rms >= threshold)
    return {'duration_s': len(samples)/rate,
            'first_signal_s': float(audible[0]*block/rate) if len(audible) else None,
            'last_signal_s': min(len(samples)/rate, float((audible[-1]+1)*block/rate)) if len(audible) else None,
            'peak_dbfs': float(20*np.log10(max(float(np.abs(samples).max()), 1/32768))),
            'clipped_sample_fraction': float(np.mean((pcm == -32768) | (pcm == 32767)))}


def audit(receipt, archives, follow=False):
    panel = json.loads((receipt / 'panel.json').read_text())
    output = receipt / 'audio-audit'
    output.mkdir(exist_ok=True)
    cache_file = output / 'recognition-cache.json'
    cache = {}
    for archive in archives:
        if archive.is_file():
            cache.update(json.loads(archive.read_text()))
    if cache_file.is_file():
        cache.update(json.loads(cache_file.read_text()))
    atomic_json(output / 'recognizer.json', {'model': str(MODEL), 'settings': SETTINGS,
                'device': 'cpu', 'compute_type': 'int8', 'cpu_threads': 4,
                'archive_caches': [str(p) for p in archives]})
    model = WhisperModel(str(MODEL), device='cpu', compute_type='int8', cpu_threads=4, local_files_only=True)
    fresh, hits = 0, 0

    def recognize(path, rate):
        nonlocal fresh, hits
        if not path.is_file() or not path.stat().st_size:
            return None
        pcm = path.read_bytes()
        digest = hashlib.sha256(pcm).hexdigest()
        key = f'{digest}:{rate}'
        if key in cache:
            hits += 1
            return cache[key]
        audio = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
        if rate != 16000:
            audio = resample_poly(audio, 16000, rate)
        segments, _ = model.transcribe(audio, **SETTINGS)
        segments = list(segments)
        result = {'text': ' '.join(s.text.strip() for s in segments),
                  'words': [{'word': w.word.strip(), 'start': w.start, 'end': w.end, 'probability': w.probability}
                            for s in segments for w in (s.words or [])],
                  'seconds': len(audio)/16000, 'pcm_sha256': digest}
        cache[key] = result
        fresh += 1
        atomic_json(cache_file, cache)
        return result

    for index, case in enumerate((t for g in panel['sessions'] for t in g['turns']), 1):
        path = receipt / 'results' / (case['id'] + '.json')
        if follow:
            deadline = time.monotonic() + 240
            while not path.is_file():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'No completed runtime result for {case["id"]}')
                time.sleep(2)
        row = json.loads(path.read_text()) if path.is_file() else {}
        given = recognize(receipt / 'input' / (case['id'] + '.pcm'), 16000)
        returned = recognize(receipt / 'results' / (case['id'] + '.pcm'), 24000)
        reply = ' '.join(row.get('reply', []))
        data = {'id': case['id'], 'input': given, 'input_comparison': compare(case['text'], given) if given else None,
                'output': returned, 'output_comparison': compare(reply, returned) if returned else None,
                'input_signal': pcm_signal(receipt / 'input' / (case['id'] + '.pcm'), 16000),
                'output_signal': pcm_signal(receipt / 'results' / (case['id'] + '.pcm'), 24000)}
        atomic_json(output / (case['id'] + '.json'), data)
        print('AUDIO', index, '/', panel['turn_count'], case['id'],
              'input=', given['text'][:100] if given else '', 'output=', returned['text'][:100] if returned else '', flush=True)
        atomic_json(output / 'progress.json', {'completed': index, 'total': panel['turn_count'],
                    'recognitions_new': fresh, 'recognitions_reused': hits})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('receipt', type=Path)
    parser.add_argument('--archive', type=Path, action='append', default=[])
    parser.add_argument('--follow', action='store_true', help='Wait for each active panel result before auditing it')
    args = parser.parse_args()
    audit(args.receipt, args.archive, follow=args.follow)
