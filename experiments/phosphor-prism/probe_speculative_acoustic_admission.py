"""Screen direct acoustic response preparation on the original development panel."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time

import httpx
from sophon_harness.ornith import _audio_part
from training_suite.sophon_speculative_response import (
    DIRECT_AUDIO_RESPONSE_INSTRUCTION, DIRECT_AUDIO_RESPONSE_PROMPT, DIRECT_AUDIO_RESPONSE_SCHEMA,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = Path('/eval/fine-tuning-suite/phosphor-prism/receipts/ornith-workstation-native-read-development.m3rhle')
    panel = json.loads((source / 'development-panel.json').read_text())
    cases = []
    for row in panel:
        for kind, key in (('converse', 'no_tool'), ('act', 'with_tool')):
            if kind == 'converse' and row['id'] in ('kernel-description', 'packing-comparison'):
                continue
            name = row['id'] + '-' + kind
            pcm = (source / 'pcm' / f'{name}.pcm').read_bytes()
            cases.append((name, pcm, row[key], 'reply' if kind == 'converse' else 'task'))
    with httpx.Client(timeout=90) as client, (args.output / 'cases.jsonl').open('w', buffering=1) as log:
        for number, (name, pcm, reference, expected) in enumerate(cases, 1):
            started = time.monotonic()
            payload = {'model': 'phosphor', 'messages': [
                {'role': 'system', 'content': DIRECT_AUDIO_RESPONSE_PROMPT},
                {'role': 'user', 'content': [_audio_part(pcm), {'type': 'text', 'text': DIRECT_AUDIO_RESPONSE_INSTRUCTION}]}
            ], 'temperature': 0, 'max_tokens': 256, 'chat_template_kwargs': {'enable_thinking': False},
                'response_format': {'type': 'json_schema', 'json_schema': {
                    'name': 'acoustic_turn', 'strict': True, 'schema': DIRECT_AUDIO_RESPONSE_SCHEMA}}}
            try:
                response = client.post('http://127.0.0.1:18215/v1/chat/completions', json=payload)
                response.raise_for_status()
                content = response.json()['choices'][0]['message']['content']
                result = json.loads(content)
                error = None
            except (ValueError,httpx.HTTPError,KeyError,IndexError) as exc:
                result = {}
                error = str(exc)
            row = {'case': name, 'sha256': hashlib.sha256(pcm).hexdigest(), 'reference': reference,
                   'expected_decision': expected, 'result': result, 'elapsed_s': time.monotonic() - started, 'error': error}
            print(json.dumps(row), file=log, flush=True)
            print(json.dumps({'done': number, 'total': len(cases), 'case': name, 'decision': result.get('decision'),
                              'expected': expected, 'elapsed_s': round(row['elapsed_s'], 3)}), flush=True)


if __name__ == '__main__':
    main()
