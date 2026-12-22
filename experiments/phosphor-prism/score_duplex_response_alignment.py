"""Measure frozen acoustic-response and media-retention outputs on a sealed partition."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import time
import wave

import httpx
from jsonschema import Draft202012Validator
from sophon_harness.ornith import _audio_part
from training_suite.evals.audio_bridge import parse_tagged_audio_evidence
from training_suite.evals.transcription import word_error_rate
from training_suite.sophon_affect import split_affect
from training_suite.sophon_speculative_response import (
    DIRECT_AUDIO_RESPONSE_INSTRUCTION, DIRECT_AUDIO_RESPONSE_PROMPT, DIRECT_AUDIO_RESPONSE_SCHEMA,
    DIRECT_AUDIO_RESPONSE_V2_PROMPT, DIRECT_AUDIO_RESPONSE_V2_SCHEMA,
)
from training_suite.training.audio_bridge_training import MEDIA_SYSTEM_PROMPT, MEDIA_INSTRUCTION


def pcm_for(row):
    path = Path(row['audio'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != row['audio_sha256']:
        raise ValueError(f'changed source PCM: {row["id"]}')
    with wave.open(str(path), 'rb') as stream:
        if stream.getparams()[:3] != (1, 2, 16000):
            raise ValueError(f'unsupported source PCM: {row["id"]}')
        return stream.readframes(stream.getnframes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--endpoint', default='http://127.0.0.1:18215/v1/chat/completions')
    parser.add_argument('--partition', choices=('validation', 'test'), default='test')
    parser.add_argument('--response-version', choices=('1', '2'), default='2')
    args = parser.parse_args()
    source = args.manifest.read_bytes()
    cases = [row for line in source.splitlines() if (row := json.loads(line))['split'] == args.partition]
    args.output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    speech_wers, timings = [], []
    response_prompt = DIRECT_AUDIO_RESPONSE_V2_PROMPT if args.response_version == '2' else DIRECT_AUDIO_RESPONSE_PROMPT
    response_schema = DIRECT_AUDIO_RESPONSE_V2_SCHEMA if args.response_version == '2' else DIRECT_AUDIO_RESPONSE_SCHEMA
    with httpx.Client(timeout=120) as client, (args.output / 'cases.jsonl').open('x', buffering=1) as log:
        for index, row in enumerate(cases, 1):
            media = row['objective'] == 'media_perception'
            prompt, instruction = ((MEDIA_SYSTEM_PROMPT, MEDIA_INSTRUCTION) if media else
                                   (response_prompt, DIRECT_AUDIO_RESPONSE_INSTRUCTION))
            pcm = pcm_for(row)
            payload = {'model': 'phosphor', 'messages': [{'role': 'system', 'content': prompt},
                       {'role': 'user', 'content': [_audio_part(pcm), {'type': 'text', 'text': instruction}]}],
                       'temperature': 0, 'max_tokens': 256, 'chat_template_kwargs': {'enable_thinking': False}}
            if not media:
                payload['response_format'] = {'type': 'json_schema', 'json_schema': {
                    'name': 'native_acoustic_response', 'strict': True, 'schema': response_schema}}
            result = {'id': row['id'], 'audio_sha256': row['audio_sha256'], 'objective': row['objective'],
                      'reference': row['transcript'], 'target': row['assistant_target'], 'source': row['source']}
            reading = row.get('evaluation_kind') == 'reading'
            if media:
                counts['media_speech' if row['transcript'] else 'media_nonspeech'] += 1
            else:
                counts['response_attempted'] += 1
                counts['reading_attempted'] += int(reading)
            started = time.monotonic()
            try:
                response = client.post(args.endpoint, json=payload)
                response.raise_for_status()
                output = response.json()['choices'][0]['message']['content']
                result['output'] = output
                if media:
                    evidence = parse_tagged_audio_evidence(output)
                    result['valid'] = evidence['valid']
                    if row['transcript']:
                        wer = word_error_rate(row['transcript'], evidence['speech_transcript'])
                        result['wer'] = wer
                        counts['media_exact'] += int(wer == 0 and evidence['valid'])
                    else:
                        counts['media_no_false_speech'] += int(evidence['valid'] and not evidence['speech_transcript'])
                else:
                    answer = json.loads(output)
                    valid = Draft202012Validator(response_schema).is_valid(answer)
                    result['valid'] = valid
                    result['decision_correct'] = valid and answer['decision'] == row['decision']
                    counts['decision_correct'] += int(result['decision_correct'])
                    if reading:
                        expected_cue, expected_words = split_affect(json.loads(row['assistant_target'])['speech'])
                        observed_cue, observed_words = split_affect(answer['speech'])
                        result['reading_wer'] = word_error_rate(expected_words, observed_words)
                        result['cue_match'] = expected_cue == observed_cue
                        counts['reading_exact'] += int(valid and result['reading_wer'] == 0)
                        counts['reading_cue_match'] += int(valid and result['cue_match'])
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
                result['error'] = str(error)
                result['valid'] = False
                counts['errors'] += 1
            if media and row['transcript']:
                speech_wers.append(result.get('wer', 1.))
            result['elapsed_s'] = time.monotonic() - started
            timings.append(result['elapsed_s'])
            counts['valid'] += int(result['valid'])
            log.write(json.dumps(result, ensure_ascii=False) + '\n')
            print(json.dumps({'id': row['id'], 'done': index, 'total': len(cases), 'valid': result['valid'],
                              'elapsed_s': result['elapsed_s']}), flush=True)
    report = {'scope': 'native multimodal component, original PCM, no speaker or tool execution',
              'manifest_sha256': hashlib.sha256(source).hexdigest(), 'partition': args.partition,
              'response_version': args.response_version, 'logical_cases': len(cases), 'counts': counts,
              'media_mean_wer': statistics.mean(speech_wers) if speech_wers else None,
              'median_elapsed_s': statistics.median(timings)}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
