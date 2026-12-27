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
from sophon_harness.ornith import OrnithBackplane, _audio_part
from sophon_harness.conversation_recovery import CONTROL_NAME
from training_suite.evals.audio_bridge import parse_tagged_audio_evidence
from training_suite.evals.transcription import word_error_rate
from training_suite.sophon_affect import split_affect
from training_suite.sophon_speculative_response import (
    DIRECT_AUDIO_RESPONSE_INSTRUCTION, DIRECT_AUDIO_RESPONSE_PROMPT, DIRECT_AUDIO_RESPONSE_SCHEMA,
    DIRECT_AUDIO_RESPONSE_V2_PROMPT, DIRECT_AUDIO_RESPONSE_V2_SCHEMA,
    DIRECT_AUDIO_RESPONSE_V3_PROMPT,
    NATIVE_ACOUSTIC_LIVE_PROMPT, NATIVE_ACOUSTIC_TURN_PROMPT,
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
    parser.add_argument('--response-version', choices=('1', '2', '3'), default='2')
    parser.add_argument('--text-control', action='store_true')
    parser.add_argument('--native-live-prompt', action='store_true',
                        help='Use the serving instructions for native acoustic turns and their text controls')
    args = parser.parse_args()
    native_prompt = NATIVE_ACOUSTIC_LIVE_PROMPT if args.native_live_prompt else NATIVE_ACOUSTIC_TURN_PROMPT
    source = args.manifest.read_bytes()
    cases = [row for line in source.splitlines() if (row := json.loads(line))['split'] == args.partition]
    if args.text_control:
        cases = [row for row in cases if row['objective'] != 'media_perception' and row['transcript']]
    args.output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    speech_wers, timings = [], []
    response_prompt = {'1': DIRECT_AUDIO_RESPONSE_PROMPT, '2': DIRECT_AUDIO_RESPONSE_V2_PROMPT,
                       '3': DIRECT_AUDIO_RESPONSE_V3_PROMPT}[args.response_version]
    response_schema = DIRECT_AUDIO_RESPONSE_SCHEMA if args.response_version == '1' else DIRECT_AUDIO_RESPONSE_V2_SCHEMA
    with httpx.Client(timeout=120) as client, (args.output / 'cases.jsonl').open('x', buffering=1) as log:
        for index, row in enumerate(cases, 1):
            media = row['objective'] == 'media_perception'
            native = row['objective'] == 'native_acoustic_turn'
            prompt = MEDIA_SYSTEM_PROMPT if media else native_prompt if native else response_prompt
            instruction = MEDIA_INSTRUCTION if media else DIRECT_AUDIO_RESPONSE_INSTRUCTION
            if args.text_control:
                content = 'Words heard: ' + row['transcript'] + '\n' + instruction
            else:
                content = [_audio_part(pcm_for(row)), {'type': 'text', 'text': instruction}]
            payload = {'model': 'phosphor', 'messages': [{'role': 'system', 'content': prompt},
                       {'role': 'user', 'content': content}],
                       'temperature': 0, 'max_tokens': 256, 'chat_template_kwargs': {'enable_thinking': False}}
            if native:
                payload.update(tools=row['tools'], tool_choice='auto')
            elif not media:
                payload['response_format'] = {'type': 'json_schema', 'json_schema': {
                    'name': 'native_acoustic_response', 'strict': True, 'schema': response_schema}}
            result = {'id': row['id'], 'audio_sha256': row['audio_sha256'], 'objective': row['objective'],
                      'reference': row['transcript'], 'target': row['assistant_target'], 'source': row['source']}
            reading = row.get('evaluation_kind') == 'reading'
            if media:
                counts['media_speech' if row['transcript'] else 'media_nonspeech'] += 1
            else:
                counts['response_attempted'] += 1
                counts['decision_' + row['decision'] + '_attempted'] += 1
                counts['reading_attempted'] += int(reading)
                counts['native_task_attempted'] += int(native and row['decision'] == 'task')
            started = time.monotonic()
            try:
                response = client.post(args.endpoint, json=payload)
                response.raise_for_status()
                message = response.json()['choices'][0]['message']
                output = message.get('content') or ''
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
                    if native:
                        turn = OrnithBackplane._decode(message, row['tools'])
                        schemas = {tool['function']['name']: tool['function']['parameters'] for tool in row['tools']}
                        valid = all(call.name in schemas and Draft202012Validator(schemas[call.name]).is_valid(call.arguments)
                                    for call in turn.calls) and bool(turn.calls or turn.text.strip())
                        decision, speech = ('task', turn.text) if turn.calls else ('reply', turn.text)
                        if len(turn.calls) == 1 and turn.calls[0].name == CONTROL_NAME:
                            disposition = turn.calls[0].arguments
                            decision, speech = ('elsewhere', '') if disposition.get('action') == 'ignore' else (
                                'reply', disposition.get('text', ''))
                        answer = {'decision': decision, 'speech': speech}
                        result['native_calls'] = [call.as_message_call() for call in turn.calls]
                        if row['decision'] == 'task':
                            observed_calls = [(call.name, call.arguments) for call in turn.calls]
                            expected_calls = [(call['function']['name'], call['function']['arguments']) for call in row['native_tool_calls']]
                            result['first_call_exact'] = observed_calls == expected_calls
                            result['first_tool_names_match'] = [name for name, _ in observed_calls] == [name for name, _ in expected_calls]
                            counts['native_first_call_exact'] += int(valid and result['first_call_exact'])
                            counts['native_first_tool_names_match'] += int(valid and result['first_tool_names_match'])
                    else:
                        answer = json.loads(output)
                        valid = Draft202012Validator(response_schema).is_valid(answer)
                    result['valid'] = valid
                    result['decision_correct'] = valid and answer['decision'] == row['decision']
                    counts['decision_correct'] += int(result['decision_correct'])
                    counts['decision_' + row['decision'] + '_correct'] += int(result['decision_correct'])
                    if reading:
                        expected = row['assistant_target'] if native else json.loads(row['assistant_target'])['speech']
                        expected_cue, expected_words = split_affect(expected)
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
    report = {'scope': 'native Thinker text evidence control' if args.text_control else
                       'native multimodal component, original PCM, no speaker or tool execution',
              'manifest_sha256': hashlib.sha256(source).hexdigest(), 'partition': args.partition,
              'response_version': args.response_version, 'native_live_prompt': args.native_live_prompt,
              'logical_cases': len(cases), 'counts': counts,
              'media_mean_wer': statistics.mean(speech_wers) if speech_wers else None,
              'median_elapsed_s': statistics.median(timings)}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
