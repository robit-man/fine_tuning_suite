"""Build native speech and first-action targets from independently verified existing audio receipts."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from sophon_harness.conversation_recovery import CONTROL_TOOL
from training_suite.sophon_speech import validate_speech_text


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def function_menu(tools):
    return [tool if 'function' in tool else {'type': 'function', 'function': tool} for tool in tools]


def native_calls(calls):
    result = []
    for call in calls:
        function = call.get('function', call)
        arguments = function['arguments']
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        result.append({'type': 'function', 'id': call['id'], 'function': {
            'name': function['name'], 'arguments': arguments}})
    return result


def admissible(calls, tools):
    schemas = {tool['function']['name']: tool['function']['parameters'] for tool in tools}
    return all(call['function']['name'] in schemas and Draft202012Validator(schemas[call['function']['name']]).is_valid(
        call['function']['arguments']) for call in calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--computer-registration', type=Path, required=True)
    parser.add_argument('--task-expansion', type=Path, action='append', default=[],
                        help='independently screened training-only repair corpus')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path('/eval/fine-tuning-suite/phosphor-prism/receipts')
    computer = root / 'prism-computer-use-eval.ewtAt6'
    original = root / 'prism-stratified-connector-fit.Ghm53w/prep'
    receipts = root / 'prism-read-receipt-curriculum.7CK5KO/examples.json'
    menus, turns = [], {}
    computer_rows = {}
    for row in read_jsonl(computer / 'dataset-r1.jsonl'):
        if len(row['messages']) == 2 and row['episode'].startswith('train-') and row.get('tools'):
            computer_rows.setdefault(row['episode'], function_menu(row['tools']))
    menus.extend(computer_rows.values())
    for row in json.loads(args.computer_registration.read_text())['rows']:
        if row.get('decision') != 'task' or row['id'] not in computer_rows:
            continue
        receipt = Path(row['source_receipt'])
        if hashlib.sha256(receipt.read_bytes()).hexdigest() != row['source_receipt_sha256']:
            raise ValueError('verified computer receipt changed')
        verified = json.loads(receipt.read_text())
        calls = []
        for event in verified['events']:
            if event['type'] == 'response.tool.call':
                calls.append(event)
            elif event['type'] == 'tool.result':
                break
        successful = {event['id'] for event in verified['events']
                      if event['type'] == 'tool.result' and event['status'] == 'ok'}
        if verified['outcome']['passed'] and calls and all(call['id'] in successful for call in calls):
            turns['verified-computer-training-' + row['id']] = (native_calls(calls), computer_rows[row['id']])
    for path in (original / 'train-verified-trajectory.jsonl', original / 'validation-verified-trajectory.jsonl'):
        for row in read_jsonl(path):
            tools = function_menu(row['tools'])
            if tools:
                menus.append(tools)
            first = next(message for message in row['messages'] if message['role'] == 'assistant')
            if first.get('tool_calls'):
                turns['trajectory-' + row['id']] = (native_calls(first['tool_calls']), tools)
    for row in json.loads(receipts.read_text())['rows']:
        first = next(message for message in (row.get('first') or row['conversation']) if message['role'] == 'assistant')
        if first.get('tool_calls'):
            calls = native_calls(first['tool_calls'])
            tools = next((menu for menu in menus if admissible(calls, menu)), None)
            if tools is not None:
                turns['receipt-' + row['id']] = (calls, tools)

    if not menus:
        raise ValueError('no existing native device tool schemas')
    original_rows = read_jsonl(args.manifest)
    extra_rows = []
    if args.task_expansion:
        from prepare_duplex_response_alignment import expansion
        for path in args.task_expansion:
            verified_identifiers = path / 'identifier-admission.json'
            extra_rows.extend(expansion(path, 'verified-computer-training', identifier_admission=
                                        verified_identifiers if verified_identifiers.exists() else None))
    original_ids = {row['id'] for row in original_rows}
    existing_hashes = {row['audio_sha256'] for row in original_rows}
    extra_ids = set()
    for row in extra_rows:
        if row['id'] in original_ids or row['id'] in extra_ids or row['audio_sha256'] in existing_hashes:
            raise ValueError(f'duplicate repaired task source: {row["id"]}')
        extra_ids.add(row['id'])
        existing_hashes.add(row['audio_sha256'])
    rows, counts = [], Counter()
    for row in [*original_rows, *extra_rows]:
        if row['objective'] == 'media_perception':
            rows.append(row)
            continue
        response = json.loads(row['assistant_target'])
        decision = response['decision']
        calls, tools = [], menus[0]
        speech = response['speech']
        if decision == 'task':
            native = turns.get(row['id'])
            if native is None or not admissible(*native):
                if row['id'] in extra_ids:
                    counts['excluded_unverified_repaired_action'] += 1
                    continue
                # Keep the previously verified decision as supervision when
                # exact matching native tool definitions are unavailable.
                rows.append(row)
                counts['task_decision_only'] += 1
                continue
            calls, tools = native
            speech = ''
        elif decision == 'elsewhere':
            calls = [{'type': 'function', 'id': 'disposition', 'function': {
                'name': CONTROL_TOOL['function']['name'], 'arguments': {'action': 'ignore'}}}]
            speech = ''
        elif decision != 'reply':
            rows.append(row)
            continue
        validate_speech_text(speech)
        tools = [*tools, CONTROL_TOOL] if not any(tool['function']['name'] == CONTROL_TOOL['function']['name'] for tool in tools) else tools
        if not admissible(calls, tools):
            raise ValueError(f'native call schema mismatch: {row["id"]}')
        rows.append({**row, 'objective': 'native_acoustic_turn', 'assistant_target': speech,
                     'tools': tools, 'native_tool_calls': calls, 'structured_reference': response})
        counts[f"{row['split']}_{decision}"] += 1
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / 'manifest.jsonl'
    output.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    print(json.dumps({'manifest_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
                      'source_manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                      'count': len(rows), 'native_counts': counts}), flush=True)


if __name__ == '__main__':
    main()
