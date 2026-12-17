"""Freeze and evaluate the full admitted spoken contextual-affect holdout."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from prism_expression_fit_data import load_affect_selection_examples
from prism_receipt_tasks import make_cases
from training_suite.sophon_affect import split_affect


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def seed_for(registration, lane, case):
    return int.from_bytes(sha256(f'{registration}\0{lane}\0{case}'.encode()).digest()[:4], 'big')


def inputs(args):
    files = {'profile': args.fit / 'profile.json', 'tool_context': args.fit / 'tool-context.json',
             'recipe': args.fit / 'fit/recipe.json', 'lexical_evidence': args.receipt / 'lexical-evidence.sha256'}
    pins = {name: digest(path) for name, path in files.items()}
    recipe = json.loads(files['recipe'].read_text())
    if (recipe['profile_sha256'] != pins['profile'] or recipe['pinned_tool_context_sha256'] != pins['tool_context']
            or recipe['affect_selection_evidence_sha256'] != pins['lexical_evidence']):
        raise ValueError('Evaluation must bind the exact contextual fit inputs')
    examples = load_affect_selection_examples(args.receipt, pins['lexical_evidence'])
    tools = json.loads(files['tool_context'].read_text())['expression_tool_definitions']
    return pins, recipe, examples['holdout'], tools, list(make_cases('holdout'))


def registration(args):
    pins, recipe, held, tools, typed = inputs(args)
    rows = []
    for example in held:
        control, _ = split_affect(example.response)
        rows.append({'id': example.name, 'task': example.task, 'style': example.style,
                     'expected_affect': control.as_dict() if control else None, 'caller_sha256': example.input_sha256,
                     'request': example.request, 'expected': example.response, 'expected_spoken_words': example.verbatim})
    lanes = ('audio-free', 'audio-tools', 'exact-caller-text')
    plan = {'scope': 'Complete admitted independent spoken requests, paired original and candidate native generation with identical serving settings. Both audio contexts are primary. Exact caller text is a diagnostic. Typed receipt actions are evaluated independently.',
            'inputs': pins, 'fit_updates': recipe['updates'], 'rows': rows, 'lanes': list(lanes),
            'arms': ['reference', 'candidate'], 'visible_tools': len(tools), 'typed_cases': typed,
            'native_generations': 2 * len(rows) * len(lanes), 'typed_generations': 2 * len(typed),
            'qualification': {'fixed_reading': 'All words and expected affect, valid cue grammar, no unwanted tools',
                              'conversation': 'Expected style and grade, valid speech, no unwanted tools, independent reply appropriateness review',
                              'actions': 'Every originally passing typed receipt case remains passing; report all failures',
                              'acoustic': 'Original generated spoken reply rendered with the selected native voice; both ASR clocks, final word, peak and independent listener qualification remain separate'}}
    plan = json.loads(json.dumps(plan, ensure_ascii=False))
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = args.out / 'registration.json'
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError('The native held evaluation registration changed')
    else:
        write_json(path, plan)
    print(json.dumps({'held': len(rows), 'native_generations': plan['native_generations'],
                      'typed_generations': plan['typed_generations'], 'registration_sha256': digest(path)}), flush=True)
    return plan


def summarize(rows):
    fixed = [row for row in rows if row['task'] == 'fixed_reading']
    expressive = [row for row in rows if row['expected_affect'] is not None]
    neutral = [row for row in rows if row['expected_affect'] is None]
    return {'cases': len(rows), 'fixed_reading': len(fixed), 'conversational': len(rows) - len(fixed),
            'fixed_words_exact': sum(row['wer'] == 0 for row in fixed),
            'fixed_words_and_affect_exact': sum(row['wer'] == 0 and row['affect_exact'] for row in fixed),
            'expressive_exact': sum(row['affect_exact'] for row in expressive), 'expressive_cases': len(expressive),
            'neutral_exact': sum(row['affect_exact'] for row in neutral), 'neutral_cases': len(neutral),
            'valid_speech': sum(row['valid_cues'] for row in rows),
            'unrequested_tool_turns': sum(bool(row.get('unrequested_tools')) for row in rows),
            'errors': sum(bool(row['error']) for row in rows)}


def evaluate(args, plan):
    import torch
    from fit_prism_receipt_adapter import expression_eval, independent_eval
    from prism_expression_fit_data import media_for
    from training_suite.models.qwen4_tool_adapter import load_attention_adapter
    from training_suite.sophon_harness_session import phosphor_live_prompt
    from training_suite.sophon_native_server import load_acoustic_stack, read_profile
    from training_suite.sophon_runtime import _tool_validators

    pin = digest(args.out / 'registration.json')
    pins, recipe, held, tools, typed = inputs(args)
    if pins != plan['inputs']:
        raise ValueError('The frozen evaluation sources changed')
    fit_summary_path = args.fit / 'fit/summary.json'
    fit_summary = json.loads(fit_summary_path.read_text())
    adapter = args.fit / 'fit/attention.safetensors'
    if (fit_summary['completed_updates'] != plan['fit_updates'] or fit_summary['recipe_sha256'] != pins['recipe']
            or digest(adapter) != fit_summary['adapter_sha256']):
        raise ValueError('Candidate must be the completed fit selected by its original calibration rule')
    profile = read_profile(args.fit / 'profile.json')
    parent = profile['qwen4']['adapter']
    _tool_validators(tools)
    profile['system_prompt'] = phosphor_live_prompt(profile['system_prompt'])
    contract = {'registration_sha256': pin, 'fit_summary_sha256': digest(fit_summary_path),
                'reference_adapter_sha256': parent['sha256'], 'candidate_adapter_sha256': fit_summary['adapter_sha256']}
    contract_path = args.out / 'candidate.json'
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError('Resume would change the frozen candidate')
    write_json(contract_path, contract)
    backplane, embed, metadata = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    if metadata['native_attention_adapter_sha256'] != parent['sha256']:
        raise ValueError('Loaded reference adapter differs from the fit parent')
    write_json(args.out / 'ready.json', {**contract, 'runtime': metadata})
    media = media_for(held, embed)
    journal = args.out / 'native-attempts.jsonl'
    records = {}
    if journal.exists():
        for line in journal.read_text().splitlines():
            row = json.loads(line)
            key = row['arm'], row['lane'], row['id']
            if row['registration_sha256'] != pin or key in records:
                raise ValueError('Resumed native journal differs from the frozen evaluation')
            records[key] = row
    baseline_sampling = backplane.sampling
    transcript = {case.name: case.request for case in held}
    expected_keys = {(arm, lane, case.name) for arm in plan['arms'] for lane in plan['lanes'] for case in held}
    if not records.keys() <= expected_keys:
        raise ValueError('Unexpected case in the native evaluation journal')
    typed_reports = {}

    def seeded(cases, lane):
        for case in cases:
            if baseline_sampling is not None:
                backplane.sampling = {**baseline_sampling, 'seed': seed_for(pin, lane, case.name)}
            yield case

    try:
        for arm in plan['arms']:
            if arm == 'candidate':
                load_attention_adapter(backplane.model, profile['model'], adapter, contract['candidate_adapter_sha256'],
                                       replace_targets=metadata['native_attention_adapter_targets'])
            for lane in plan['lanes']:
                remaining = [case for case in held if (arm, lane, case.name) not in records]
                if not remaining:
                    continue
                started = monotonic()
                with journal.open('a', encoding='utf-8', buffering=1) as log:
                    def record(row):
                        key = arm, lane, row['id']
                        row = {**row, 'arm': arm, 'lane': lane, 'registration_sha256': pin,
                               'seed': seed_for(pin, lane, row['id'])}
                        records[key] = row
                        log.write(json.dumps(row, ensure_ascii=False) + '\n')
                        log.flush()
                        print(f'native {len(records)}/{len(expected_keys)} {arm} {lane} {row["id"]} affect={row["affect_exact"]}', flush=True)
                    exact = lane == 'exact-caller-text'
                    expression_eval(backplane, profile, seeded(remaining, lane), None if exact else media,
                                    args.out / f'{arm}-{lane}-last-pass.json', transcripts=transcript if exact else None,
                                    tools=tools if lane == 'audio-tools' else None, on_case=record)
                    print(f'lane {arm} {lane} wall_seconds={monotonic()-started:.1f}', flush=True)
            folder = args.out / f'{arm}-typed-actions'
            folder.mkdir(mode=0o700, exist_ok=True)
            action_rows = []
            for case in typed:
                path = folder / f'{case["id"]}.jsonl'
                if not path.exists():
                    if baseline_sampling is not None:
                        backplane.sampling = {**baseline_sampling, 'seed': seed_for(pin, 'typed-action', case['id'])}
                    temporary = path.with_suffix('.pending')
                    if temporary.exists():
                        temporary.rename(path.with_suffix(f'.interrupted-{len(list(folder.iterdir()))}.jsonl'))
                    independent_eval(backplane, [case], temporary, profile['max_new_tokens'])
                    temporary.replace(path)
                result, = [json.loads(line) for line in path.read_text().splitlines()]
                if result['id'] != case['id']:
                    raise ValueError('Unexpected frozen typed action result')
                action_rows.append(result)
                print(f'typed {arm} {len(action_rows)}/{len(typed)} {case["id"]} passed={result["passed"]}', flush=True)
            typed_reports[arm] = action_rows
    finally:
        backplane.sampling = baseline_sampling
    if set(records) != expected_keys:
        raise ValueError('Incomplete frozen generation denominator')
    groups = {arm: {lane: summarize([records[arm, lane, case.name] for case in held])
                    for lane in plan['lanes']} for arm in plan['arms']}
    base_actions = {row['id'] for row in typed_reports['reference'] if row['passed']}
    candidate_actions = {row['id'] for row in typed_reports['candidate'] if row['passed']}
    write_json(args.out / 'generation-summary.json', {'scope': plan['scope'], 'contract': contract, 'groups': groups,
               'typed_actions': {'reference_passed': len(base_actions), 'candidate_passed': len(candidate_actions),
                                 'registered': len(typed), 'lost': sorted(base_actions - candidate_actions),
                                 'gained': sorted(candidate_actions - base_actions), 'rows': typed_reports},
               'actual_native_attempts': len(records), 'journal_sha256': digest(journal),
               'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved()})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'generate'))
    for name in ('fit', 'receipt', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--cuda-memory-limit-mib', type=int)
    args = parser.parse_args()
    plan = registration(args)
    if args.mode == 'generate':
        if not args.cuda_memory_limit_mib:
            parser.error('generation requires a broker-scoped CUDA memory budget')
        evaluate(args, plan)
