"""Freeze canonical, preceding and continued Ornith on identical contextual and action inputs."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from evaluate_ornith_neutral_expansion import assess_cases, held, load, metrics, seal, verify_manifest
from prepare_ornith_speech_acts import hash_file


def register(args):
    plan = load(args.plan / 'plan.json')
    prior_plan_path = args.parent_plan / 'plan.json'
    previous = load(prior_plan_path)
    predecessor = load(args.parent_frozen / 'registration.json')
    original, expanded = held(previous), held(plan)
    if (predecessor['plan_sha256'] != hash_file(prior_plan_path) or set(predecessor['held_ids']) != set(original)
            or any(expanded.get(name) != row or plan['metadata'].get(name) != previous['metadata'][name] for name, row in original.items())):
        raise ValueError('Original frozen held native input changed')
    for name in ('source_snapshot', 'template_sha256', 'catalog_sha256', 'harness_source_sha256'):
        if previous[name] != plan[name]:
            raise ValueError(f'Frozen original native serving inputs changed: {name}')
    actions = [row for row in plan['validation'] if row['kind'] != 'affect_selection']
    if actions != [row for row in previous['validation'] if row['kind'] != 'affect_selection']:
        raise ValueError('Native action retention validation changed')
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    seal(args.out / 'registration.json', {'scope': 'Frozen canonical reference, actual preceding neutral-expanded and actual conversational continuation adapter. Reuse the verified earlier canonical and preceding generations for exactly identical prompts and weights, generate both on independently registered added holdout, and generate continuation over every held case. Original paired action/non-action native validation tokens also generated on all arms.',
        'plan_sha256': hash_file(args.plan / 'plan.json'), 'parent_plan_sha256': hash_file(prior_plan_path),
        'parent_frozen': str(args.parent_frozen), 'parent_registration_sha256': hash_file(args.parent_frozen / 'registration.json'),
        'canonical_adapter_sha256': predecessor['initial_adapter_sha256'], 'held_ids': list(expanded),
        'reused_ids': [name for name in expanded if name in original], 'new_ids': [name for name in expanded if name not in original],
        'action_ids': [row['id'] for row in actions], 'reused_generations': 2 * len(original),
        'logical_generations': 3 * (len(expanded) + len(actions)),
        'fresh_generations': 3 * (len(expanded) + len(actions)) - 2 * len(original)})
    print(load(args.out / 'registration.json')['logical_generations'], 'logical', load(args.out / 'registration.json')['fresh_generations'], 'fresh', flush=True)


def native_action_cases(model, tokenizer, plan, registration, output, arm, digest, schemas, harness, harness_deps):
    import torch
    from training_suite.evals.transcription import word_error_rate
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_speech import MARKUP, validate_speech_text

    sys.path.insert(0, str(harness))
    # The native model virtual environment does not include all portal schema
    # dependencies. Append the existing verified harness dependency directory.
    if str(harness_deps) not in sys.path:
        sys.path.append(str(harness_deps))
    from sophon_harness.ornith import OrnithBackplane

    def decode(value):
        if value.startswith('<think>'):
            _, close, value = value.partition('</think>')
            if not close:
                raise ValueError('Native reasoning did not terminate')
        result = OrnithBackplane._decode_tagged(value, schemas) if '<tool_call>' in value else NativeAssistantTurn(value.strip(), ())
        if result.text:
            validate_speech_text(result.text)
        calls = []
        for call in result.calls:
            arguments = dict(call.arguments)
            if call.name == 'safe_math_eval' and 'expression' in arguments:
                arguments['expression'] = ''.join(arguments['expression'].split())
            calls.append({'name': call.name, 'arguments': arguments})
        return result.text, calls

    folder = output / 'actions' / arm
    folder.mkdir(parents=True, exist_ok=True)
    rows = {row['id']: row for row in plan['validation']}
    results = []
    for name in registration['action_ids']:
        path = folder / f'{name}.json'
        if path.exists():
            result = load(path)
            if result['adapter_sha256'] != digest or result['id'] != name or result['registration_sha256'] != hash_file(output / 'registration.json'):
                raise ValueError('Frozen action result differs on retry')
        else:
            row = rows[name]
            begin = row['assistant_target_start']
            target = row['input_ids'][begin:]
            eos = tokenizer.eos_token_id
            if eos not in target:
                raise ValueError('Original native action validation target lacks terminator')
            expected_raw = tokenizer.decode(target[:target.index(eos)], skip_special_tokens=False).strip()
            expected_text, expected_calls = decode(expected_raw)
            ids = torch.tensor([row['input_ids'][:begin]], dtype=torch.long, device='cuda')
            with torch.inference_mode():
                generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), eos_token_id=eos,
                                           max_new_tokens=128, do_sample=False)[0, begin:].tolist()
            finished = bool(generated) and generated[-1] == eos
            raw = tokenizer.decode(generated[:-1] if finished else generated, skip_special_tokens=False).strip()
            error, visible, calls = None, '', []
            try:
                if not finished:
                    raise ValueError('Native action response did not terminate')
                visible, calls = decode(raw)
            except ValueError as exc:
                error = str(exc)
            passed = error is None and calls == expected_calls
            if row['kind'] == 'non_action':
                passed = passed and bool(visible) and word_error_rate(expected_text, MARKUP.sub('', visible).strip()) == 0
            result = {'id': name, 'kind': row['kind'], 'adapter_sha256': digest,
                'registration_sha256': hash_file(output / 'registration.json'), 'expected': expected_raw,
                'expected_calls': expected_calls, 'expected_text': expected_text, 'raw': raw, 'visible': visible,
                'calls': calls, 'passed': passed, 'error': error}
            seal(path, result)
        results.append(result)
        print(f'action {arm} complete {name} passed={result["passed"]}', flush=True)
    return results


def generate(args):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    from probe_ornith_lora import load_trainable

    q = args.out
    registration_path = q / 'registration.json'
    if hash_file(registration_path) != args.registration_sha256:
        raise ValueError('Frozen continuation registration changed')
    registration = load(registration_path)
    if hash_file(args.plan / 'plan.json') != registration['plan_sha256']:
        raise ValueError('Frozen native continuation input plan changed')
    plan = load(args.plan / 'plan.json')
    parent_frozen = Path(registration['parent_frozen'])
    verify_manifest(parent_frozen / 'evidence.sha256')
    verify_manifest(args.parent / 'fit-evidence.sha256')
    verify_manifest(args.fit / 'fit-evidence.sha256')
    if hash_file(parent_frozen / 'registration.json') != registration['parent_registration_sha256']:
        raise ValueError('Preceding frozen registration changed')
    parent_recipe = load(parent_frozen / 'recipe.json')
    parent_summary = load(parent_frozen / 'summary.json')
    previous_path = args.parent / 'fit/adapter/adapter_model.safetensors'
    current_path = args.fit / 'fit/adapter/adapter_model.safetensors'
    canonical_path = args.parent / 'probe/initial-adapter.safetensors'
    canonical_pin, parent_pin, candidate_pin = (hash_file(path) for path in (canonical_path, previous_path, current_path))
    recipe = load(args.fit / 'fit/recipe.json')
    fit = load(args.fit / 'fit/summary.json')
    if (canonical_pin != registration['canonical_adapter_sha256'] or parent_recipe['candidate_sha256'] != parent_pin
            or recipe['initial_adapter_sha256'] != parent_pin or recipe['plan_sha256'] != registration['plan_sha256']
            or fit['updates'] != len(plan['updates']) or args.snapshot.resolve() != Path(plan['source_snapshot']).resolve()
            or hash_file(args.harness / 'sophon_harness/ornith.py') != plan['harness_source_sha256']['ornith.py']
            or hash_file(args.catalog) != plan['catalog_sha256']):
        raise ValueError('Frozen original, preceding or continued adapter and serving context differ')
    reference_path, parent_results_path = parent_frozen / 'affect-reference.json', parent_frozen / 'affect-candidate.json'
    if (hash_file(reference_path) != parent_summary['reference_sha256'] or hash_file(parent_results_path) != parent_summary['candidate_sha256']):
        raise ValueError('Earlier actual canonical or previous model responses changed')
    prior = {'reference': load(reference_path)['rows'], 'parent': load(parent_results_path)['rows']}
    if any({row['id'] for row in rows} != set(registration['reused_ids']) or len(rows) != len(registration['reused_ids']) for rows in prior.values()):
        raise ValueError('Earlier actual frozen response membership differs')
    schemas = {item['function']['name']: item['function']['parameters'] for item in load(args.catalog) if item['type'] == 'function'}
    contract = {'registration_sha256': args.registration_sha256, 'plan_sha256': registration['plan_sha256'],
        'canonical_adapter_sha256': canonical_pin, 'parent_adapter_sha256': parent_pin, 'candidate_sha256': candidate_pin,
        'parent_frozen_evidence_sha256': hash_file(parent_frozen / 'evidence.sha256')}
    seal(q / 'recipe.json', contract)
    _, tokenizer, model, _, _ = load_trainable(args.snapshot, allocator_mib=args.allocator_mib)
    model.eval()
    (q / 'resident').touch()
    all_rows, actions = {}, {}
    for arm, path, pins in (('reference', canonical_path, canonical_pin), ('parent', previous_path, parent_pin), ('candidate', current_path, candidate_pin)):
        state = load_file(path)
        set_peft_model_state_dict(model, state)
        actual = get_peft_model_state_dict(model)
        if actual.keys() != state.keys() or not all(torch.equal(value, actual[name].detach().cpu()) for name, value in state.items()):
            raise ValueError(f'Frozen {arm} adapter did not restore exactly')
        fresh_ids = registration['held_ids'] if arm == 'candidate' else registration['new_ids']
        fresh = assess_cases(model, tokenizer, plan, fresh_ids, q, arm if arm == 'candidate' else f'{arm}-new')
        pairs = {row['id']: row for row in prior.get(arm, []) + fresh}
        if set(pairs) != set(registration['held_ids']):
            raise ValueError('Frozen response membership incomplete')
        combined = [pairs[name] for name in registration['held_ids']]
        all_rows[arm] = combined
        seal(q / f'affect-{arm}.json', {'scope': 'Actual deterministic native contextual outputs, with exact earlier response reuse on identical prompts where applicable.',
            'rows': combined, **metrics(combined, plan)})
        actions[arm] = native_action_cases(model, tokenizer, plan, registration, q, arm, pins, schemas, args.harness, args.harness_deps)
        seal(q / f'actions-{arm}.json', {'scope': 'Internal native typed action and exact non-action speech contrast validation; tool calls parsed via pinned harness, no live device execution.', 'rows': actions[arm]})
    groups = {}
    for name, ids in (('all', registration['held_ids']), ('earlier', registration['reused_ids']), ('new_conversations', registration['new_ids'])):
        groups[name] = {arm: metrics([row for row in rows if row['id'] in ids], plan) for arm, rows in all_rows.items()}
    action_summary = {arm: {'cases': len(rows), 'passed': sum(row['passed'] for row in rows)} for arm, rows in actions.items()}
    old_actions, new_actions = ({row['id']: row['passed'] for row in actions[arm]} for arm in ('parent', 'candidate'))
    reference_actions = {row['id']: row['passed'] for row in actions['reference']}
    chosen = all_rows['candidate']
    gates = {'all_valid_speech': all(row['valid'] for row in chosen), 'all_expected_affect': all(row['affect_exact'] for row in chosen),
        'all_fixed_words_exact': all(row['fixed_word_wer'] == 0 for row in chosen if plan['metadata'][row['id']]['task'] == 'fixed_reading'),
        'no_previous_action_regression': all(new_actions[name] for name in new_actions if old_actions[name] or reference_actions[name]),
        'all_internal_action_targets_pass': all(new_actions.values())}
    seal(q / 'summary.json', {'scope': 'Actual three-arm deterministic typed held contextual selection and original internal native action/non-action contrasts. Actual physical speech and deployed action tests still separate.',
        **contract, 'groups': groups, 'action_summary': action_summary, 'gates': gates,
        'logical_generations': registration['logical_generations'], 'fresh_generations': registration['fresh_generations'],
        'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved()})
    print(json.dumps({'groups': groups, 'action_summary': action_summary, 'gates': gates}), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'generate'))
    for name in ('plan', 'parent-plan', 'parent-frozen', 'out', 'fit', 'parent', 'snapshot', 'catalog', 'harness', 'harness-deps'):
        cli.add_argument('--' + name, type=Path)
    cli.add_argument('--registration-sha256')
    cli.add_argument('--allocator-mib', type=int)
    args = cli.parse_args()
    register(args) if args.mode == 'register' else generate(args)
