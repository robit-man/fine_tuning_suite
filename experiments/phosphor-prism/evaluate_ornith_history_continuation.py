"""Freeze all paired history delivery and original native action conditions."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from evaluate_ornith_conversation_continuation import native_action_cases
from evaluate_ornith_neutral_expansion import assess_cases, held, load, metrics, seal, verify_manifest
from prepare_ornith_speech_acts import hash_file


def register(args):
    current = args.plan / 'plan.json';previous = args.parent_plan / 'plan.json'
    plan, prior = load(current), load(previous)
    old = load(args.parent_frozen / 'registration.json')
    original, expanded = held(prior), held(plan)
    if (old['plan_sha256'] != hash_file(previous) or list(original) != old['held_ids']
            or any(expanded.get(name) != row or plan['metadata'][name] != prior['metadata'][name] for name,row in original.items())
            or hash_file(args.canonical) != old['canonical_adapter_sha256']):
        raise ValueError('Original frozen native comparison inputs or canonical adapter changed')
    for key in ('source_snapshot', 'template_sha256', 'catalog_sha256', 'harness_source_sha256'):
        if plan[key] != prior[key]:
            raise ValueError(f'Original native serving context changed: {key}')
    actions = [row for row in prior['validation'] if row['kind'] != 'affect_selection']
    if ([row for row in plan['validation'] if row['kind'] != 'affect_selection'] != actions
            or [row['id'] for row in actions] != old['action_ids']):
        raise ValueError('Original native action regression panel changed')
    new = [name for name in expanded if name not in original]
    if len(new) != 144 or len({plan['metadata'][name]['history_family'] for name in new}) != 36:
        raise ValueError('New frozen holdout must retain all36 independent paired history families')
    logical = 3*(len(expanded)+len(actions));reused = 2*(len(original)+len(actions))
    args.out.mkdir(mode=0o700,parents=True,exist_ok=True)
    seal(args.out/'registration.json', {'scope': 'Canonical, preceding and continued full-resident native Ornith, exact frozen original and paired multi-turn typed history inputs. '
        'Reuse identical canonical and preceding original generation and action records; all new history inputs and continued responses actually generated. '
        'Check both opposite answers in each history family and both tool visibility contexts; actual emitted speech qualification separate.',
        'plan_sha256': hash_file(current), 'parent_plan_sha256': hash_file(previous), 'parent_frozen': str(args.parent_frozen),
        'parent_registration_sha256': hash_file(args.parent_frozen/'registration.json'), 'canonical': str(args.canonical),
        'canonical_adapter_sha256': old['canonical_adapter_sha256'], 'held_ids': list(expanded), 'reused_ids': list(original),
        'new_ids': new, 'action_ids': [row['id'] for row in actions], 'logical_generations': logical,
        'exact_reused_generations': reused, 'fresh_generations': logical-reused})
    print({'held_contexts':len(expanded),'history_pairs':72,'actions':len(actions),'logical':logical,'exact_reuse':reused,'fresh':logical-reused},flush=True)


def paired_metrics(rows, plan):
    pairs = defaultdict(dict)
    for row in rows:
        meta = plan['metadata'][row['id']]
        if 'history_family' in meta:
            pairs[(meta['history_family'], meta['tools'])][meta['history_arm']] = row['valid'] and row['affect_exact']
    if len(pairs) != 72 or any(set(pair) != {'expressive','neutral'} for pair in pairs.values()):
        raise ValueError('Incomplete native held history pairs')
    families = defaultdict(list)
    for (family, visible), pair in pairs.items():
        families[family].append(all(pair.values()))
    return {'pairs':len(pairs),'both_correct':sum(all(pair.values()) for pair in pairs.values()),
        'families':len(families),'both_tool_contexts_correct':sum(len(values)==2 and all(values) for values in families.values())}


def generate(args):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    from probe_ornith_lora import load_trainable

    q = args.out;registration = load(q/'registration.json');plan = load(args.plan/'plan.json')
    previous = Path(registration['parent_frozen'])
    verify_manifest(previous/'evidence.sha256');verify_manifest(args.parent/'fit-evidence.sha256');verify_manifest(args.fit/'fit-evidence.sha256')
    canonical = Path(registration['canonical']);parent = args.parent/'fit/adapter/adapter_model.safetensors';candidate = args.fit/'fit/adapter/adapter_model.safetensors'
    pins = {arm:hash_file(path) for arm,path in (('reference',canonical),('parent',parent),('candidate',candidate))}
    parent_recipe = load(previous/'recipe.json');recipe = load(args.fit/'fit/recipe.json');trained = load(args.fit/'fit/summary.json')
    if (hash_file(q/'registration.json') != args.registration_sha256 or hash_file(args.plan/'plan.json') != registration['plan_sha256']
            or hash_file(previous/'registration.json') != registration['parent_registration_sha256']
            or pins['reference'] != registration['canonical_adapter_sha256'] or parent_recipe['candidate_sha256'] != pins['parent']
            or recipe['initial_adapter_sha256'] != pins['parent'] or recipe['plan_sha256'] != registration['plan_sha256']
            or trained['updates'] != len(plan['updates']) or args.snapshot.resolve() != Path(plan['source_snapshot']).resolve()
            or hash_file(args.catalog) != plan['catalog_sha256'] or hash_file(args.harness/'sophon_harness/ornith.py') != plan['harness_source_sha256']['ornith.py']):
        raise ValueError('Frozen native history model, exact parent or serving context changed')
    prior = {arm:load(previous/f'affect-{old}.json')['rows'] for arm,old in (('reference','reference'),('parent','candidate'))}
    prior_actions = {arm:load(previous/f'actions-{old}.json')['rows'] for arm,old in (('reference','reference'),('parent','candidate'))}
    for arm in prior:
        if ({row['id'] for row in prior[arm]} != set(registration['reused_ids']) or len(prior[arm]) != len(registration['reused_ids'])
                or {row['id'] for row in prior_actions[arm]} != set(registration['action_ids'])
                or any(row['adapter_sha256'] != pins[arm] or row['registration_sha256'] != registration['parent_registration_sha256'] for row in prior_actions[arm])):
            raise ValueError('Exact previous native generation or original action records are incomplete')
    contract = {'registration_sha256':args.registration_sha256,'plan_sha256':registration['plan_sha256'],
        'canonical_adapter_sha256':pins['reference'],'parent_adapter_sha256':pins['parent'],'candidate_sha256':pins['candidate'],
        'parent_frozen_evidence_sha256':hash_file(previous/'evidence.sha256')}
    seal(q/'recipe.json',contract)
    _,tokenizer,model,_,_=load_trainable(args.snapshot,allocator_mib=args.allocator_mib)
    model.eval();(q/'resident').touch()
    schemas = {item['function']['name']:item['function']['parameters'] for item in load(args.catalog) if item['type']=='function'}
    all_rows, actions = {},{}
    for arm,path in (('reference',canonical),('parent',parent),('candidate',candidate)):
        state = load_file(path);set_peft_model_state_dict(model,state);actual=get_peft_model_state_dict(model)
        if actual.keys()!=state.keys() or any(not torch.equal(value,actual[name].detach().cpu()) for name,value in state.items()):
            raise ValueError(f'Frozen {arm} native adapter did not restore exactly')
        ids = registration['held_ids'] if arm=='candidate' else registration['new_ids']
        fresh = assess_cases(model,tokenizer,plan,ids,q,arm if arm=='candidate' else arm+'-new')
        combined = {row['id']:row for row in prior.get(arm,[])+fresh}
        if set(combined)!=set(registration['held_ids']):raise ValueError('Incomplete frozen native history generation')
        all_rows[arm] = [combined[name] for name in registration['held_ids']]
        seal(q/f'affect-{arm}.json',{'rows':all_rows[arm],**metrics(all_rows[arm],plan),'paired_history':paired_metrics(all_rows[arm],plan)})
        actions[arm] = prior_actions[arm] if arm in prior_actions else native_action_cases(model,tokenizer,plan,registration,q,arm,pins[arm],schemas,args.harness,args.harness_deps)
        seal(q/f'actions-{arm}.json',{'rows':actions[arm],'exact_prior_reuse':arm in prior_actions})
    groups = {arm:{'all':metrics(rows,plan),'paired_history':paired_metrics(rows,plan)} for arm,rows in all_rows.items()}
    action_summary = {arm:{'cases':len(rows),'passed':sum(row['passed'] for row in rows)} for arm,rows in actions.items()}
    action_pass = {arm:{row['id']:row['passed'] for row in rows} for arm,rows in actions.items()}
    chosen = all_rows['candidate']
    gates = {'all_valid_speech':all(row['valid'] for row in chosen), 'all_expected_affect':all(row['affect_exact'] for row in chosen),
        'all_paired_histories_correct':groups['candidate']['paired_history']['both_tool_contexts_correct']==36,
        'all_fixed_words_exact':all(row['fixed_word_wer']==0 for row in chosen if plan['metadata'][row['id']]['task']=='fixed_reading'),
        'no_previous_action_regression':all(action_pass['candidate'][name] for name in registration['action_ids'] if action_pass['reference'][name] or action_pass['parent'][name]),
        'all_internal_action_targets_pass':all(action_pass['candidate'].values())}
    seal(q/'summary.json',{**contract,'scope':'Actual full-resident typed paired history and original action gate. Emitted PCM and live qualification separate.',
        'groups':groups,'action_summary':action_summary,'gates':gates,'logical_generations':registration['logical_generations'],
        'exact_reused_generations':registration['exact_reused_generations'],'fresh_generations':registration['fresh_generations'],
        'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved()})
    print({'groups':groups,'action_summary':action_summary,'gates':gates},flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','generate'))
    for name in ('plan','parent-plan','parent-frozen','canonical','out','fit','parent','snapshot','catalog','harness','harness-deps'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--registration-sha256');cli.add_argument('--allocator-mib',type=int)
    args=cli.parse_args();(register if args.mode=='register' else generate)(args)
