"""Frozen native comparison of canonical, previous and continued Prism delivery."""

from argparse import ArgumentParser
from pathlib import Path
import json

from eval_contextual_affect_selection import seed_for, summarize, write_json
from prepare_affect_selection_curriculum import digest
from prepare_prism_contextual_continuation import LANES, paired_histories, source_examples
from prepare_contextual_history_alignment import load_history_examples
from prism_receipt_tasks import make_cases
from training_suite.sophon_affect import split_affect


ARMS=('canonical','parent','continued')


def inputs(root,prior,held_history=None):
    fit_plan=json.loads((root/'registration.json').read_text())
    previous=json.loads((prior/'registration.json').read_text())
    parent=Path(fit_plan['parent'])
    if (digest(root/'profile.json')!=fit_plan['profile_sha256'] or previous['inputs']['profile']!=digest(parent/'profile.json')
            or previous['inputs']['tool_context']!=fit_plan['tool_context_sha256']):
        raise ValueError('Previous native evaluation did not use the same serving context')
    a=json.loads((parent/'profile.json').read_text());b=json.loads((root/'profile.json').read_text())
    a['qwen4'].pop('adapter');b['qwen4'].pop('adapter')
    if a!=b:raise ValueError('Continuation evaluation would change more than native adapter weights')
    single,history=source_examples(fit_plan)
    if held_history is not None:
        evidence=held_history/'lexical-evidence.sha256'
        successor=load_history_examples(held_history,digest(evidence))
        registration=json.loads((held_history/'registration.json').read_text())
        if registration['source_evidence_sha256']!=fit_plan['sources']['history']['sha256']:
            raise ValueError('Held completion is not descended from the frozen original source')
        for split in ('train','validation'):
            if history[split]!=successor[split]:raise ValueError('Held-only admission modified the optimizer or calibration source')
        earlier={sample.name:sample for sample in history['holdout']};later={sample.name:sample for sample in successor['holdout']}
        if not earlier.keys()<=later.keys() or any(later[name]!=sample for name,sample in earlier.items()):
            raise ValueError('Held-only admission changed an existing independent case')
        if len(later)-len(earlier)!=2 or len(paired_histories(successor['holdout']))!=36:
            raise ValueError('Expected the complete original36 held history families')
        history=successor
    held=single['holdout']+history['holdout'];typed=list(make_cases('holdout'))
    if json.loads(json.dumps(typed))!=previous['typed_cases']:
        raise ValueError('Original held native action inventory changed')
    return fit_plan,previous,held,history['holdout'],typed


def register(args):
    fit,previous,held,history,typed=inputs(args.fit,args.prior,args.held_history)
    known={row['id']:row for row in previous['rows']};old_pin=digest(args.prior/'registration.json');new_seed=digest(args.fit/'registration.json')
    rows=[]
    for example in held:
        control,_=split_affect(example.response)
        row={'id':example.name,'task':example.task,'style':example.style,'expected_affect':control.as_dict() if control else None,
             'caller_sha256':example.input_sha256,'request':example.request,'expected':example.response,'expected_spoken_words':example.verbatim}
        if example.name in known:
            if row!=known[example.name]:raise ValueError('Previous exact held case changed')
            basis=old_pin
        else:basis=new_seed
        row.update(reuse_previous=example.name in known,seeds={lane:seed_for(basis,lane,example.name) for lane in LANES})
        if hasattr(example,'history'):row['history']=list(example.history)
        rows.append(row)
    if set(known)-{row['id'] for row in rows}:raise ValueError('Continuation held evaluation lost original cases')
    planned_reuse=2*len(known)*len(LANES)+2*len(typed)
    plan={'scope':'Prospective complete independent paired native contextual comparison of three adapters with fixed source PCM, prior user history, exact serving profile and per-lane common seed. Primary acoustic free/tools contexts and tool-free exact caller text diagnostic match the earlier frozen evaluator. Native action tests preserve earlier exact seeds. Original submitted native results reused only for identical previous cases and serving conditions, retaining failures. Separate original PCM, word and human delivery qualification follows.',
          'fit_registration_sha256':new_seed,'prior_registration_sha256':old_pin,'rows':rows,'arms':ARMS,'lanes':LANES,
          'held_history_source':({'root':str(args.held_history),'sha256':digest(args.held_history/'lexical-evidence.sha256')} if args.held_history is not None else None),
          'history_families':list(paired_histories(history)), 'typed_cases':typed,
          'typed_seeds':{case['id']:seed_for(old_pin,'typed-action',case['id']) for case in typed},
          'native_generations':len(ARMS)*len(rows)*len(LANES),'typed_generations':len(ARMS)*len(typed),
          'planned_exact_reuses':planned_reuse,'new_generations':len(ARMS)*(len(rows)*len(LANES)+len(typed))-planned_reuse}
    plan=json.loads(json.dumps(plan,ensure_ascii=False));args.out.mkdir(mode=0o700,exist_ok=True)
    path=args.out/'registration.json'
    if path.exists():
        if json.loads(path.read_text())!=plan:raise ValueError('Frozen continuation evaluation registration changed')
    else:write_json(path,plan)
    print(json.dumps({k:plan[k] for k in ('native_generations','typed_generations','planned_exact_reuses','new_generations')}),flush=True)
    return plan


def verified_previous(args,plan,fit):
    root=args.prior;manifest=root/'generation-evidence.sha256'
    files={Path(name).name:(Path(name),pin) for pin,name in (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
    for name in ('registration.json','candidate.json','native-attempts.jsonl','generation-summary.json'):
        path,pin=files[name]
        if path!=root/name or digest(path)!=pin:raise ValueError('Original native generation evidence changed')
    contract=json.loads((root/'candidate.json').read_text())
    if (contract['registration_sha256']!=plan['prior_registration_sha256'] or contract['candidate_adapter_sha256']!=fit['parent_adapter_sha256']):
        raise ValueError('Original native comparison adapter changed')
    journal=[json.loads(line) for line in (root/'native-attempts.jsonl').read_text().splitlines()]
    summary=json.loads((root/'generation-summary.json').read_text())
    previous=json.loads((root/'registration.json').read_text())
    if (len(journal)!=summary['actual_native_attempts'] or len(journal)!=previous['native_generations']
            or len({(row['arm'],row['lane'],row['id']) for row in journal})!=len(journal)
            or digest(root/'native-attempts.jsonl')!=summary['journal_sha256']):
        raise ValueError('Prior native denominator incomplete')
    return journal,summary['typed_actions']['rows'],contract


def generate(args,plan):
    from fit_prism_receipt_adapter import expression_eval, independent_eval
    from prism_expression_fit_data import media_for
    from training_suite.models.qwen4_tool_adapter import load_attention_adapter
    from training_suite.sophon_harness_session import phosphor_live_prompt
    from training_suite.sophon_native_server import load_acoustic_stack,read_profile
    from training_suite.sophon_runtime import _tool_validators
    fit,_,held,history,typed=inputs(args.fit,args.prior,args.held_history)
    result=json.loads((args.fit/'fit/summary.json').read_text());candidate=args.fit/'fit/attention.safetensors'
    if (not result['selected_candidate'] or result['completed_updates']!=fit['updates']
            or digest(candidate)!=result['adapter_sha256'] or digest(args.fit/'fit/recipe.json')!=result['recipe_sha256']):
        raise ValueError('Actual completed selected contextual continuation candidate required')
    old_native,old_actions,old_contract=verified_previous(args,plan,fit)
    canonical=Path(fit['parent'])/'profile.json';profile=read_profile(canonical);profile['system_prompt']=phosphor_live_prompt(profile['system_prompt'])
    tools=json.loads(Path(fit['tool_context']).read_text())['expression_tool_definitions'];_tool_validators(tools)
    pin=digest(args.out/'registration.json');rows_by_id={row['id']:row for row in plan['rows']}
    contract={'registration_sha256':pin,'fit_summary_sha256':digest(args.fit/'fit/summary.json'),
              'previous_generation_evidence_sha256':digest(args.prior/'generation-evidence.sha256'),
              'canonical_adapter_sha256':profile['qwen4']['adapter']['sha256'],'parent_adapter_sha256':fit['parent_adapter_sha256'],
              'candidate_adapter_sha256':result['adapter_sha256']}
    if contract['canonical_adapter_sha256']!=old_contract['reference_adapter_sha256']:raise ValueError('Canonical adapter differs from original frozen result')
    path=args.out/'candidate.json'
    if path.exists() and json.loads(path.read_text())!=contract:raise ValueError('Frozen continuation candidate changed')
    write_json(path,contract)
    journal=args.out/'native-attempts.jsonl';records={}
    expected={(arm,lane,row['id']) for arm in ARMS for lane in LANES for row in plan['rows']}
    if journal.exists():
        for line in journal.read_text().splitlines():
            row=json.loads(line);key=(row['arm'],row['lane'],row['id'])
            if key in records or key not in expected or row['registration_sha256']!=pin:raise ValueError('Frozen native journal changed')
            records[key]=row
    with journal.open('a',encoding='utf-8',buffering=1) as stream:
        for row in old_native:
            arm={'reference':'canonical','candidate':'parent'}[row['arm']];key=(arm,row['lane'],row['id']);registered=rows_by_id[row['id']]
            if not registered['reuse_previous'] or row['seed']!=registered['seeds'][row['lane']] or row['expected']!=registered['expected']:
                raise ValueError('Previous native generation does not match exact registered input and seed')
            if key not in records:
                reused={**row,'arm':arm,'registration_sha256':pin,'reused_previous':True,'previous_registration_sha256':plan['prior_registration_sha256']}
                records[key]=reused;stream.write(json.dumps(reused,ensure_ascii=False)+'\n')
    backplane,embed,metadata=load_acoustic_stack(profile,args.cuda_memory_limit_mib)
    if metadata['native_attention_adapter_sha256']!=contract['canonical_adapter_sha256']:raise ValueError('Loaded canonical adapter changed')
    write_json(args.out/'ready.json',{**contract,'runtime':metadata});media=media_for(held,embed)
    baseline=backplane.sampling;transcripts={case.name:case.request for case in held};actions={}
    paths={'parent':Path(fit['parent'])/'fit/attention.safetensors','continued':candidate}
    try:
        for arm in ARMS:
            if arm!='canonical':
                sha=contract['parent_adapter_sha256'] if arm=='parent' else contract['candidate_adapter_sha256']
                load_attention_adapter(backplane.model,profile['model'],paths[arm],sha,replace_targets=metadata['native_attention_adapter_targets'])
            for lane in LANES:
                remaining=[case for case in held if (arm,lane,case.name) not in records]
                if not remaining:continue
                def seeded():
                    for case in remaining:
                        if baseline is not None:backplane.sampling={**baseline,'seed':rows_by_id[case.name]['seeds'][lane]}
                        yield case
                with journal.open('a',encoding='utf-8',buffering=1) as stream:
                    def record(row):
                        key=(arm,lane,row['id']);row={**row,'arm':arm,'lane':lane,'registration_sha256':pin,'seed':rows_by_id[row['id']]['seeds'][lane],'reused_previous':False}
                        records[key]=row;stream.write(json.dumps(row,ensure_ascii=False)+'\n');print(f'native {len(records)}/{len(expected)} {arm} {lane} {row["id"]}',flush=True)
                    exact=lane=='exact-caller-text'
                    expression_eval(backplane,profile,seeded(),None if exact else media,args.out/f'{arm}-{lane}-last-pass.json',
                                    transcripts=transcripts if exact else None,tools=tools if lane=='audio-tools' else None,on_case=record)
            if arm!='continued':
                actions[arm]=old_actions['reference' if arm=='canonical' else 'candidate'];continue
            folder=args.out/'continued-typed-actions';folder.mkdir(exist_ok=True);action_rows=[]
            for case in typed:
                path=folder/f'{case["id"]}.jsonl'
                if not path.exists():
                    if baseline is not None:backplane.sampling={**baseline,'seed':plan['typed_seeds'][case['id']]}
                    temp=path.with_suffix('.pending')
                    if temp.exists():temp.rename(path.with_suffix(f'.interrupted-{len(list(folder.iterdir()))}.jsonl'))
                    independent_eval(backplane,[case],temp,profile['max_new_tokens']);temp.replace(path)
                item,=[json.loads(line) for line in path.read_text().splitlines()]
                if item['id']!=case['id']:raise ValueError('Original typed action identity changed')
                action_rows.append(item);print(f'typed continued {len(action_rows)}/{len(typed)} {case["id"]}',flush=True)
            actions[arm]=action_rows
    finally:backplane.sampling=baseline
    if set(records)!=expected or any(len(items)!=len(typed) for items in actions.values()):raise ValueError('Frozen native comparison denominator incomplete')
    pair_groups=paired_histories(history)
    groups={arm:{lane:summarize([records[arm,lane,case.name] for case in held]) for lane in LANES} for arm in ARMS}
    matched={arm:{lane:sum(all(records[arm,lane,case.name]['affect_exact'] and records[arm,lane,case.name]['valid_cues'] and not records[arm,lane,case.name].get('unrequested_tools') for case in pair.values()) for pair in pair_groups.values()) for lane in LANES} for arm in ARMS}
    passed={arm:{row['id'] for row in values if row['passed']} for arm,values in actions.items()}
    write_json(args.out/'generation-summary.json',{'scope':plan['scope'],'contract':contract,'groups':groups,'paired_history_both_correct':matched,
        'paired_history_families':len(pair_groups),'actual_native_attempts':len(records),'reused_native_attempts':sum(row['reused_previous'] for row in records.values()),
        'typed_actions':{'registered':len(typed),'passed':{arm:len(values) for arm,values in passed.items()},
                         'lost_canonical':sorted(passed['canonical']-passed['continued']),'lost_parent':sorted(passed['parent']-passed['continued']),'rows':actions},'journal_sha256':digest(journal)})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','generate'))
    for name in ('fit','prior','out'):cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--held-history',type=Path)
    cli.add_argument('--cuda-memory-limit-mib',type=int);args=cli.parse_args()
    plan=register(args)
    if args.mode=='generate':generate(args,plan)
