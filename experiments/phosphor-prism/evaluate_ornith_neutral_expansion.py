"""Frozen native contextual holdout with exact original reference reuse."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from prepare_ornith_speech_acts import hash_file


def load(path):
    return json.loads(path.read_text())


def seal(path,value):
    if path.exists():
        if load(path)!=value:
            raise ValueError(f'Frozen result changed: {path}')
        return
    with path.open('x') as stream:
        json.dump(value,stream,indent=2);stream.write('\n')


def verify_manifest(path):
    for line in path.read_text().splitlines():
        expected,name=line.split(maxsplit=1)
        if hash_file(Path(name))!=expected:
            raise ValueError(f'Frozen evidence changed: {name}')


def held(plan):
    return {row['id']:row for row in plan['validation'] if row['kind']=='affect_selection' and row['split']=='holdout'}


def register(args):
    plan=load(args.plan/'plan.json');old=args.previous
    verify_manifest(old/'evidence.sha256')
    old_summary=load(old/'qualification/summary.json')
    old_plan=Path((old/'plan.path').read_text().strip())/'plan.json'
    if hash_file(old_plan)!=old_summary['plan_sha256']:
        raise ValueError('Original frozen typed plan changed')
    previous=load(old_plan);new_held=held(plan);old_held=held(previous)
    if any(new_held.get(name)!=row or plan['metadata'].get(name)!=previous['metadata'][name] for name,row in old_held.items()):
        raise ValueError('Original frozen typed inputs or target metadata changed')
    for key in ('source_snapshot','template_sha256','catalog_sha256','harness_source_sha256'):
        if previous[key]!=plan[key]:
            raise ValueError(f'Frozen reference model or prompt context differs: {key}')
    original_reference=old/'qualification/affect-reference.json'
    reference=load(original_reference)
    if hash_file(original_reference)!=old_summary['reference_sha256'] or {row['id'] for row in reference['rows']}!=set(old_held):
        raise ValueError('Original frozen reference results incomplete')
    args.out.mkdir(mode=0o700,parents=True,exist_ok=True)
    seal(args.out/'registration.json',{'scope':'Expanded typed native frozen holdout. Reuse actual previously generated deterministic original reference responses only for identical native input IDs, serving context and canonical initial adapter. New reference requests and all candidate responses generated through full-resident original model.',
        'plan_sha256':hash_file(args.plan/'plan.json'),'previous':str(old),'previous_evidence_sha256':hash_file(old/'evidence.sha256'),
        'previous_plan_sha256':hash_file(old_plan),'original_reference_sha256':hash_file(original_reference),
        'initial_adapter_sha256':old_summary['initial_adapter_sha256'],'held_ids':list(new_held),
        'reused_reference_ids':[name for name in new_held if name in old_held],
        'new_reference_ids':[name for name in new_held if name not in old_held],
        'logical_generations':2*len(new_held),'new_generations':2*len(new_held)-len(old_held)})
    print({'logical':2*len(new_held),'reused_reference':len(old_held),'new_reference':len(new_held)-len(old_held),'new_candidate':len(new_held)},flush=True)


def metrics(rows,plan):
    fixed=[row for row in rows if plan['metadata'][row['id']]['task']=='fixed_reading']
    expressive=[row for row in rows if row['expected_affect'] is not None];neutral=[row for row in rows if row['expected_affect'] is None]
    return {'cases':len(rows),'valid':sum(row['valid'] for row in rows),'affect_exact':sum(row['affect_exact'] for row in rows),
        'expressive_cases':len(expressive),'expressive_exact':sum(row['affect_exact'] for row in expressive),
        'neutral_cases':len(neutral),'neutral_exact':sum(row['affect_exact'] for row in neutral),
        'fixed_cases':len(fixed),'fixed_words_exact':sum(row['fixed_word_wer']==0 for row in fixed),
        'fixed_words_and_affect_exact':sum(row['fixed_word_wer']==0 and row['affect_exact'] for row in fixed)}


def assess_cases(model,tokenizer,plan,ids,output,label):
    """Keep exact per-case receipts so a resumed evaluator can finish the suffix."""
    from fit_ornith_affect_selection import assess_held
    folder=output/'generations'/label;folder.mkdir(parents=True,exist_ok=True)
    by_id=held(plan);result=[]
    for name in ids:
        path=folder/f'affect-{name}.json'
        if path.exists():
            try:
                receipt=load(path)
            except json.JSONDecodeError:
                path.rename(path.with_suffix(f'.interrupted-{len(list(folder.iterdir()))}.json'))
        if not path.exists():
            assess_held(model,tokenizer,name,{**plan,'validation':[by_id[name]]},folder)
        receipt=load(path);rows=receipt['rows']
        if len(rows)!=1 or rows[0]['id']!=name or rows[0]['expected_affect']!=plan['metadata'][name]['expected_affect']:
            raise ValueError(f'Native contextual generation receipt changed: {name}')
        result.append(rows[0])
        print(f'{label} complete {len(result)}/{len(ids)} {name} exact={rows[0]["affect_exact"]}',flush=True)
    return result


def generate(args):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    from probe_ornith_lora import load_trainable

    q=args.out;registration_path=q/'registration.json';registration=load(registration_path)
    if hash_file(registration_path)!=args.registration_sha256:
        raise ValueError('Frozen expanded evaluation registration changed')
    plan=load(args.plan/'plan.json');prior=Path(registration['previous'])
    verify_manifest(prior/'evidence.sha256');verify_manifest(args.fit.parent/'fit-evidence.sha256')
    if hash_file(args.plan/'plan.json')!=registration['plan_sha256'] or hash_file(prior/'evidence.sha256')!=registration['previous_evidence_sha256']:
        raise ValueError('Original reference evidence or expanded plan changed')
    recipe=load(args.fit/'recipe.json');fitted=load(args.fit/'summary.json');adapter=args.fit/'adapter/adapter_model.safetensors'
    if (recipe['plan_sha256']!=registration['plan_sha256'] or fitted['updates']!=len(plan['updates'])
            or hash_file(args.initial_adapter)!=registration['initial_adapter_sha256']
            or recipe['initial_adapter_sha256']!=registration['initial_adapter_sha256']
            or args.snapshot.resolve()!=Path(plan['source_snapshot']).resolve()):
        raise ValueError('Frozen contextual fit or canonical reference initialization differs')
    reference_path=prior/'qualification/affect-reference.json'
    if hash_file(reference_path)!=registration['original_reference_sha256']:
        raise ValueError('Original exact reference result changed')
    seal(q/'recipe.json',{'registration_sha256':args.registration_sha256,'plan_sha256':registration['plan_sha256'],
        'fit_summary_sha256':hash_file(args.fit/'summary.json'),'initial_adapter_sha256':hash_file(args.initial_adapter),'candidate_sha256':hash_file(adapter)})
    _,tokenizer,model,_,_=load_trainable(args.snapshot,allocator_mib=args.allocator_mib)
    initial=load_file(args.initial_adapter);set_peft_model_state_dict(model,initial)
    if not all(torch.equal(value,get_peft_model_state_dict(model)[name].detach().cpu()) for name,value in initial.items()):
        raise ValueError('Actual native canonical adapter did not restore exactly')
    model.eval();(q/'resident').touch()
    fresh=assess_cases(model,tokenizer,plan,registration['new_reference_ids'],q,'reference-new')
    old=load(reference_path)['rows']
    rows={row['id']:row for row in old+fresh}
    if set(rows)!=set(registration['held_ids']) or len(rows)!=len(old)+len(fresh):
        raise ValueError('Exact archived reference and actual new reference do not cover the registered holdout')
    reference=[rows[name] for name in registration['held_ids']]
    seal(q/'affect-reference.json',{'scope':'Frozen native reference, exact archived original deterministic cases plus actual independently generated new cases.',
        'reused_reference':len(old),'fresh_reference':len(fresh),'original_reference_sha256':registration['original_reference_sha256'],'rows':reference,**metrics(reference,plan)})
    candidate=load_file(adapter);set_peft_model_state_dict(model,candidate)
    actual=get_peft_model_state_dict(model)
    if actual.keys()!=candidate.keys() or not all(torch.equal(value,actual[name].detach().cpu()) for name,value in candidate.items()):
        raise ValueError('Frozen typed generation failed to restore completed native candidate')
    produced=assess_cases(model,tokenizer,plan,registration['held_ids'],q,'candidate')
    seal(q/'affect-candidate.json',{'scope':'Actual deterministic full-resident native candidate generation on every registered held context.','rows':produced,**metrics(produced,plan)})
    if {row['id'] for row in produced}!=set(registration['held_ids']):
        raise ValueError('Candidate holdout incomplete')
    by_id={row['id']:row for row in produced};groups={}
    for cohort,ids in (('all',registration['held_ids']),('original',registration['reused_reference_ids']),('new_neutral',registration['new_reference_ids'])):
        base=[rows[name] for name in ids];new=[by_id[name] for name in ids]
        groups[cohort]={'reference':metrics(base,plan),'candidate':metrics(new,plan),
            'lost_exact':sum(a['affect_exact'] and not b['affect_exact'] for a,b in zip(base,new,strict=True)),
            'gained_exact':sum(b['affect_exact'] and not a['affect_exact'] for a,b in zip(base,new,strict=True))}
    gates={'all_valid':all(row['valid'] for row in produced),'all_expected_affect_exact':all(row['affect_exact'] for row in produced),
           'all_fixed_words_exact':all(row['fixed_word_wer']==0 for row in produced if plan['metadata'][row['id']]['task']=='fixed_reading')}
    seal(q/'summary.json',{'scope':'Complete typed contextual frozen qualification for the exact new native candidate. Actual duplex speech and tool execution remain independent.',
        'registration_sha256':args.registration_sha256,'reference_sha256':hash_file(q/'affect-reference.json'),'candidate_sha256':hash_file(q/'affect-candidate.json'),
        'logical_generations':registration['logical_generations'],'fresh_generations':registration['new_generations'],'groups':groups,'gates':gates,
        'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved()})
    print(json.dumps({'groups':groups,'gates':gates}),flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','generate'))
    for name in ('plan','previous','out','fit','snapshot','initial-adapter'):cli.add_argument('--'+name,type=Path)
    cli.add_argument('--registration-sha256');cli.add_argument('--allocator-mib',type=int)
    args=cli.parse_args();register(args) if args.mode=='register' else generate(args)
