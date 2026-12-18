"""Fit paired native Ornith histories with frozen-parent normalized preference."""

from argparse import ArgumentParser
import gc
import json
from math import isfinite
from pathlib import Path

from fit_ornith_intent_preferences import preference_backward, write_json
from fit_ornith_speech_acts import assistant_target_loss, train
from prepare_ornith_speech_acts import hash_file


def reference_scores(args, targets, contract):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    from probe_ornith_lora import load_trainable

    directory = args.out / 'reference-targets'
    directory.mkdir(exist_ok=True)
    target_rows = {row['id']: row for pair in targets.values() for row in pair}
    gpu, _, model, _, trainable = load_trainable(args.snapshot, allocator_mib=args.allocator_mib,
                                               host_frozen_layers=args.host_frozen_layers)
    initial = load_file(args.initial_adapter)
    set_peft_model_state_dict(model, initial)
    actual = get_peft_model_state_dict(model)
    if actual.keys() != initial.keys() or any(not torch.equal(value, actual[name].detach().cpu()) for name, value in initial.items()):
        raise ValueError('Frozen reference did not restore the exact completed preceding native adapter')
    model.eval()
    write_json(args.out / 'reference-ready.json', {'gpu': gpu, 'plan_sha256': contract['plan_sha256'],
                                                  'initial_adapter_sha256': contract['initial_adapter_sha256']})
    values = {}
    with torch.inference_mode():
        for name, row in target_rows.items():
            path = directory / f'{name}.json'
            identity = {'id': name, 'plan_sha256': contract['plan_sha256'],
                        'initial_adapter_sha256': contract['initial_adapter_sha256'], 'host_frozen_layers': args.host_frozen_layers}
            if path.exists():
                record = json.loads(path.read_text())
                if any(record.get(key) != value for key, value in identity.items()):
                    raise ValueError('Cached native preference reference differs from exact original plan')
                value = record['nll']
            else:
                ids = torch.tensor([row['input_ids']], dtype=torch.long, device='cuda')
                value = float(assistant_target_loss(model, ids, row['assistant_target_start'], target_logits_only=True))
                write_json(path, {**identity, 'nll': value})
            if not isfinite(value):
                raise ValueError(f'Nonfinite frozen native preference reference: {name}')
            values[name] = value
            print(json.dumps({'phase': 'preference_reference', 'done': len(values), 'total': len(target_rows)}), flush=True)
    write_json(args.out / 'reference.json', {**contract, 'nll': values})
    del model, trainable, actual, initial
    gc.collect();torch.cuda.empty_cache()
    return values


def run(args):
    plan_path = args.plan / 'plan.json'
    if hash_file(plan_path) != args.plan_sha256 or hash_file(args.initial_adapter) != args.initial_adapter_sha256:
        raise ValueError('Actual native history plan or completed parent adapter changed')
    plan = json.loads(plan_path.read_text())
    if args.snapshot.resolve() != Path(plan['source_snapshot']).resolve() or hash_file(args.snapshot / 'chat_template.jinja') != plan['template_sha256']:
        raise ValueError('Actual native history tokenizer changed')
    proof = json.loads(args.offload_decision.read_text())
    training = {row['id']: row for row in plan['training']}
    if (hash_file(args.offload_decision) != args.offload_decision_sha256 or proof['plan_sha256'] != args.plan_sha256
            or proof['initial_adapter_sha256'] != args.initial_adapter_sha256 or not all(proof['checks'].values())
            or proof['host_frozen_layers'] != args.host_frozen_layers or proof['longest_tokens'] != max(len(row['input_ids']) for row in training.values())
            or args.allocator_mib < proof['peak_reserved_mib'] + 500):
        raise ValueError('Native preference training requires exact resident/offload equivalence on this plan and parent')
    targets = {name: (training[name], training[other]) for name, other in plan['preference_pairs'].items()}
    for chosen, rejected in targets.values():
        start = chosen['assistant_target_start']
        if (chosen['split'] != 'train' or rejected['split'] != 'train' or rejected['assistant_target_start'] != start
                or chosen['input_ids'][:start] != rejected['input_ids'][:start] or chosen['input_ids'] == rejected['input_ids']):
            raise ValueError('Native history preference pair changed or has a protected target')
    if any(row['split'] == 'holdout' for row in plan['fit_validation']):
        raise ValueError('Separate history holdout entered optimizer validation')
    args.out.mkdir(mode=0o700, exist_ok=True)
    contract = {'plan_sha256': args.plan_sha256, 'initial_adapter_sha256': args.initial_adapter_sha256,
                'offload_decision_sha256': args.offload_decision_sha256, 'host_frozen_layers': args.host_frozen_layers,
                'learning_rate': args.learning_rate, 'allocator_mib': args.allocator_mib,
                'preference_beta': plan['preference_beta'], 'preference_weight': plan['preference_weight']}
    reference_path = args.out / 'reference.json'
    if reference_path.exists():
        saved = json.loads(reference_path.read_text())
        if any(saved.get(key) != value for key, value in contract.items()):
            raise ValueError('Native preference reference contract changed')
        reference = saved['nll']
        if (set(reference) != {row['id'] for pair in targets.values() for row in pair}
                or any(not isfinite(value) for value in reference.values())):
            raise ValueError('Frozen native preference reference target inventory changed')
    else:
        reference = reference_scores(args, targets, contract)
    recipe = {**contract, 'reference_sha256': hash_file(reference_path), 'generation_evaluation': 'pending_frozen_native_generation'}
    recipe_path = args.out / 'recipe.json'
    if recipe_path.exists() and json.loads(recipe_path.read_text()) != recipe:
        raise ValueError('Native history fit resume changes the recipe')
    write_json(recipe_path, recipe)
    args.resume = (args.out / 'optimizer.pt').is_file()
    args.report_validation = True
    updates = [[training[name] for name in batch] for batch in plan['updates']]
    backward = preference_backward(targets, reference, plan['preference_beta'], plan['preference_weight'], normalize=True)
    train(args, updates, plan['fit_validation'], target_logits_only=True, backward_target=backward)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('plan', 'snapshot', 'out', 'offload-decision', 'initial-adapter'):
        cli.add_argument('--'+name, type=Path, required=True)
    for name in ('plan-sha256', 'offload-decision-sha256', 'initial-adapter-sha256'):
        cli.add_argument('--'+name, required=True)
    cli.add_argument('--allocator-mib', type=int, required=True)
    cli.add_argument('--host-frozen-layers', type=int, required=True)
    cli.add_argument('--learning-rate', type=float, default=.0001)
    run(cli.parse_args())
