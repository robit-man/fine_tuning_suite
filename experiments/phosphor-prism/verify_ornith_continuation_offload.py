"""Verify exact native BF16 Ornith placement from a completed preceding adapter."""
from argparse import ArgumentParser
import gc
import json
import os
from pathlib import Path
from time import monotonic

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file

from prepare_ornith_speech_acts import hash_file
from probe_ornith_lora import load_trainable


def probe(model, trainable, row, *, generation_tokens=0):
    ids = torch.tensor([row['input_ids']], dtype=torch.long, device='cuda')
    begin = row['assistant_target_start']
    positions = torch.arange(begin - 1, ids.shape[1] - 1, device='cuda')
    model.eval()
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=ids, logits_to_keep=positions, use_cache=False).logits
    loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), ids[:, begin:].flatten())
    loss.backward()
    if any(value.grad is None or not torch.isfinite(value.grad).all() for value in trainable.values()):
        raise ValueError('Original native adapter gradient is missing or nonfinite')
    result = {'logits': logits.detach().cpu(), 'loss': float(loss.detach()),
              'gradients': {name: value.grad.detach().cpu().clone() for name, value in trainable.items()}}
    del logits, loss
    model.zero_grad(set_to_none=True)
    if generation_tokens:
        with torch.inference_mode():
            generated = model.generate(input_ids=ids[:, :begin], attention_mask=torch.ones_like(ids[:, :begin]),
                                       max_new_tokens=generation_tokens, do_sample=False)
        result['generation'] = generated[0, begin:].tolist()
    return result


def run(args):
    plan_path = args.plan / 'plan.json'
    if hash_file(plan_path) != args.plan_sha256:
        raise ValueError('The actual contextual optimizer plan changed')
    plan = json.loads(plan_path.read_text())
    if Path(plan['source_snapshot']).resolve() != args.snapshot.resolve():
        raise ValueError('The actual Ornith checkpoint changed')
    training = plan['training']
    short = min(training, key=lambda row: len(row['input_ids']))
    longest = max(training, key=lambda row: len(row['input_ids']))
    args.out.mkdir(mode=0o700)
    gpu, _, model, _, trainable = load_trainable(args.snapshot, allocator_mib=args.memory_mib)
    (args.out / 'ready.json').write_text(json.dumps({'pid': os.getpid(), 'gpu': gpu, 'memory_mib': args.memory_mib})+'\n')
    if hash_file(args.starting_adapter) != args.starting_adapter_sha256:
        raise ValueError('Completed preceding native adapter changed')
    initial = load_file(args.starting_adapter)
    current = get_peft_model_state_dict(model)
    if initial.keys() != current.keys():
        raise ValueError('Preceding native adapter target layout changed')
    set_peft_model_state_dict(model, initial)
    if not all(torch.equal(value, get_peft_model_state_dict(model)[name].detach().cpu()) for name, value in initial.items()):
        raise ValueError('Full-resident preceding adapter restoration was not exact')
    initial_path = args.out / 'initial-adapter.safetensors'
    # Retain the actual exact predecessor serialization, not a reserialized alias.
    os.link(args.starting_adapter, initial_path)
    reference = probe(model, trainable, short, generation_tokens=12)
    repeat = probe(model, trainable, short)
    reference_gradient_repeatability = {name: float((value.float() - repeat['gradients'][name].float()).abs().max())
                                         for name, value in reference['gradients'].items()}
    print(f'full reference {short["id"]} {len(short["input_ids"])} tokens loss={reference["loss"]}', flush=True)
    del model, trainable
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    _, _, model, _, trainable = load_trainable(args.snapshot, allocator_mib=args.memory_mib,
                                               host_frozen_layers=args.host_frozen_layers)
    # The device-map loader may consume a different number of random draws
    # before PEFT initialization. Pin the complete original all-resident
    # initialization, including the zero-output adapter's input projection.
    candidate_initial = get_peft_model_state_dict(model)
    same_initial = all(torch.equal(value, candidate_initial[name].detach().cpu()) for name, value in initial.items())
    set_peft_model_state_dict(model, initial)
    if not all(torch.equal(value, get_peft_model_state_dict(model)[name].detach().cpu()) for name, value in initial.items()):
        raise ValueError('Offloaded native adapter did not restore the exact original initialization')
    started = monotonic()
    candidate = probe(model, trainable, short, generation_tokens=12)
    checks = {'exact_logits': torch.equal(reference['logits'], candidate['logits']),
              'exact_gradients': all(torch.equal(value, candidate['gradients'][name]) for name, value in reference['gradients'].items()),
              'exact_generation': reference['generation'] == candidate['generation'],
              'exact_loss': reference['loss'] == candidate['loss']}
    gradient_differences = {name: float((value.float() - candidate['gradients'][name].float()).abs().max())
                            for name, value in reference['gradients'].items()}
    print(json.dumps({**checks, 'initialization_was_already_exact': same_initial,
                      'reference_gradient_repeatability': reference_gradient_repeatability,
                      'gradient_max_abs_differences': gradient_differences}), flush=True)
    if not all(checks.values()):
        raise ValueError('Frozen BF16 offload changed native logits, gradients or greedy tokens')
    longest_probe = probe(model, trainable, longest, generation_tokens=12)
    report = {'scope': 'Actual exact native BF16 same checkpoint and adapter target equivalence, then the longest registered fitting token sequence with full target loss/backward. No optimizer or held checkpoint selection performed.',
              'plan_sha256': args.plan_sha256, 'gpu': gpu, 'host_frozen_layers': args.host_frozen_layers, 'memory_mib': args.memory_mib,
              'paired_case': short['id'], 'paired_tokens': len(short['input_ids']), 'checks': checks,
              'initial_adapter_sha256': hash_file(initial_path), 'initialization_was_already_exact': same_initial,
              'starting_adapter_sha256': args.starting_adapter_sha256,
              'reference_gradient_repeatability': reference_gradient_repeatability,
              'gradient_max_abs_differences': gradient_differences,
              'longest_case': longest['id'], 'longest_tokens': len(longest['input_ids']), 'longest_loss': longest_probe['loss'],
              'peak_reserved_mib': torch.cuda.max_memory_reserved()/1024**2, 'wall_seconds': monotonic()-started}
    (args.out / 'decision.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('plan','snapshot','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--starting-adapter', type=Path, required=True)
    parser.add_argument('--starting-adapter-sha256', required=True)
    parser.add_argument('--memory-mib', type=int, required=True)
    parser.add_argument('--host-frozen-layers', type=int, required=True)
    run(parser.parse_args())
