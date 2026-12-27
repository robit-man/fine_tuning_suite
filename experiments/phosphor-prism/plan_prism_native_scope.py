"""Plan Prism placement from the pinned native tensor inventory."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct


def inventory(snapshot):
    index_path = snapshot / 'model.safetensors.index.json'
    index = json.loads(index_path.read_text())['weight_map']
    resident = 0
    experts = Counter()
    host_lookup = 0
    for filename in sorted(set(index.values())):
        with (snapshot / filename).open('rb') as stream:
            size = struct.unpack('<Q', stream.read(8))[0]
            tensors = json.loads(stream.read(size))
        for name, metadata in tensors.items():
            if name == '__metadata__':
                continue
            if index.get(name) != filename:
                raise ValueError('native tensor index differs from the shard header')
            begin, end = metadata['data_offsets']
            size_bytes = end - begin
            if 'ngram_embedding' in name:
                host_lookup += size_bytes
            elif match := re.search(r'\.layers\.(\d+)\.mlp\.experts\.', name):
                experts[int(match[1])] += size_bytes
            else:
                resident += size_bytes
    config = json.loads((snapshot / 'config.json').read_text())
    depth = config.get('text_config', config)['num_hidden_layers']
    if not experts or set(experts) != set(range(depth)):
        raise ValueError('expected the complete original native expert inventory')
    return resident, experts, host_lookup, depth, hashlib.sha256(index_path.read_bytes()).hexdigest()


def plan(profile, decoder_mib, reserve_mib, *, resident_only=False):
    if decoder_mib <= 0 or reserve_mib <= 0:
        raise ValueError('native decoder and runtime reserve must be positive')
    resident, experts, lookup, depth, identity = inventory(Path(profile['model']))
    settings = profile['qwen4']
    if settings.get('resident_int8_experts') or settings.get('int8_expert_layers'):
        raise ValueError('this plan requires the original BF16 expert storage')
    cache_bytes = settings.get('host_expert_cache_mib', 0) * 1024**2
    budget = (decoder_mib - reserve_mib) * 1024**2 - cache_bytes
    if resident_only:
        # Group-128 int8 uses one byte per weight and one float32 scale per
        # 128 weights. Preserve BF16 everywhere else in the same native MoE.
        original = resident + sum(experts.values())
        required = original
        compressed = []
        for index in reversed(range(depth)):
            if required <= budget:
                break
            required -= experts[index] * 31 // 64
            compressed.append(index)
        if required > budget or len(compressed) == depth:
            raise ValueError('the native mixed expert inventory does not fit this scope')
        settings.update(host_expert_layers=0, host_expert_cpu_threads=0, host_expert_cpu_prefill=False,
                        host_expert_cache_mib=0, fused_bf16_decode=True, fused_bf16_prefill=True)
        if compressed:
            settings.update(int8_expert_layers=sorted(compressed), fused_int8_decode=True, fused_int8_prefill=True)
        return {'model_index_sha256': identity, 'decoder_budget_mib': decoder_mib,
                'runtime_reserve_mib': reserve_mib, 'host_expert_layers': 0, 'host_expert_mib': 0,
                'int8_expert_layers': sorted(compressed), 'resident_tensor_mib': round(required / 1024**2, 1),
                'host_lookup_mib': round(lookup / 1024**2, 1), 'expert_cache_mib': 0,
                'scope': 'Resident native BF16 with group-128 int8 on selected expert banks only'}
    first_allowed = max(0, settings.get('host_expert_layers', 0))
    selected = next((count for count in range(first_allowed, depth + 1)
                     if resident + sum(experts[index] for index in range(depth - count)) <= budget), None)
    if selected is None:
        raise ValueError('the reserved decoder memory cannot fit the unchanged native compute tensors and runtime reserve')
    settings['host_expert_layers'] = selected
    gpu_tensor_bytes = resident + sum(experts[index] for index in range(depth - selected))
    return {'model_index_sha256': identity, 'decoder_budget_mib': decoder_mib, 'runtime_reserve_mib': reserve_mib,
            'host_expert_layers': selected, 'resident_tensor_mib': round(gpu_tensor_bytes / 1024**2, 1),
            'host_expert_mib': round(sum(experts[index] for index in range(depth - selected, depth)) / 1024**2, 1),
            'host_lookup_mib': round(lookup / 1024**2, 1), 'expert_cache_mib': cache_bytes // 1024**2,
            'scope': 'Unmodified native BF16 tensor storage estimate; actual scoped startup and qualification required'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--decoder-mib', type=int, required=True)
    parser.add_argument('--runtime-reserve-mib', type=int, default=6500)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text())
    report = plan(profile, args.decoder_mib, args.runtime_reserve_mib)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'profile.json').write_text(json.dumps(profile, indent=2) + '\n')
    (args.output / 'scope-plan.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
