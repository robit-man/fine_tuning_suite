"""Verify actual native chat template inputs for the paired history curriculum."""

from argparse import ArgumentParser
import json
from pathlib import Path

from fit_ornith_affect_selection import constant
from prepare_ornith_speech_acts import hash_file
from training_suite.datasets.ornith_native_targets import tokenize_assistant_target
from training_suite.sophon_affect import AFFECT_GUIDANCE, POINT_CUE_GUIDANCE, split_affect


def serving_context(harness, catalog):
    ornith = harness / 'sophon_harness/ornith.py'
    policy = harness / 'sophon_harness/affect_policy.py'
    profile = harness / 'ornith-profile.example.json'
    system = '\n\n'.join((json.loads(profile.read_text())['system_prompt'], constant(ornith, '_VOICE_GUIDANCE'),
                           POINT_CUE_GUIDANCE, AFFECT_GUIDANCE, constant(policy, 'DELIVERY_SELECTION_GUIDANCE'),
                           constant(ornith, '_ACTION_GUIDANCE')))
    definitions = json.loads(catalog.read_text())
    tools = [{'type': item['type'], 'function': item['function']} for item in definitions if item['shown_initially']]
    return system, tools, {path.name: hash_file(path) for path in (ornith, policy, profile)}


def pack_branch(tokenizer, system, tools, row, branch, visible):
    history = branch['history']
    messages = [{'role': 'system', 'content': system}, *history, {'role': 'user', 'content': row['request']}]
    ids, start = tokenize_assistant_target(tokenizer, messages, {'role': 'assistant', 'content': branch['response']}, tools=tools if visible else None)
    if tokenizer.eos_token_id not in ids[start:] or start >= len(ids):
        raise ValueError('History native target has no complete assistant terminator')
    return ids, start


def run(args):
    from transformers import AutoTokenizer

    registration = json.loads(args.registration.read_text())
    previous = json.loads(args.prior_plan.read_text())
    system, tools, pins = serving_context(args.harness, args.catalog)
    if (pins != previous['harness_source_sha256'] or hash_file(args.catalog) != previous['catalog_sha256']
            or args.snapshot.resolve() != Path(previous['source_snapshot']).resolve()
            or hash_file(args.snapshot / 'chat_template.jinja') != previous['template_sha256']):
        raise ValueError('Multi-turn token preflight must use the exact original native serving context')
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    records = []
    for row in registration['rows']:
        families = []
        branches = row['history_branches']
        if branches['expressive']['history'][-1] != branches['neutral']['history'][-1]:
            raise ValueError('History paired assistant acknowledgment changed')
        if {split_affect(branch['response'])[1] for branch in branches.values()} != {row['spoken_reply']}:
            raise ValueError('History contrast changes requested words')
        for visible in (True, False):
            a, begin_a = pack_branch(tokenizer, system, tools, row, branches['expressive'], visible)
            b, begin_b = pack_branch(tokenizer, system, tools, row, branches['neutral'], visible)
            # The two native prefixes must differ rather than collapse into the
            # final request alone; neither history may enter supervised target.
            if a[:begin_a] == b[:begin_b]:
                raise ValueError('Distinct prior user context was lost in native tokenization')
            for arm, ids, start in (('expressive', a, begin_a), ('neutral', b, begin_b)):
                expected = branches[arm]['response']
                decoded = tokenizer.decode(ids[start:ids.index(tokenizer.eos_token_id, start)], skip_special_tokens=False).strip()
                if decoded != expected:
                    raise ValueError(f'History target changed during native tokenization: {row["id"]} {arm}')
                families.append({'arm': arm, 'tools': visible, 'tokens': len(ids), 'assistant_target_start': start,
                                 'target_tokens': len(ids)-start})
        records.append({'id': row['id'], 'partition': row['partition'], 'branches': families})
    result = {'scope': 'Actual native Ornith tokenization of all prospectively registered history contrasts, with the production native tool-visible and tool-free template, original system and tokenizer. Distinct prior context retained outside assistant supervision. No model generation, source speech admission or optimizer.',
        'registration_sha256': hash_file(args.registration), 'prior_plan_sha256': hash_file(args.prior_plan), 'catalog_sha256': hash_file(args.catalog),
        'template_sha256': previous['template_sha256'], 'families': len(records), 'native_token_targets': sum(len(row['branches']) for row in records),
        'longest_tokens': max(branch['tokens'] for row in records for branch in row['branches']), 'rows': records}
    with args.out.open('x') as handle:
        json.dump(result, handle, indent=2); handle.write('\n')
    print(json.dumps({key: result[key] for key in ('families', 'native_token_targets', 'longest_tokens')}), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('registration', 'prior-plan', 'snapshot', 'catalog', 'harness', 'out'):
        cli.add_argument('--' + name, type=Path, required=True)
    run(cli.parse_args())
