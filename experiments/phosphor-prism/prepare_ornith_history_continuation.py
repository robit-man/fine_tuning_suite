"""Register paired history preference targets in the exact native Ornith template."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from prepare_contextual_history_alignment import load_history_examples
from prepare_ornith_speech_acts import hash_file
from prepare_prism_contextual_continuation import paired_histories
from training_suite.datasets.ornith_native_targets import tokenize_assistant_target
from training_suite.sophon_affect import split_affect
from verify_history_native_template import serving_context


def run(args):
    from transformers import AutoTokenizer

    previous_path = args.previous / 'plan.json'
    previous = json.loads(previous_path.read_text())
    preflight = json.loads(args.preflight.read_text())
    evidence = args.history / 'lexical-evidence.sha256'
    history = load_history_examples(args.history, hash_file(evidence))
    system, tools, pins = serving_context(args.harness, args.catalog)
    if (preflight['registration_sha256'] != hash_file(args.history / 'registration.json')
            or preflight['prior_plan_sha256'] != hash_file(previous_path)
            or preflight['families'] != 108 or preflight['native_token_targets'] != 432
            or pins != previous['harness_source_sha256'] or hash_file(args.catalog) != previous['catalog_sha256']
            or args.snapshot.resolve() != Path(previous['source_snapshot']).resolve()
            or hash_file(args.snapshot / 'chat_template.jinja') != previous['template_sha256']):
        raise ValueError('Complete independent history source and original native template proof are required')
    proven = {row['id']: {(branch['arm'], branch['tools']): branch for branch in row['branches']}
              for row in preflight['rows']}
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    metadata = dict(previous['metadata'])
    training = list(previous['training']);validation = list(previous['validation'])
    fit_validation = [row for row in previous['validation'] if row['split'] != 'holdout']
    preference_pairs = {};calibration_pairs = {};paired_batches = []
    counts = {}
    for split in ('train', 'validation', 'holdout'):
        families = paired_histories(history[split])
        if len(families) != 36:
            raise ValueError(f'Original admitted history family denominator changed: {split}')
        counts[split] = len(families)
        for name, pair in families.items():
            for visible in (True, False):
                chosen_rows = []
                for arm in ('expressive', 'neutral'):
                    sample = pair[arm]
                    opposite = pair['neutral' if arm == 'expressive' else 'expressive']
                    expected, _ = split_affect(sample.response)
                    identity = sample.name + ('-tools' if visible else '-plain')
                    messages = [{'role': 'system', 'content': system}, *sample.history,
                                {'role': 'user', 'content': sample.request}]
                    chosen, start = tokenize_assistant_target(tokenizer, messages,
                        {'role': 'assistant', 'content': sample.response}, tools=tools if visible else None)
                    rejected, other_start = tokenize_assistant_target(tokenizer, messages,
                        {'role': 'assistant', 'content': opposite.response}, tools=tools if visible else None)
                    original = proven[name][(arm, visible)]
                    if (original['tokens'] != len(chosen) or original['assistant_target_start'] != start
                            or chosen[:start] != rejected[:other_start] or start != other_start
                            or chosen == rejected or tokenizer.eos_token_id not in chosen[start:]
                            or tokenizer.eos_token_id not in rejected[start:]):
                        raise ValueError(f'History preference no longer shares exact original assistant prefix: {identity}')
                    row = {'id': identity, 'group': name, 'split': split, 'kind': 'affect_selection',
                           'input_ids': chosen, 'assistant_target_start': start}
                    negative = {**row, 'id': identity + '-opposite', 'kind': 'history_opposite', 'input_ids': rejected}
                    metadata[identity] = {'expected_affect': expected.as_dict() if expected else None,
                        'task': sample.task, 'spoken_reply': sample.verbatim, 'request': sample.request,
                        'recording_sha256': sample.input_sha256, 'tools': visible, 'history_family': name,
                        'history_arm': arm, 'history': list(sample.history)}
                    chosen_rows.append(row)
                    if split == 'train':
                        training.extend((row, negative))
                        preference_pairs[identity] = negative['id']
                    else:
                        validation.append(row)
                        if split == 'validation':
                            fit_validation.extend((row, negative));calibration_pairs[identity] = negative['id']
                if split == 'train':
                    paired_batches.append([row['id'] for row in chosen_rows])
    # Keep every original single-turn matched training group, in its exact
    # prior order. Interleave the 72 new matched history groups with the two
    # existing action rehearsal targets of a deterministically selected group.
    paired_batches.sort(key=lambda pair: sha256((str(previous['seed'])+'\0'+'\0'.join(pair)).encode()).hexdigest())
    updates = [];inserted = 0
    for i, batch in enumerate(previous['updates'], 1):
        updates.append(batch)
        while inserted < len(paired_batches) * i // len(previous['updates']):
            updates.append(paired_batches[inserted] + batch[1:]);inserted += 1
    if inserted != 72 or len(preference_pairs) != 144:
        raise ValueError('Native matched history optimizer exposure changed')
    all_rows = training + validation
    if len({row['id'] for row in all_rows}) != len(all_rows):
        raise ValueError('New paired history target collides with original native training or holdout')
    by_name = {row['id']: row for row in training}
    if (Counter(name for batch in updates for name in batch if name in preference_pairs) != Counter(preference_pairs.keys())
            or any(by_name[name]['split'] != 'train' for batch in updates for name in batch)
            or any(row['split'] == 'holdout' for row in fit_validation)):
        raise ValueError('Native history schedule loses exact pairs or uses held targets')
    plan = {**previous, 'scope': 'Continue actual native Ornith context-sensitive delivery from the preceding candidate. '
            'Every admitted history pair appears in a shared optimizer update in both tool contexts; chosen and opposite delivery share the same actual native prefix and spoken words. '
            'Retain all preceding single-turn and typed action groups, and use matched chosen/opposite preference supervision. '
            'All separately held histories remain outside optimizer and loss-validation inputs.',
        'previous_plan_sha256': hash_file(previous_path), 'history_source': str(args.history), 'history_evidence_sha256': hash_file(evidence),
        'native_history_preflight_sha256': hash_file(args.preflight), 'history_families': counts,
        'training': training, 'validation': validation, 'fit_validation': fit_validation, 'updates': updates, 'metadata': metadata,
        'preference_pairs': preference_pairs, 'calibration_pairs': calibration_pairs, 'preference_beta': .3, 'preference_weight': .5,
        'max_tokens': max(len(row['input_ids']) for row in training + fit_validation + validation),
        'schedule_evidence': {'original_updates': len(previous['updates']), 'paired_history_updates': inserted,
                              'new_history_chosen_exposures': len(preference_pairs), 'prior_training_rows_retained': len(previous['training'])}}
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    output = args.out / 'plan.json';output.write_text(json.dumps(plan, separators=(',', ':'))+'\n')
    print(json.dumps({'updates': len(updates), 'history_pairs': len(preference_pairs), 'fit_validation': len(fit_validation),
        'held': sum(row['split']=='holdout' for row in validation), 'max_tokens': plan['max_tokens'], 'plan_sha256': hash_file(output)}), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('previous', 'history', 'preflight', 'snapshot', 'catalog', 'harness', 'out'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
