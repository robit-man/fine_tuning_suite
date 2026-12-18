"""Preserve all new actual conversational targets and balanced prior native rehearsal."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from prepare_ornith_speech_acts import hash_file


def run(args):
    previous = json.loads(args.previous.read_text())
    full = json.loads(args.full.read_text())
    old_rows = {row['id']: row for row in previous['training']}
    rows = {row['id']: row for row in full['training']}
    if any(rows.get(name) != row for name, row in old_rows.items()):
        raise ValueError('Previously trained native action, contrast or affect targets changed')
    if any(row not in full['validation'] for row in previous['validation']):
        raise ValueError('Previously registered validation changed')
    if not set(map(tuple, previous['updates'])) <= set(map(tuple, full['updates'])):
        raise ValueError('The full plan lost an original paired action rehearsal batch')
    if any(full['metadata'].get(name) != item for name, item in previous['metadata'].items()):
        raise ValueError('Previously registered affect metadata changed')

    def affect_name(batch):
        targets = [name for name in batch if rows[name]['kind'] == 'affect_selection']
        if len(targets) != 1:
            raise ValueError('Each matched native batch must have one affect target')
        return targets[0]

    def category(batch):
        cue = full['metadata'][affect_name(batch)]['expected_affect']
        return (cue['style'], cue['grade']) if cue else ('neutral', 'none')

    old_batches = {tuple(batch) for batch in previous['updates']}
    fresh = [batch for batch in full['updates'] if tuple(batch) not in old_batches]
    if not fresh or any(affect_name(batch) in old_rows or category(batch) == ('neutral', 'none')
                        or full['metadata'][affect_name(batch)]['task'] != 'conversational_reply' for batch in fresh):
        raise ValueError('New native continuation targets must be the actual newly admitted expressive conversations')

    def families(batches):
        groups = defaultdict(lambda: defaultdict(list))
        for batch in batches:
            name = affect_name(batch)
            groups[category(batch)][rows[name]['group']].append(batch)
        for category_groups in groups.values():
            for group in category_groups.values():
                if len(group) != 2 or {full['metadata'][affect_name(batch)]['tools'] for batch in group} != {True, False}:
                    raise ValueError('Every fitted source family must retain both native tool visibility contexts')
        return groups

    old_families = families(previous['updates'])
    families(fresh)
    seed = str(full['seed'])

    def ordered_groups(groups):
        return sorted(groups, key=lambda name: sha256((seed + '\0' + name).encode()).hexdigest())

    neutral = ('neutral', 'none')
    replay = []
    for key, groups in sorted(old_families.items()):
        if key != neutral:
            replay.extend(groups[ordered_groups(groups)[0]])
    # Keep the previous actual neutral exposure fraction while introducing
    # all newly admitted expressive conversational recordings exactly once
    # with and without tools. Preserve the original matched action batches.
    prior_neutral = sum(category(batch) == neutral for batch in previous['updates'])
    fraction = Fraction(prior_neutral, len(previous['updates']))
    neutral_families = round(fraction * (len(fresh) + len(replay)) / (2 * (1 - fraction)))
    neutral_candidates = old_families[neutral]
    if not 1 <= neutral_families <= len(neutral_candidates):
        raise ValueError('Previous original neutral data cannot match the established exposure fraction')
    for name in ordered_groups(neutral_candidates)[:neutral_families]:
        replay.extend(neutral_candidates[name])
    pools = defaultdict(list)
    for batch in fresh + replay:
        pools[category(batch)].append(batch)
    ordered = []
    for batches in pools.values():
        for index, batch in enumerate(batches):
            tie = sha256((seed + '\0' + '\0'.join(batch)).encode()).hexdigest()
            ordered.append((Fraction(2 * index + 1, 2 * len(batches)), tie, batch))
    schedule = [batch for _, _, batch in sorted(ordered)]
    if Counter(map(tuple, schedule)) != Counter(map(tuple, fresh + replay)):
        raise ValueError('New continuation exposure inventory differs')
    selected = {name for batch in schedule for name in batch}
    plan = {**full, 'scope': 'Continue from the completed prior native contextual candidate. Every newly admitted expressive conversation in both tool contexts, plus one original matched family per expressive grade and enough distinct ordinary delivery families to retain the previous neutral share. Original paired action and no-action rehearsal preserved; all original and new held targets remain separate.',
            'updates': schedule, 'training': [row for row in full['training'] if row['id'] in selected]}
    plan['max_tokens'] = max(len(row['input_ids']) for row in plan['training'] + plan['validation'])
    plan['schedule_evidence'] = {'previous_plan_sha256': hash_file(args.previous), 'full_expanded_plan_sha256': hash_file(args.full),
        'new_updates': len(fresh), 'rehearsal_updates': len(replay), 'neutral_rehearsal_families': neutral_families,
        'previous_neutral_fraction': float(fraction), 'continuation_neutral_fraction': len(pools[neutral]) / len(schedule),
        'new_affect_targets': [affect_name(batch) for batch in fresh],
        'rehearsal_affect_targets': [affect_name(batch) for batch in replay],
        'category_counts': [{'style': key[0], 'grade': key[1], 'updates': len(batches)} for key, batches in sorted(pools.items())]}
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    output = args.out / 'plan.json'
    output.write_text(json.dumps(plan, separators=(',', ':')) + '\n')
    print(json.dumps({'updates': len(schedule), 'new_updates': len(fresh), 'rehearsal_updates': len(replay),
        'neutral_rehearsal_families': neutral_families, 'training_targets': len(plan['training']),
        'validation_targets': len(plan['validation']), 'max_tokens': plan['max_tokens'], 'plan_sha256': hash_file(output)}), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('previous', 'full', 'out'):
        cli.add_argument('--' + name, type=Path, required=True)
    run(cli.parse_args())
