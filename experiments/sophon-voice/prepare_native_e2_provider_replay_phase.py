"""Register a provider-rich incremental acoustic fitting phase with genuine source replay."""

from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from hashlib import sha256
from pathlib import Path

from audit_opening_breath import digest, write_json
from prepare_native_e2_source_supplement import load
from score_e2_word_progress import verify_manifest


def stratified(rows, count):
    """Spread replay across every available speaker and style before repeating strata."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['speaker'], row['style']].append(row)
    strata = deque(deque(sorted(group, key=lambda row: sha256(row['source_sha256'].encode()).digest()))
                   for _, group in sorted(groups.items()))
    selected = []
    while strata and len(selected) < count:
        group = strata.popleft()
        selected.append(group.popleft())
        if group:
            strata.append(group)
    return selected


def register(args):
    root = args.combined
    verify_manifest(root/'targets-evidence.sha256')
    original = load(root/'registration.json')
    gain = load(root/'targets/summary.json')
    if gain['registration_sha256'] != digest(root/'registration.json'):
        raise ValueError('Combined native source registration and gain targets disagree')
    fit = [row for row in original['rows'] if row['partition'] == 'fit']
    provider = [row for row in fit if row['kind'] == 'provider']
    native = [row for row in fit if row['mode'] != 'same-voice']
    human = defaultdict(list)
    for row in fit:
        if row['mode'] == 'same-voice' and row['kind'] != 'provider':
            human[row['kind']].append(row)
    # Every measured provider source is new-phase fitting. Balance them with
    # historical human replay across the original source families.
    per_category, remainder = divmod(len(provider), len(human))
    replay = []
    for index, (kind, group) in enumerate(sorted(human.items())):
        replay.extend(stratified(group, per_category + int(index < remainder)))
    internal = [row for row in original['rows'] if row['partition'] == 'internal-calibration']
    selected = provider + native + replay
    keep = {row['id'] for row in selected + internal}
    if len(keep) != len(selected) + len(internal) or not set(original['monitoring_ids']) <= {row['id'] for row in internal}:
        raise ValueError('Incremental source or internal monitor membership changed')
    if not set(original['provider_archive_ids']) <= {row['id'] for row in provider}:
        raise ValueError('A newly admitted provider source was omitted')
    rows = [row for row in original['rows'] if row['id'] in keep]
    all_target_rows = {row['id']: row for row in gain['rows']}
    target_rows = [all_target_rows[row['id']] for row in rows]
    if any(any(target[key] != source[key] for key in ('source_sha256', 'target_sha256', 'mode', 'partition'))
           for source, target in zip(rows, target_rows)):
        raise ValueError('Incremental target features no longer match their original source')

    args.out.mkdir(exist_ok=True)
    registration = dict(original)
    registration.update(scope='Incremental provider-rich native acoustic source phase. Complete new and prior provider sources, balanced historical human speaker/style replay, all original native stock rehearsal and identical internal controls. Full source dataset preserved separately.',
                        full_combined_registration_sha256=digest(root/'registration.json'),
                        selected_human_replay_ids=[row['id'] for row in replay], rows=rows,
                        counts=dict(Counter(row['partition']+'/'+row['kind'] for row in rows)))
    write_json(args.out/'registration.json', registration)
    (args.out/'targets').mkdir()
    target_summary = dict(gain)
    target_summary.update(scope='Exact existing combined native gain-aware features selected for provider-rich incremental replay phase. All selected original PCM and gain targets reused without recalculation.',
                          registration_sha256=digest(args.out/'registration.json'), rows=target_rows,
                          reused_existing_targets=len(target_rows), kind_counts=dict(Counter(row['mode'] for row in target_rows)))
    write_json(args.out/'targets/summary.json', target_summary)
    write_json(args.out/'replay-selection.json', {'scope': registration['scope'], 'full_combined_registration_sha256': digest(root/'registration.json'),
        'fitting_sources': len(selected), 'internal_sources': len(internal), 'provider_count': len(provider),
        'new_archive_provider_count': len(original['provider_archive_ids']), 'native_count': len(native),
        'human_replay_count': len(replay), 'human_replay_by_kind': dict(Counter(row['kind'] for row in replay)),
        'human_replay_by_style': dict(Counter(row['style'] for row in replay)), 'human_replay_by_speaker': dict(Counter(row['speaker'] for row in replay)),
        'historical_human_not_selected': [row['id'] for group in human.values() for row in group if row['id'] not in keep]})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--combined', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    register(cli.parse_args())
