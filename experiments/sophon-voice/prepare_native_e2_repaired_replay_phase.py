"""Replace only qualified native rehearsal targets in an otherwise matched fit."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from fit_native_e2_acoustic_retention import exact_clock, HOP
from fit_native_e2_gain_rehearsal import rehearsal_order, schedule_digest
from prepare_native_e2_gain_targets import speech_packet_power
from score_e2_word_progress import verify_manifest


def load(path):
    return read_pinned(path, digest(path))


def prepare(args):
    control = args.control
    repair = args.repair
    verify_manifest(control / 'phase-evidence.sha256')
    verify_manifest(repair / 'admission-evidence.sha256')
    verify_manifest(repair / 'inputs.sha256')

    registration_path = control / 'registration.json'
    registration = load(registration_path)
    previous_targets = load(control / 'targets/summary.json')
    admitted = load(repair / 'admission.json')
    repair_registration = load(repair / 'registration.json')
    if (previous_targets['registration_sha256'] != digest(registration_path)
            or repair_registration['original_registration_sha256'] != digest(registration_path)
            or admitted['registration_sha256'] != digest(repair / 'registration.json')):
        raise ValueError('Repair target admissions do not refer to this exact control fit')

    targets = {row['id']: row for row in previous_targets['rows']}
    replacements = {row['id']: row for row in admitted['rows']}
    expected = {row['id'] for row in registration['rows']
                if row['partition'] == 'fit' and row['mode'] != 'same-voice'}
    if set(replacements) != expected or len(replacements) != len(admitted['rows']):
        raise ValueError('Native rehearsal admission changed original fitting membership')
    counts = Counter(row['repair_arm'] for row in replacements.values())
    if not sum(count for arm, count in counts.items() if arm != 'base'):
        raise ValueError('No qualified repaired targets; a matched repeat would be identical')

    torch.set_num_threads(2)
    args.out.mkdir(exist_ok=True)
    features = args.out / 'targets/features'
    features.mkdir(parents=True)
    new_rows, new_targets = [], []
    for orig in registration['rows']:
        row = replacements.get(orig['id'], orig)
        target = dict(targets[row['id']])
        if any(target[key] != orig[key] for key in ('source_sha256', 'target_sha256', 'mode', 'partition')):
            raise ValueError('Original gain target does not match its source')
        if digest(Path(target['feature_file'])) != target['feature_sha256']:
            raise ValueError('Original gain features changed')
        if row.get('repair_arm', 'base') == 'base':
            if {key: row[key] for key in orig} != orig:
                raise ValueError('An unqualified target changed its original source')
            row = orig
        else:
            for field in ('source', 'source_sha256', 'target_file', 'target_sha256'):
                if row['original_stock_' + field] != orig[field]:
                    raise ValueError('Qualified repair lost original stock lineage')
            unchanged = set(orig) - {'source', 'source_sha256', 'target_file', 'target_sha256'}
            if any(row[key] != orig[key] for key in unchanged):
                raise ValueError('Qualified repair changed a conditioning or scheduling field')
            mel_path = Path(row['target_file'])
            if digest(mel_path) != row['target_sha256']:
                raise ValueError('Qualified native repair mel changed')
            mel = load_file(mel_path)['mel']
            if mel.shape[-1] != target['mel_frames']:
                raise ValueError('Qualified repair changed original native feature clock')
            pcm = torch.from_numpy(pcm16(Path(row['source']), row['source_sha256']).copy()).float()
            power = speech_packet_power(exact_clock(pcm, mel.shape[-1] * HOP))
            if power.numel() != target['packets'] or not bool((power > 1e-5).any()):
                raise ValueError('Qualified repair changed native speech level clock')
            feature = features / f'{row["id"]}.safetensors'
            save_file({'speech_packet_power': power.contiguous()}, str(feature))
            target.update(source_sha256=row['source_sha256'], target_sha256=row['target_sha256'],
                          feature_file=str(feature), feature_sha256=digest(feature))
        new_rows.append(row)
        new_targets.append(target)

    previous_schedule = load(control / 'schedule.json')
    training = [row for row in new_rows if row['partition'] == 'fit']
    order = rehearsal_order(training, previous_schedule['rehearsal_interval'],
                            previous_schedule['recovery_replay'])
    if schedule_digest(order) != previous_schedule['schedule_sha256']:
        raise ValueError('Matched repair phase no longer reproduces the original optimizer order')
    new_registration = args.out / 'registration.json'
    write_json(new_registration, {**registration, 'rows': new_rows,
               'scope': 'Matched provider-rich phase with only independently qualified fitting native stock repair targets changed.',
               'control_registration_sha256': digest(registration_path),
               'native_repair_admission_sha256': digest(repair / 'admission.json')})
    write_json(args.out / 'targets/summary.json', {**previous_targets, 'rows': new_targets,
               'scope': 'Reuse every unchanged gain-aware target and recompute actual speech packet power for qualified repaired native PCM.',
               'registration_sha256': digest(new_registration),
               'reused_existing_targets': len(new_targets) - sum(count for arm, count in counts.items() if arm != 'base'),
               'native_repair_counts': dict(counts)})
    write_json(args.out / 'schedule.json', {**previous_schedule, 'registration_sha256': digest(new_registration)})
    write_json(args.out / 'comparison.json', {
        'scope': 'Only the 95 native fitting target admissions may differ. Identical fitting source IDs, ordering, original measured and internal control PCM, fixed warmstart and optimizer configuration.',
        'control': str(control), 'control_schedule_sha256': digest(control / 'schedule.json'),
        'control_warmstart_sha256': digest(control / 'warmstart-selection.json'),
        'repair_admission_sha256': digest(repair / 'admission.json'),
        'repair_counts': dict(counts), 'unchanged_internal_cases': len(new_rows) - len(training),
        'total_updates': len(order), 'schedule_sha256': schedule_digest(order)})
    print(dict(counts), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('control', 'repair', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    prepare(parser.parse_args())
