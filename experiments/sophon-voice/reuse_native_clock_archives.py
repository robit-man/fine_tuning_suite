"""Reuse pinned native word clocks across catalogs, including renamed cases."""

from argparse import ArgumentParser
from pathlib import Path
import json

from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import verified_word_clocks, word_catalog
from prepare_e2_evaluation_with_archive_cache import inherited_word_archives
from reuse_native_word_clocks import BROAD_CLOCKS, inventory

PLAN = 'archive-clock-plan.json'


def load(path):
    return read_pinned(path, digest(path))


def identity(row, clock, root):
    if clock == 'ctc':
        file, pin = row['playback']['file'], row['playback']['sha256']
        key = (pin, row['annotation'])
    else:
        file, pin = row['file'], row['waveform_sha256']
        key = json.dumps({name: value for name, value in row.items() if name not in ('id', 'file')},
                         sort_keys=True, ensure_ascii=False)
    path = (root / file).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or digest(path) != pin:
        raise ValueError(f'Changed original native PCM: {path}')
    return key, pin


def settings(receipt, clock):
    fields = BROAD_CLOCKS[clock]['config']
    if clock == 'ctc':
        fields = (*fields, 'frame_s')
    return {name: receipt[name] for name in fields}


def expected_settings(clock, aligner, asr):
    if clock == 'ctc':
        return {'aligner_sha256': aligner, 'device': 'cpu', 'compute_dtype': 'torch.float32',
                'guard_s': .12, 'frame_s': .02}
    return {'asr_model_sha256': asr, 'device': 'cpu', 'gpu': None, 'compute_type': 'int8',
            'temperature_fallback': False}


def archives_from(direct):
    """Follow digest-pinned inherited E2 plans and later cache receipts."""
    known = {}
    pending = list(direct)
    while pending:
        root, pin = pending.pop(0)
        root = Path(root).resolve(strict=True)
        manifest = root/'clock-evidence.sha256'
        if digest(manifest) != pin:
            raise ValueError(f'Changed archived recognizer evidence: {root}')
        if root in known:
            if known[root] != pin:
                raise ValueError(f'Conflicting archive evidence for {root}')
            continue
        known[root] = pin
        extra = inherited_word_archives({'archive': root})
        pending.extend((path, digest(path/'clock-evidence.sha256')) for path in extra.values())
        plan = root/PLAN
        if plan.is_file():
            pins = {Path(name).resolve(): checksum for checksum, name in
                    (line.split('  ', 1) for line in manifest.read_text().splitlines())}
            if pins.get(plan.resolve()) != digest(plan):
                raise ValueError(f'Unsealed inherited native clock cache: {root}')
            pending.extend((item['root'], item['pin']) for item in load(plan)['archives'].values())
    return {f'archive-{i}': {'root': str(root), 'pin': pin} for i, (root, pin) in enumerate(known.items())}


def archived_rows(archives, aligner, asr):
    result = {clock: {} for clock in BROAD_CLOCKS}
    for key, archive in archives.items():
        root = Path(archive['root'])
        if digest(root/'clock-evidence.sha256') != archive['pin']:
            raise ValueError('Archived clock evidence changed')
        verified_word_clocks(root, word_catalog(root))
        for clock, spec in BROAD_CLOCKS.items():
            catalog = inventory(load(root/spec['catalog'])[spec['list']], spec['id'])
            score = load(root/spec['score'])
            if settings(score, clock) != expected_settings(clock, aligner, asr):
                continue
            rows = inventory(score['rows'], spec['id'])
            for name, take in catalog.items():
                code, pin = identity(take, clock, root)
                row = rows[name]
                if row[spec['wav']] != pin or (clock == 'ctc' and 'word_spans' not in row):
                    continue
                result[clock].setdefault(code, {'archive': key, 'id': name})
    return result


def prepare(root, direct, aligner, asr):
    archives = archives_from(direct)
    known = archived_rows(archives, aligner, asr)
    plans = {}
    for clock, spec in BROAD_CLOCKS.items():
        catalog = root/spec['catalog']
        rows = load(catalog)[spec['list']]
        inventory(rows, spec['id'])
        selection, fresh, same_run = {}, [], {}
        for row in rows:
            key, _ = identity(row, clock, root)
            name = row[spec['id']]
            if key in known[clock]:
                selection[name] = known[clock][key]
            elif key in same_run:
                selection[name] = {'archive': 'new', 'id': same_run[key]}
            else:
                fresh.append(row)
                same_run[key] = name
                selection[name] = {'archive': 'new', 'id': name}
        subset = root/('new-'+spec['catalog'])
        write_json(subset, {spec['list']: fresh})
        plans[clock] = {'full_sha256': digest(catalog), 'new_sha256': digest(subset),
                        'logical': len(rows), 'new_unique': len(fresh), 'selection': selection}
    write_json(root/PLAN, {'scope': 'Reuse original PCM and exact reference text with verified independent native CPU recognizer parameters. Preserve every catalog case including renamed or duplicate captures.',
                          'archives': archives, 'aligner_sha256': aligner, 'asr_sha256': asr, 'clocks': plans})
    print({clock: {key: plan[key] for key in ('logical','new_unique')} for clock, plan in plans.items()}, flush=True)


def merge(root, pin):
    plan = read_pinned(root/PLAN, pin)
    caches = archived_rows(plan['archives'], plan['aligner_sha256'], plan['asr_sha256'])
    for clock, spec in BROAD_CLOCKS.items():
        selection = plan['clocks'][clock]
        rows = read_pinned(root/spec['catalog'], selection['full_sha256'])[spec['list']]
        fresh_input = read_pinned(root/('new-'+spec['catalog']), selection['new_sha256'])[spec['list']]
        configs = expected_settings(clock, plan['aligner_sha256'], plan['asr_sha256'])
        fresh = {}
        metadata = None
        if fresh_input:
            metadata = load(root/('new-'+spec['score']))
            if (metadata[spec['pin']] != selection['new_sha256'] or settings(metadata, clock) != configs):
                raise ValueError('Fresh recognition settings or catalog changed')
            fresh = inventory(metadata['rows'], spec['id'])
            if set(fresh) != set(inventory(fresh_input, spec['id'])):
                raise ValueError('Fresh recognition denominator changed')
        archive_cache = {}
        output = []
        for row in rows:
            name = row[spec['id']]
            key, waveform = identity(row, clock, root)
            source = selection['selection'][name]
            if source['archive'] == 'new':
                record = dict(fresh[source['id']])
                if key != identity(inventory(fresh_input, spec['id'])[source['id']], clock, root)[0]:
                    raise ValueError('New clock alias changed recognition input')
            else:
                if caches[clock].get(key) != source:
                    raise ValueError('Archived clock alias changed recognition input')
                archive = source['archive']
                if archive not in archive_cache:
                    receipt = load(Path(plan['archives'][archive]['root'])/spec['score'])
                    archive_cache[archive] = inventory(receipt['rows'], spec['id'])
                    if metadata is None:
                        metadata = receipt
                record = dict(archive_cache[archive][source['id']])
            if record[spec['wav']] != waveform:
                raise ValueError('Recognition output implies another original PCM')
            record[spec['id']] = name
            if clock == 'ctc':
                record.update(file=row['playback']['file'], label=row['review_stratum'], speaker=row['speaker'])
            output.append(record)
        if metadata is None:
            raise ValueError('No actual recognizer metadata')
        dest = root/spec['score']
        dest.parent.mkdir(exist_ok=True)
        write_json(dest, {'scope': metadata['scope'], **configs, spec['pin']: selection['full_sha256'], 'rows': output,
                          'archive_reuse': {'plan_sha256': pin, 'logical': len(rows), 'new_unique': len(fresh_input)}})
    print({clock: {'logical': value['logical'], 'new_unique': value['new_unique']}
           for clock, value in plan['clocks'].items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare','merge'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--archive', nargs=2, action='append', default=[], metavar=('ROOT','SHA256'))
    parser.add_argument('--aligner-sha256')
    parser.add_argument('--asr-sha256')
    parser.add_argument('--plan-sha256')
    args = parser.parse_args()
    if args.mode == 'prepare':
        if not args.aligner_sha256 or not args.asr_sha256:
            parser.error('Prepare needs the exact recognizer model digests')
        prepare(args.root, args.archive, args.aligner_sha256, args.asr_sha256)
    else:
        if not args.plan_sha256:
            parser.error('Merge needs the pinned cache plan')
        merge(args.root, args.plan_sha256)
