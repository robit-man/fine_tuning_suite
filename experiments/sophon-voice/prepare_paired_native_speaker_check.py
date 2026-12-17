"""Stage changed actual native PCM pairs for the existing independent speaker scorer."""

from argparse import ArgumentParser
from pathlib import Path
import os

from audit_opening_breath import digest, read_pinned, write_json


def prepare(reference, candidate, out):
    panel = read_pinned(reference/'registration.json', digest(reference/'registration.json'))
    if panel != read_pinned(candidate/'registration.json', digest(candidate/'registration.json')):
        raise ValueError('Paired speaker check requires the original registered input panel')
    summaries = [read_pinned(path/'summary.json', digest(path/'summary.json')) for path in (reference, candidate)]
    indexes = [{row['id']: row for row in summary['rows']} for summary in summaries]
    expected = {row['id'] for row in panel['clips']}
    if any(set(index) != expected for index in indexes):
        raise ValueError('Paired speaker check has missing registered inputs')
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    audio = out/'audio'
    audio.mkdir(mode=0o700)
    rows = []
    for clip in panel['clips']:
        key = clip['id']
        before, after = (index[key] for index in indexes)
        if before['status'] != 'captured' or after['status'] != 'captured' or before['sha256'] == after['sha256']:
            continue
        pairs = {}
        for arm, take, root in (('baseline',before,reference),('candidate',after,candidate)):
            source = (root/take['file']).resolve()
            if not source.is_relative_to(root.resolve()) or digest(source) != take['sha256']:
                raise ValueError('Paired original PCM changed')
            dest = audio/f'{key}-{arm}.wav'
            os.link(source, dest)
            pairs[arm] = {'status': 'captured', 'file': str(dest.relative_to(out)), 'sha256': take['sha256'], 'samples': take['samples']}
        rows.append({'id': key, 'text': clip['text'], 'baseline': pairs['baseline'], 'grades': {'candidate': pairs['candidate']}})
    write_json(out/'summary.json', {'scope': 'Every changed captured original PCM on the registered native panel; same explicit cue and voice before/after.',
                                   'speaker_scope': 'Independent CAM++/ECAPA paired original-level PCM on changed native direct controls.',
                                   'reference_capture_sha256': digest(reference/'summary.json'),
                                   'candidate_capture_sha256': digest(candidate/'summary.json'), 'rows': rows})
    print(len(rows), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('reference','candidate','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    a=parser.parse_args()
    prepare(a.reference,a.candidate,a.out)
