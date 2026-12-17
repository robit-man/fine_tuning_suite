"""Early original-level actual PCM packet and peak screen against exact cached stock."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from score_native_audibility import measures


def load(path):
    return read_pinned(path, digest(path))


def score(root, previous):
    arm = load(root / 'qualification-contract.json')['arm']
    registration = load(root / 'registration.json')
    baseline = load(root / 'base/summary.json')
    candidate = load(root / arm / 'summary.json')
    pin = digest(root / 'registration.json')
    if any(item['registration_sha256'] != pin for item in (baseline,candidate)):
        raise ValueError('Actual physical screen registration changed')
    old = load(previous / 'decision.json')
    old_rows = {row['id']:row for row in old['rows'] if row['arm']=='base'}
    base_rows = {row['id']:row for row in baseline['rows']}
    new_rows = {row['id']:row for row in candidate['rows']}
    expected = {row['id'] for row in registration['rows']}
    if set(old_rows) != expected or set(base_rows) != expected or set(new_rows) != expected:
        raise ValueError('Incomplete actual physical comparison')
    groups,rows = defaultdict(list),[]
    for key in sorted(expected):
        prior, before, row = old_rows[key],base_rows[key],new_rows[key]
        if prior['target']['sha256'] != before['sha256']:
            raise ValueError('Existing baseline physical measurement refers to different audio')
        audio = pcm16(Path(row['file']),row['sha256'])
        if len(audio)!=row['samples']:
            raise ValueError('Actual waveform clock changed')
        physical=measures(audio,{},words(row['text']))
        result={'id':key,'partition':row['partition'],'group':row['group'],'arm':arm,
            'source_sha256':before['sha256'],'target_sha256':row['sha256'],
            'base':prior['actual_physical'],'actual':physical}
        rows.append(result)
        groups[row['partition'],row['group']].append(result)
    summary={}
    for (partition,group),members in groups.items():
        paired=[row for row in members if row['base']['packet_modulation_db'] is not None and row['actual']['packet_modulation_db'] is not None]
        result={'cases':len(members),'supported_packet_cases':len(paired),
            'full_scale_recordings':sum(row['actual']['full_scale_samples']>0 for row in members),
            'oversampled_peak_breaches':sum(row['actual']['oversampled_peak_dbfs']>0 for row in members)}
        if paired:
            result.update(base_packet_db=median(row['base']['packet_modulation_db'] for row in paired),
                actual_packet_db=median(row['actual']['packet_modulation_db'] for row in paired),
                paired_median_change_db=median(row['actual']['packet_modulation_db']-row['base']['packet_modulation_db'] for row in paired),
                lower_packet_modulation=sum(row['actual']['packet_modulation_db']<row['base']['packet_modulation_db'] for row in paired))
        summary.setdefault(partition,{})[group]=result
    write_json(root/'physical-screen.json',{'scope':'Measured continuous original-level actual PCM packet-phase low-band modulation and oversampled peak. Exact stock evidence reused; independent words, identity and perceptual gates separate.',
        'registration_sha256':pin,'previous_decision_sha256':digest(previous/'decision.json'),
        'candidate_capture_sha256':digest(root/arm/'summary.json'),'summary':summary,'rows':rows})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--previous',type=Path,required=True)
    args=cli.parse_args()
    score(args.root,args.previous)
