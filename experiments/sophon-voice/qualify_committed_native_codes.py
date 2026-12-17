"""Qualify actual committed code projection with independent original-level speech evidence."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_chunk_seams import envelope, pcm16
from audit_opening_breath import digest, write_json
from qualify_causal_voice_controls import averages, evidence, load
from score_e2_packet_lookahead import packet_modulation


def committed(root, registration):
    capture = load(root / 'capture/summary.json')
    if capture['registration_sha256'] != digest(registration):
        raise ValueError('Committed code replay has another registration')
    records = evidence(root)
    rows = []
    for (name, arm), record in records.items():
        miss = []
        for index, source in record['source_measures'].items():
            target = record['target_measures'].get(index, [None] * 4)
            for a, b, scale in zip(target, source, (3., 4., .2, .2), strict=True):
                if b is not None:
                    miss.append(abs(float(a-b))/scale if a is not None else 4.)
        source = pcm16(Path(record['lexical']['source_path']), record['lexical']['source']['sha256'])
        source_modulation = packet_modulation(envelope(source,(25,110))[240::480],0.,len(source)/24000.)
        target_modulation = record['waveform']['packet_modulation_db']
        packet = target_modulation-source_modulation if source_modulation is not None and target_modulation is not None else None
        rows.append({'id':name,'partition':record['lexical']['partition'],'group':record['lexical']['group'],
                     'arm':arm,'gates':record['guards'],'passed':all(record['guards'].values()),
                     'exact':record['lexical']['target_exact'],'acoustic_error':float(np.mean(miss)) if miss else None,
                     'packet_modulation_change_db':packet,'cam':record['voice']['cam'],'ecapa':record['voice']['ecapa'],
                     'word_edits':record['lexical']['target_edits'],'lost_anchors':record['lexical']['lost_anchors']})
    groups = defaultdict(list)
    for row in rows:
        groups[(row['partition'],row['group'],row['arm'])].append(row)
    summary = {}
    for (partition,group,arm), entries in sorted(groups.items()):
        summary.setdefault(partition,{}).setdefault(group,{})[arm] = {
            'takes':len(entries),'all_guards':sum(row['passed'] for row in entries),'both_exact':sum(row['exact'] for row in entries),
            'gate_misses':{gate:sum(not row['gates'][gate] for row in entries) for gate in entries[0]['gates']},
            'mean_acoustic_error':averages([row for row in entries if row['acoustic_error'] is not None],'acoustic_error'),
            'mean_packet_change_db':averages([row for row in entries if row['packet_modulation_change_db'] is not None],'packet_modulation_change_db'),
            'median_cam':float(np.median([row['cam'] for row in entries])), 'median_ecapa':float(np.median([row['ecapa'] for row in entries])),
            'ctc_edits':sum(row['word_edits'][0] for row in entries),'whisper_edits':sum(row['word_edits'][1] for row in entries)}
    return {'scope':'Independent actual committed-code projection fidelity relative to original native stock, inverse source and qualified provider-native teacher. No teacher codes injected. All acoustic and recognition misses retained.',
            'summary':summary,'prefixes_checked':sum(row['prefixes_checked'] for row in capture['rows']),
            'rows':rows}



if __name__ == '__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('committed',))
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--registration',required=True,type=Path)
    args=parser.parse_args()
    write_json(args.root/'control-decision.json',committed(args.root,args.registration))
