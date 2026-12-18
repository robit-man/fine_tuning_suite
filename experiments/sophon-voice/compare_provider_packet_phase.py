"""Measure the native 320 ms phase component against matched original provider speech."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from audit_chunk_seams import envelope, pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from compare_native_expression import verified_word_clocks, word_catalog


HOP = 480
RATE = 24000
PERIOD = 16
BANDS = {'low_25_110_hz': (25,110), 'upper_110_300_hz': (110,300)}


def components(level, mask):
    indices = np.flatnonzero(mask)
    if len(indices) < 2*PERIOD or indices[-1]-indices[0] < 2*PERIOD-1:
        return None
    phase = (indices+.5)*2*np.pi/PERIOD
    position = (indices-indices.mean())/max(1.,np.ptp(indices))
    design = np.column_stack((np.ones(len(indices)),position,np.cos(phase),np.sin(phase)))
    if np.linalg.matrix_rank(design) != 4:
        return None
    coefficients = np.linalg.lstsq(design,level[indices],rcond=None)[0][-2:]
    return {'cos_db':float(coefficients[0]),'sin_db':float(coefficients[1]),
            'amplitude_db':float(2*np.linalg.norm(coefficients)),'frames':len(indices)}


def measure(root, take, clock):
    audio = pcm16(root/take['file'],take['waveform_sha256'])
    if len(audio) != take['samples']:
        raise ValueError('Original packet analysis sample count changed')
    edits, spans, _ = clock
    n = len(audio[HOP//2::HOP])
    time = (np.arange(n)+.5)*HOP/RATE
    in_words = np.zeros(n,dtype=bool)
    any_words = np.zeros(n,dtype=bool)
    for span in spans.values():
        ctc, whisper = span['ctc'], span['whisper']
        start, stop = max(ctc['start_s'],whisper[0]),min(ctc['end_s'],whisper[1])
        in_words |= (time >= start) & (time <= stop)
        any_words |= (time >= min(ctc['start_s'],whisper[0])) & (time <= max(ctc['end_s'],whisper[1]))
    complete = not any(edits) and len(spans)==len(words(take['text']))
    masks = {'full':np.ones(n,dtype=bool),'inside_supported_words':in_words,
             'outside_all_timed_words':~any_words if complete else np.zeros(n,dtype=bool)}
    return {'samples':len(audio),'sha256':take['waveform_sha256'],'word_edits':edits,
            'complete_word_timing':complete,'supported_words':len(spans),
            'bands':{band:{scope:components(envelope(audio,limits)[HOP//2::HOP],mask)
                           for scope,mask in masks.items()} for band,limits in BANDS.items()}}


def vector_summary(values):
    if not values:
        return {'count':0,'median_amplitude_db':None,'coherent_amplitude_db':None}
    cos = mean(value['cos_db'] for value in values)
    sin = mean(value['sin_db'] for value in values)
    return {'count':len(values),'median_amplitude_db':median(value['amplitude_db'] for value in values),
            'coherent_amplitude_db':float(2*np.hypot(cos,sin)),
            'mean_cos_db':cos,'mean_sin_db':sin,
            'coherent_phase_ms':float((np.arctan2(sin,cos)%(2*np.pi))*PERIOD*HOP/RATE*1000/(2*np.pi))}


def compare(args):
    provider = read_pinned(args.provider/'word-target-registration-partial-axis.json',args.provider_sha256)
    panel = read_pinned(args.native/'registration.json',args.native_sha256)
    groups = {(row['style'],row['text']):row for row in panel['groups']}
    roots = {'provider':args.provider,'native':args.native}
    if args.candidate:
        if panel != read_pinned(args.candidate/'registration.json',args.native_sha256):
            raise ValueError('Candidate packet analysis must preserve original native panel')
        roots['candidate'] = args.candidate
    contexts = {}
    for arm, root in roots.items():
        catalog = word_catalog(root)
        clocks = verified_word_clocks(root,catalog)
        contexts[arm] = catalog,clocks
    rows = []
    for source in provider['coverage']:
        key = source['style'],source['text']
        native = groups[key]
        for grade in ('neutral','light','strong'):
            ids = {'provider':source['takes'][grade]['id'],'native':native['arms'][grade]}
            if args.candidate:
                ids['candidate'] = ids['native']
            takes = {}
            for arm, name in ids.items():
                catalog,clocks = contexts[arm]
                if name not in catalog:
                    takes[arm] = None
                    continue
                take = catalog[name]
                if take['text'] != source['text']:
                    raise ValueError('Matched original provider/native script differs')
                if arm=='provider' and take['waveform_sha256']!=source['takes'][grade]['sha256']:
                    raise ValueError('Original measured provider PCM differs')
                takes[arm] = measure(roots[arm],take,clocks[name])
            rows.append({'family':source['family'],'style':source['style'],'grade':grade,'text':source['text'],'takes':takes})
    totals = {}
    for band in BANDS:
        totals[band] = {}
        for scope in ('full','inside_supported_words','outside_all_timed_words'):
            records = []
            for row in rows:
                values = {arm:take['bands'][band][scope] if take is not None else None for arm,take in row['takes'].items()}
                if all(value is not None for value in values.values()):
                    records.append(values)
            result = {'registered':len(rows),'comparable':len(records),
                      **{arm:vector_summary([row[arm] for row in records]) for arm in roots}}
            if records:
                result['native_minus_provider_median_db'] = median(row['native']['amplitude_db']-row['provider']['amplitude_db'] for row in records)
                if args.candidate:
                    result['candidate_minus_native_median_db'] = median(row['candidate']['amplitude_db']-row['native']['amplitude_db'] for row in records)
            totals[band][scope] = result
    write_json(args.out,{'scope':'Matched original provider and native 24 kHz PCM, sinusoidal 320 ms envelope component with absolute PCM-origin phase. Native phase coherence may indicate packet-linked artifact; provider uses the same nominal clock as a natural reference. Outside-word measurements require both exact independent transcripts and complete supported word clocks. Signal diagnostic only, not a perceptual parity or artifact-causation decision.',
                         'provider_registration_sha256':args.provider_sha256,'native_registration_sha256':args.native_sha256,
                         'clock_evidence':{arm:digest(root/'clock-evidence.sha256') for arm,root in roots.items()},
                         'registered':len(rows),'totals':totals,'rows':rows})
    print({band:{scope:{'comparable':result['comparable'],'native':result['native']['coherent_amplitude_db'],
                        'provider':result['provider']['coherent_amplitude_db'],
                        **({'candidate':result['candidate']['coherent_amplitude_db']} if args.candidate else {})}
                 for scope,result in values.items()} for band,values in totals.items()},flush=True)


if __name__ == '__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('provider','native','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--candidate',type=Path)
    parser.add_argument('--provider-sha256',required=True)
    parser.add_argument('--native-sha256',required=True)
    compare(parser.parse_args())
