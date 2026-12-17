"""Score actual autoregressive graded voice controls on all registered fitting/internal requests."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from qualify_causal_voice_controls import evidence, load, summarize_guards


def evaluate(root, grades):
    registration = load(root/'registration.json')
    original = read_pinned(grades, registration['grade_registration_sha256'])
    capture = load(root/'capture/summary.json')
    if capture['registration_sha256'] != digest(root/'registration.json'):
        raise ValueError('Actual generated cue replay belongs to another registration')
    controls = evidence(root)
    enrolled = {row['id'] for row in registration['rows']}
    rows = []
    for case in original['rows']:
        if case['partition']=='separate-validation':
            continue
        for epoch in (4,8):
            for route in ('native','committed'):
                rendered = case['id'] in enrolled
                members = [controls[case['id'],f'epoch-{epoch}-{grade}-{route}'] for grade in ('light','strong')] if rendered else []
                for word in case['observations']:
                    for axis,key,scale in ((0,'target_pitch_st',3.),(1,'target_hnr_db',4.)):
                        desired = word[key]
                        actual = []
                        for item in members:
                            a = item['source_measures'].get(word['index'], [None]*4)[axis]
                            b = item['target_measures'].get(word['index'], [None]*4)[axis]
                            actual.append(float(b-a) if a is not None and b is not None else None)
                        if not rendered:
                            actual=[None,None]
                        supported = None not in actual
                        ordered = bool(supported and (actual[1]-actual[0])*(desired[1]-desired[0])>0.)
                        errors = [abs(a-b)/scale if a is not None else 4. for a,b in zip(actual,desired,strict=True)]
                        rows.append({'id':case['id'],'partition':case['partition'],'family':case['family'],'style':case['style'],
                                     'word':word['index'],'epoch':epoch,'route':route,'axis':key,'rendered':rendered,
                                     'actual':actual,'desired':desired,'observed':supported,'ordered':ordered,
                                     'all_guards':bool(members and all(all(item['guards'].values()) for item in members)),
                                     'loss':float(np.mean(errors)),'zero_loss':float(np.abs(desired).mean()/scale)})
    groups = defaultdict(list)
    for row in rows:
        groups[row['partition'],row['epoch'],row['route'],row['axis']].append(row)
    summary = {}
    for (part,epoch,route,axis), cases in groups.items():
        rendered=[row for row in cases if row['rendered']]
        families=defaultdict(list)
        for row in rendered:
            families[row['family']].append(row)
        summary.setdefault(part,{}).setdefault(f'epoch-{epoch}-{route}',{})[axis]={
            'registered_word_grades':len(cases),'rendered_word_grades':len(rendered),'both_observed':sum(row['observed'] for row in rendered),
            'ordered':sum(row['ordered'] for row in rendered),'ordered_with_all_guards':sum(row['ordered'] and row['all_guards'] for row in rendered),
            'family_balanced_loss':float(np.mean([np.mean([row['loss'] for row in values]) for values in families.values()])) if families else None,
            'family_balanced_zero_loss':float(np.mean([np.mean([row['zero_loss'] for row in values]) for values in families.values()])) if families else None}
    return {'scope':'Actual autoregressive cue control on fixed native and committed paths. All registered missing styles reported; no separate-validation scripts opened. Both independent word clocks, paired voice, original-level peak and per-word acoustic grades. No human naturalness or live release claim.',
            'summary':summary,'word_voice_guards':summarize_guards(controls),'omitted':registration['omitted'],'rows':rows}


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('generated',))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--registration',type=Path,required=True)
    args=parser.parse_args()
    write_json(args.root/'control-decision.json',evaluate(args.root,args.registration))
