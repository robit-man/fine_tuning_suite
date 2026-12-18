"""Distribute complete native contextual exposure evenly through the optimizer."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from prepare_ornith_speech_acts import hash_file


def run(args):
    plan=json.loads(args.input.read_text());previous=json.loads(args.previous.read_text())
    current={row['id']:row for row in plan['training']+plan['validation']}
    old={row['id']:row for row in previous['training']+previous['validation']}
    if any(current.get(row['id'])!=row for row in previous['validation']):
        raise ValueError('Original frozen held token target changed')
    for row in previous['training']:
        # A larger corpus changes how many random draws the original packer
        # makes before it shuffles the action rehearsal pool. Preserve the
        # exact old paired rehearsal rows instead of silently replacing them.
        if row['id'] not in current and row['kind']=='typed_tool_rehearsal':
            continue
        if current.get(row['id'])!=row:
            raise ValueError('Original native fitting token target changed')
    if any(plan['metadata'].get(name)!=record for name,record in previous['metadata'].items()):
        raise ValueError('Original contextual target metadata changed')
    for key in ('source_snapshot','template_sha256','catalog_sha256','rehearsal_sha256','harness_source_sha256','seed'):
        if plan[key]!=previous[key]:
            raise ValueError(f'Native source or serving context changed: {key}')
    training={row['id']:row for row in plan['training']}
    training.update({row['id']:row for row in previous['training'] if row['kind']=='typed_tool_rehearsal'})
    previous_batches={next(name for name in batch if old[name]['kind']=='affect_selection'):batch for batch in previous['updates']}
    used_rehearsal={name for batch in previous['updates'] for name in batch if old[name]['kind']=='typed_tool_rehearsal'}
    spare=sorted((row['id'] for row in plan['training'] if row['kind']=='typed_tool_rehearsal' and row['id'] not in used_rehearsal),
                 key=lambda name:sha256((str(plan['seed'])+'\0'+name).encode()).hexdigest())
    spare=iter(spare)
    pools=defaultdict(list)
    matched=[]
    for batch in plan['updates']:
        selection=[name for name in batch if training[name]['kind']=='affect_selection']
        if len(selection)!=1 or any(training[name]['split']!='train' for name in batch):
            raise ValueError('Every native update needs one original fitting affect target and its existing action rehearsal')
        name=selection[0]
        if name in previous_batches:
            batch=previous_batches[name]
        else:
            replacement=next(spare,None)
            if replacement is None:
                raise ValueError('New native context has no additional original action rehearsal available')
            batch=[replacement if training[item]['kind']=='typed_tool_rehearsal' else item for item in batch]
        matched.append(batch)
        cue=plan['metadata'][name]['expected_affect']
        key=('neutral','none') if cue is None else (cue['style'],cue['grade'])
        pools[key].append(batch)
    ordered=[]
    for category,batches in pools.items():
        for index,batch in enumerate(batches):
            # Place each category at evenly spaced quantiles. Preserve every
            # real source exposure and its native action/no-action pairing.
            order=Fraction(2*index+1,2*len(batches))
            tie=sha256((str(plan['seed'])+'\0'+'\0'.join(batch)).encode()).hexdigest()
            ordered.append((order,tie,batch))
    schedule=[batch for _,_,batch in sorted(ordered)]
    if Counter(tuple(batch) for batch in matched)!=Counter(tuple(batch) for batch in schedule):
        raise ValueError('Native contextual exposure inventory changed')
    selected={name for batch in schedule for name in batch}
    if not {row['id'] for row in previous['training']}<=selected:
        raise ValueError('Prior actual fitting target omitted from matched schedule')
    plan['updates']=schedule
    plan['training']=[row for name,row in training.items() if name in selected]
    plan['max_tokens']=max(len(row['input_ids']) for row in plan['training']+plan['validation'])
    plan['schedule_evidence']={'scope':'Proportional category interleaving at evenly spaced optimizer quantiles. Every previous actual matched update retained, and every additional independently admitted affect target has a distinct additional original action rehearsal and existing contrast target. Neutral extension adds source diversity, and category order avoids an expressive/neutral tail bias.',
        'unmodified_plan_sha256':hash_file(args.input),'prior_plan_sha256':hash_file(args.previous),
        'category_counts':[{'style':style,'grade':grade,'updates':len(batches)} for (style,grade),batches in sorted(pools.items())],
        'training_targets':len(plan['training']),'validation_targets':len(plan['validation']),'updates':len(schedule)}
    args.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    path=args.out/'plan.json';path.write_text(json.dumps(plan,separators=(',',':'))+'\n')
    print(json.dumps({'plan_sha256':hash_file(path),'updates':len(schedule),'training_targets':len(plan['training']),'validation_targets':len(plan['validation']),
        'neutral_updates':len(pools['neutral','none']),'original_held_targets_retained':len(previous['validation']),'max_tokens':plan['max_tokens']}),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('input','previous','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    run(parser.parse_args())
