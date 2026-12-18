"""Expand ordinary delivery contexts while retaining original contextual splits."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re

from extend_affect_selection_curriculum import merge
from prepare_affect_selection_curriculum import dialogue_rows, digest, render, write
from repair_affect_selection_recordings import verified_source


def normalized(text):
    return ' '.join(re.findall(r"\w+(?:'\w+)?",text.casefold()))


def register(args, original):
    rows=dialogue_rows(args.dialogue)
    prior=original['registration.json']['rows']
    if not rows or any(row['style']!='neutral' or row['grade']!='none' for row in rows):
        raise ValueError('Ordinary-delivery expansion must have explicit neutral labels')
    for field in ('id','family','request','spoken_reply'):
        old={normalized(row[field]) for row in prior}
        added=[normalized(row[field]) for row in rows]
        if len(set(added))!=len(added) or old & set(added):
            raise ValueError(f'New ordinary-delivery examples overlap prior {field}')
    counts=Counter((row['partition'],row['mode']) for row in rows)
    if any(not counts[partition,mode] for partition in ('fit','internal-calibration','separate-validation') for mode in ('reading','conversation')):
        raise ValueError('Ordinary delivery needs disjoint both reading and conversational contexts in each split')
    plan={'scope':'Independent general ordinary-delivery expansion: genuine normal reading and factual conversational responses, including neutral informational contexts with emotional vocabulary. Original expressive and action training targets, all original recorded failures and holdout partitions preserved. No runtime phrase rule.',
        'source_evidence_sha256':args.source_sha256,'dialogue_sha256':digest(args.dialogue),'rows':rows,
        'counts':[{'partition':p,'mode':m,'count':n} for (p,m),n in sorted(counts.items())]}
    args.out.mkdir(mode=0o700,parents=True,exist_ok=True)
    path=args.out/'registration.json'
    if path.exists():
        import json
        if json.loads(path.read_text())!=plan:
            raise ValueError('Existing ordinary-delivery registration changed')
    else:
        write(path,plan)
    print({'rows':len(rows),'counts':plan['counts']},flush=True)
    return plan


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('register','capture','merge'))
    for name in ('source','out','dialogue','voice-map'):
        cli.add_argument('--'+name,type=Path,required=name!='voice-map')
    cli.add_argument('--source-sha256',required=True);cli.add_argument('--worker-url')
    args=cli.parse_args();args.voice=None
    original=verified_source(args.source,args.source_sha256)
    plan=register(args,original)
    if args.mode=='capture':render(args,plan)
    elif args.mode=='merge':merge(args,original,plan)
