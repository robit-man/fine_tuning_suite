"""Register full-coverage native Prism delivery continuation and replay."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json
import random

from prism_expression_fit_data import load_affect_selection_examples
from prepare_contextual_history_alignment import load_history_examples
from prepare_affect_selection_curriculum import digest, write
from training_suite.sophon_affect import split_affect


LANES = ('audio-free', 'audio-tools', 'exact-caller-text')
REPLAY_UPDATES = 320
SEED = 4721


def source_examples(plan):
    sources = plan['sources']
    single = load_affect_selection_examples(Path(sources['single']['root']), sources['single']['sha256'])
    history = load_history_examples(Path(sources['history']['root']), sources['history']['sha256'])
    ids = [sample.name for values in (single, history) for split in values.values() for sample in split]
    if len(ids) != len(set(ids)):
        raise ValueError('Contextual source examples have duplicate identities across splits')
    return single, history


def paired_histories(samples):
    families = defaultdict(dict)
    for sample in samples:
        name, arm = sample.name.rsplit('-',1)
        if arm not in ('expressive','neutral') or arm in families[name]:
            raise ValueError('Unexpected history contrast member')
        families[name][arm] = sample
    for family, pair in families.items():
        if set(pair) != {'expressive','neutral'}:
            raise ValueError(f'Incomplete paired history {family}')
        a,b = pair['expressive'],pair['neutral']
        if ((a.input_sha256,a.request,a.verbatim,a.split) != (b.input_sha256,b.request,b.verbatim,b.split)
                or a.history[-1] != b.history[-1] or a.history[0] == b.history[0]
                or split_affect(a.response)[0] is None or split_affect(b.response)[0] is not None):
            raise ValueError(f'History pair no longer isolates intended delivery through context: {family}')
    return families


def register(args):
    sources={kind:{'root':str(path.resolve()),'sha256':digest(path/'lexical-evidence.sha256')} for kind,path in
             (('single',args.single),('history',args.history))}
    single,history=source_examples({'sources':sources})
    pairs=paired_histories(history['train'])
    if len(pairs)!=36:
        raise ValueError('All original fitting history styles and grades must be present before this full-exposure fit')
    grids=defaultdict(list)
    for lane in LANES:
        for sample in single['train']:
            cue,_=split_affect(sample.response)
            category=(cue.style+':'+cue.grade) if cue else 'neutral'
            grids[(lane,category)].append({'kind':'single','lane':lane,'cases':[sample.name]})
        for family,pair in pairs.items():
            cue,_=split_affect(pair['expressive'].response)
            grids[(lane,cue.style+':'+cue.grade)].append({'kind':'history','lane':lane,
                'cases':[pair['expressive'].name,pair['neutral'].name]})
    rng=random.Random(SEED)
    for bucket in grids.values():rng.shuffle(bucket)
    keys=sorted(grids);exposure=[]
    while keys:
        rng.shuffle(keys)
        for key in keys:exposure.append(grids[key].pop())
        keys=[key for key in keys if grids[key]]
    schedule=[];replayed=0
    for index,group in enumerate(exposure,1):
        schedule.append(group)
        target=REPLAY_UPDATES*index//len(exposure)
        while replayed<target:
            schedule.append({'kind':'replay','ordinal':replayed});replayed+=1
    # Every admitted example is exposed exactly once in each serving context.
    expected={(lane,sample.name) for lane in LANES for sample in single['train']+history['train']}
    actual=[(group['lane'],name) for group in exposure for name in group['cases']]
    if set(actual)!=expected or len(actual)!=len(expected):
        raise ValueError('Native delivery continuation does not expose the complete fitting set')
    parent=args.parent
    parent_summary=json.loads((parent/'fit/summary.json').read_text())
    parent_adapter=parent/'fit/attention.safetensors'
    if parent_summary['completed_updates']!=480 or digest(parent_adapter)!=parent_summary['adapter_sha256']:
        raise ValueError('Experimental warm start must be the completed prior native contextual fit')
    profile=json.loads((parent/'profile.json').read_text());profile['qwen4']['adapter']={'path':str(parent_adapter),'sha256':digest(parent_adapter)}
    args.out.mkdir(mode=0o700,exist_ok=True)
    write(args.out/'profile.json',profile)
    acoustic=Path((parent/'acoustic-recipe.path').read_text().strip())
    tool_context=parent/'tool-context.json'
    recipe=json.loads((parent/'fit/recipe.json').read_text())
    if digest(acoustic)!=recipe['acoustic_recipe_sha256'] or digest(tool_context)!=recipe['pinned_tool_context_sha256']:
        raise ValueError('Original action and acoustic rehearsal context changed')
    plan={'scope':'Native full-coverage contextual delivery continuation with every admitted single-turn and paired multi-turn fitting example exposed in both primary acoustic contexts and exact caller text. Each history pair shares original caller PCM and spoken words; joint optimizer group. Original native typed action, ordinary speech, and acoustic tool rehearsal retained at320 updates. Separate held generation and physical speech qualification required.',
          'sources':sources,'parent':str(parent),'parent_fit_sha256':digest(parent/'fit/summary.json'),'parent_adapter_sha256':digest(parent_adapter),
          'profile_sha256':digest(args.out/'profile.json'),'tool_context':str(tool_context),'tool_context_sha256':digest(tool_context),
          'acoustic_recipe':str(acoustic),'acoustic_recipe_sha256':digest(acoustic),'depth':recipe['depth'],'rank':recipe['rank'],
          'seed':SEED,'lanes':LANES,'updates':len(schedule),'counts_by_kind':dict(Counter(group['kind'] for group in schedule)),
          'unique_delivery_exposures':len(actual),'single_counts':{k:len(v) for k,v in single.items()},
          'history_counts':{k:len(v) for k,v in history.items()},'schedule':schedule}
    write(args.out/'registration.json',plan)
    print(json.dumps({k:v for k,v in plan.items() if k in ('updates','counts_by_kind','unique_delivery_exposures','single_counts','history_counts')}),flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for name in ('single','history','parent','out'):cli.add_argument('--'+name,type=Path,required=True)
    register(cli.parse_args())
