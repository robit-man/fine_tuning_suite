"""Native Prism continuation with matched history cue supervision and full exposure."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import os

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from fit_prism_receipt_adapter import (ACOUSTIC_CYCLE, ScheduledTarget, acoustic_replay,
    answer_logits, cache_acoustic_target, checkpoint_adapted_layers, loss, no_tool_loss, pack,
    pack_text_history, reply_contrast_span, save_state)
from prepare_affect_selection_curriculum import digest, write
from prepare_prism_contextual_continuation import LANES, paired_histories, source_examples
from prism_expression_fit_data import media_for
from prism_frozen_prefix_cache import FrozenPrefixCache
from prism_receipt_tasks import make_cases
from training_suite.models.qwen4_audio_backplane import Qwen4AudioInput
from training_suite.models.qwen4_tool_adapter import SCHEMA, adapter_parameters, attention_output_targets
from training_suite.sophon_affect import split_affect
from training_suite.sophon_harness_session import phosphor_live_prompt
from training_suite.sophon_native_server import load_acoustic_stack, read_profile
from training_suite.sophon_runtime import _tool_validators
from training_suite.training.acoustic_projection import scheduled_examples


@dataclass(frozen=True)
class DeliveryTarget:
    packed: object
    focus: slice | None
    alternative: int | None
    tools_visible: bool


def answer_tokens(packed):
    if isinstance(packed,Qwen4AudioInput):
        positions=packed.labels[0].ne(-100).nonzero(as_tuple=True)[0]
        return packed.input_ids,positions,packed.labels[0,positions]
    ids,positions,labels=packed
    return ids,positions+1,labels


def pack_delivery(backplane,prompt,example,lane,media,tools,alternative):
    messages=example.messages(prompt)
    visible=tools if lane!='audio-free' else None

    def packed(response):
        if lane=='exact-caller-text':
            spoken=[dict(message) for message in messages]
            spoken[-1]['content']=example.request
            spoken.append({'role':'assistant','content':response})
            return pack_text_history(backplane,spoken,visible,example.name,only_final=True)
        return cache_acoustic_target(backplane.pack(messages,media[example.input_sha256],tools=visible,response=response))

    chosen=packed(example.response)
    if alternative is None:
        return DeliveryTarget(chosen,None,None,visible is not None)
    opposite=packed(alternative)
    actual,other=answer_tokens(chosen),answer_tokens(opposite)
    # Both continuations use the same native prompt and exact intended words.
    # Supervise changed native control tokens, plus an actual first-token
    # preference against the opposite delivery, at their shared prefix.
    start=reply_contrast_span(actual,other,tokens=1).start
    right=actual[2].tolist();wrong=other[2].tolist();suffix=0
    for a,b in zip(reversed(right[start:]),reversed(wrong[start:])):
        if a!=b:break
        suffix+=1
    focus=slice(start,max(start+1,len(right)-suffix))
    return DeliveryTarget(chosen,focus,wrong[start],visible is not None)


def delivery_loss(backplane,target,tool_open):
    logits,labels=answer_logits(backplane,target.packed)
    lexical=F.cross_entropy(logits,labels)
    objective=lexical
    if target.focus is not None:
        control=F.cross_entropy(logits[target.focus],labels[target.focus])
        i=target.focus.start
        margin=logits[i,labels[i]]-logits[i,target.alternative]
        objective=objective+control+.25*F.softplus(.5-margin)
    if target.tools_visible:
        objective=objective+.15*no_tool_loss(logits,tool_open)
    return objective,lexical


def alternatives(single,history):
    result={sample.name:sample.verbatim for sample in single if split_affect(sample.response)[0] is not None}
    for pair in paired_histories(history).values():
        a,b=pair['expressive'],pair['neutral'];result[a.name]=b.response;result[b.name]=a.response
    return result


@torch.no_grad()
def validate(backplane,replay,delivery,tool_open,update):
    total=sum(map(len,replay.values()))+sum(map(len,delivery.values()));done=0
    replay_losses={};delivery_scores={}
    print(json.dumps({'phase':'validation','update':update,'done':done,'total':total}),flush=True)
    for name,group in replay.items():
        values=[]
        for target in group:
            values.append(float(loss(backplane,target)));done+=1
            if done%8==0:print(json.dumps({'phase':'validation','update':update,'done':done,'total':total}),flush=True)
        replay_losses[name]=sum(values)/len(values)
    for name,group in delivery.items():
        values=[];word_losses=[]
        for target in group:
            objective,lexical=delivery_loss(backplane,target,tool_open)
            values.append(float(objective));word_losses.append(float(lexical));done+=1
            if done%8==0:print(json.dumps({'phase':'validation','update':update,'done':done,'total':total}),flush=True)
        delivery_scores[name]={'objective':sum(values)/len(values),'answer_ce':sum(word_losses)/len(word_losses),'cases':len(values)}
    print(json.dumps({'phase':'validation','update':update,'done':total,'total':total}),flush=True)
    return {'update':update,'replay':replay_losses,'delivery':delivery_scores,
            'mean_replay':sum(replay_losses.values())/len(replay_losses),
            'mean_delivery':sum(row['objective'] for row in delivery_scores.values())/len(delivery_scores)}


def run(args):
    if digest(args.root/'registration.json')!=args.plan_sha256:
        raise ValueError('Full contextual continuation schedule changed')
    plan=json.loads((args.root/'registration.json').read_text())
    for path,pin in ((args.root/'profile.json',plan['profile_sha256']),(Path(plan['tool_context']),plan['tool_context_sha256']),
                     (Path(plan['acoustic_recipe']),plan['acoustic_recipe_sha256']),
                     (Path(plan['parent'])/'fit/summary.json',plan['parent_fit_sha256'])):
        if digest(path)!=pin:raise ValueError(f'Native continuation input changed: {path}')
    single,history=source_examples(plan)
    tools=json.loads(Path(plan['tool_context']).read_text())['expression_tool_definitions'];_tool_validators(tools)
    profile=read_profile(args.root/'profile.json');profile['system_prompt']=phosphor_live_prompt(profile['system_prompt'])
    backplane,embed,metadata=load_acoustic_stack(profile,args.cuda_memory_limit_mib)
    if metadata['native_attention_adapter_sha256']!=plan['parent_adapter_sha256']:
        raise ValueError('Native continuation initialization differs from prior fit')
    out=args.root/'fit';out.mkdir(mode=0o700,exist_ok=args.resume)
    write(out/'ready.json',{'gpu':os.environ['CUDA_VISIBLE_DEVICES'],'pid':os.getpid(),'runtime':metadata})
    adapter_names=attention_output_targets(backplane.model,plan['depth'])
    if adapter_names!=metadata['native_attention_adapter_targets']:
        raise ValueError('Native attention adapter targets changed')
    adapters={name:backplane.model.get_submodule(name) for name in adapter_names}
    if any(module.down.shape[0]!=plan['rank'] or module.gain!=1 for module in adapters.values()):
        raise ValueError('Native attention adapter scale changed')
    parameters=adapter_parameters(adapters)
    for parameter in parameters.values():parameter.requires_grad_(True)
    checkpoint_adapted_layers(backplane.model,plan['depth'])
    backplane.frozen_prefix_cache=FrozenPrefixCache(backplane.model,plan['depth'],args.frozen_prefix_cache_mib)
    tool_open,=backplane.tokenizer.tokenize_segment('<tool_call>',allow_special=True)
    train=[ScheduledTarget('typed',pack(backplane,case)) for case in make_cases('train')]
    replay_validation={'typed':[pack(backplane,case) for case in make_cases('validation')]}
    audio_replay,audio_validation=acoustic_replay(backplane,profile,Path(plan['acoustic_recipe']))
    train.extend(audio_replay);replay_validation.update(audio_validation)
    replay_count=plan['counts_by_kind']['replay']
    replay_order=scheduled_examples(train,ACOUSTIC_CYCLE,replay_count,plan['seed'])
    media=media_for((sample for group in (single,history) for split in ('train','validation') for sample in group[split]),embed,device='cpu')
    targets={};validation={}
    for split in ('train','validation'):
        opposite=alternatives(single[split],history[split])
        for lane in LANES:
            for group,examples in (('single',single[split]),('history',history[split])):
                for example in examples:
                    target=pack_delivery(backplane,profile['system_prompt'],example,lane,media,tools,opposite.get(example.name))
                    if split=='train':targets[lane,example.name]=target
                    else:validation.setdefault(group+'/'+lane,[]).append(target)
                print(json.dumps({'phase':'packed','split':split,'lane':lane,'group':group,'cases':len(examples)}),flush=True)
    exposure={(g['lane'],name) for g in plan['schedule'] if g['kind']!='replay' for name in g['cases']}
    if set(targets)!=exposure:raise ValueError('Actual native packed fitting targets do not match all registered exposures')
    recipe={'schema':SCHEMA,'registration_sha256':args.plan_sha256,'profile_sha256':plan['profile_sha256'],
            'routine_sha256':digest(Path(__file__)),'depth':plan['depth'],'rank':plan['rank'],'alpha':plan['rank'],
            'updates':plan['updates'],'learning_rate':args.learning_rate,'seed':plan['seed'],
            'replay_order':replay_order,'frozen_prefix_cache_mib':args.frozen_prefix_cache_mib,
            'control_weight':1.,'paired_preference_weight':.25,'no_tool_weight':.15,'native_final_answer_only':True}
    recipe_bytes=json.dumps(recipe,sort_keys=True).encode();identity=sha256(recipe_bytes).hexdigest()
    recipe_path=out/'recipe.json';state=out/'state.pt';artifact=out/'attention.safetensors';journal=out/'steps.jsonl'
    optimizer=torch.optim.AdamW(parameters.values(),lr=args.learning_rate)
    torch.manual_seed(plan['seed']);start=0
    if args.resume:
        if digest(recipe_path)!=identity:raise ValueError('Resumed native training recipe changed')
        saved=torch.load(state,map_location='cpu',weights_only=True)
        if saved['identity']!=identity:raise ValueError('Resumed native training state changed')
        for name,parameter in parameters.items():parameter.data.copy_(saved['tensors'][name])
        optimizer.load_state_dict(saved['optimizer']);start=saved['step'];best=saved['best_loss']
        initial=json.loads((out/'initial.json').read_text())
        lines=journal.read_text().splitlines()
        if len(lines)<start:raise ValueError('Actual optimizer progress journal incomplete')
        if len(lines)>start:
            archive=out/f'steps-uncommitted-{len(lines)}.jsonl';archive.write_text('\n'.join(lines[start:])+'\n')
            journal.write_text('\n'.join(lines[:start])+'\n')
    else:
        recipe_path.write_bytes(recipe_bytes)
        initial=validate(backplane,replay_validation,validation,tool_open,0);write(out/'initial.json',initial)
        best=initial['mean_delivery'];save_state(state,identity,0,parameters,optimizer,best_loss=best)
    if not backplane.frozen_prefix_cache.verified:
        # Resume must independently prove exact native frozen-prefix reuse too.
        with torch.no_grad():loss(backplane,replay_validation['typed'][0])
        if not backplane.frozen_prefix_cache.verified:raise ValueError('Native frozen prefix was not verified')
    validation_steps={plan['updates']//2,plan['updates']}
    checkpoint_meta={'schema':SCHEMA,'base_index_sha256':digest(profile['model']/'model.safetensors.index.json'),
        'base_config_sha256':digest(profile['model']/'config.json'),'depth':str(plan['depth']),'rank':str(plan['rank']),
        'alpha':str(plan['rank']),'recipe_sha256':identity}
    for index in range(start,plan['updates']):
        item=plan['schedule'][index];optimizer.zero_grad(set_to_none=True);objective=0.
        if item['kind']=='replay':
            replay=train[replay_order[item['ordinal']]];value=loss(backplane,replay.sample);value.backward();objective=float(value.detach())
        else:
            for name in item['cases']:
                value,_=delivery_loss(backplane,targets[item['lane'],name],tool_open)
                (value/len(item['cases'])).backward();objective+=float(value.detach())/len(item['cases'])
        gradient=float(torch.nn.utils.clip_grad_norm_(parameters.values(),1.,error_if_nonfinite=True));optimizer.step()
        step=index+1;row={'step':step,'target':item,'training_loss':objective,'grad_norm':gradient}
        if step in validation_steps:
            score=validate(backplane,replay_validation,validation,tool_open,step)
            # Select only on fixed internal calibration. Full independent
            # generation and action retention determine release eligibility.
            guard=score['mean_replay']<=initial['mean_replay']+.03
            selected=guard and score['mean_delivery']<best
            score.update(replay_guard=guard,selected=selected);write(out/f'validation-{step}.json',score)
            if selected:
                best=score['mean_delivery'];temporary=artifact.with_suffix('.pending')
                save_file({name:p.detach().cpu().contiguous() for name,p in parameters.items()},str(temporary),
                          {**checkpoint_meta,'checkpoint_update':str(step)})
                temporary.replace(artifact)
            row['validation']=score
        with journal.open('a') as stream:stream.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
        if step%12==0 or step in validation_steps:save_state(state,identity,step,parameters,optimizer,best_loss=best)
    write(out/'summary.json',{'scope':plan['scope'],'completed_updates':plan['updates'],'recipe_sha256':identity,
          'parent_adapter_sha256':plan['parent_adapter_sha256'],'adapter_sha256':digest(artifact) if artifact.exists() else None,
          'selected_candidate':artifact.exists(),'best_validation_delivery':best,'initial':initial,
          'prefix_cache':backplane.frozen_prefix_cache.stats(),'runtime':metadata,'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved()})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True);cli.add_argument('--plan-sha256',required=True)
    cli.add_argument('--cuda-memory-limit-mib',type=int,required=True);cli.add_argument('--learning-rate',type=float,default=.00015)
    cli.add_argument('--frozen-prefix-cache-mib',type=int,default=24576);cli.add_argument('--resume',action='store_true')
    run(cli.parse_args())
