"""Validate the actual Qwen4 final-turn codec and matched affect token contrasts."""

from argparse import ArgumentParser
from pathlib import Path
import json

import torch

from fit_prism_receipt_adapter import reply_contrast_span
from fit_prism_contextual_continuation import alternatives
from prepare_affect_selection_curriculum import digest, write
from prepare_prism_contextual_continuation import LANES, paired_histories, source_examples
from preflight_prism_read_receipt_codec import target_tokens
from training_suite.models.qwen4_audio_backplane import verified_qwen4_codec
from training_suite.sophon_harness_session import phosphor_live_prompt


def run(root):
    plan=json.loads((root/'registration.json').read_text())
    source=json.loads((root/'profile.json').read_text())
    if digest(root/'profile.json')!=plan['profile_sha256'] or digest(Path(plan['tool_context']))!=plan['tool_context_sha256']:
        raise ValueError('Native contextual continuation codec inputs changed')
    qwen=source['qwen4'];tokenizer,codec=verified_qwen4_codec(Path(source['model']),tokenizer_sha256=qwen['tokenizer_sha256'],encoder_sha256=qwen['encoder_sha256'])
    encoder=codec.Qwen4ChatEncoder(tokenizer);tools=json.loads(Path(plan['tool_context']).read_text())['expression_tool_definitions']
    options={'enable_thinking':qwen['reasoning_effort']!='off','reasoning_effort':qwen['reasoning_effort']}
    system=phosphor_live_prompt(source['system_prompt']);single,history=source_examples(plan)
    marker,=tokenizer.tokenize_segment('<|audio_pad|>',allow_special=True)
    thinking,=tokenizer.tokenize_segment('<think>',allow_special=True)
    rows=[]
    for split in ('train','validation','holdout'):
        other=alternatives(single[split],history[split]);history_prefixes={};history_names={sample.name for sample in history[split]}
        for sample in single[split]+history[split]:
            targets={}
            for lane in LANES:
                messages=sample.messages(system);visible=tools if lane!='audio-free' else None
                messages[-1]['content']=sample.request if lane=='exact-caller-text' else [{'type':'audio'},{'type':'text','text':''}]
                def encoded(response):
                    return target_tokens(encoder,messages,visible,{'role':'assistant','content':response},options)
                prefix,suffix,labels=encoded(sample.response)
                if prefix.count(marker)!=int(lane!='exact-caller-text'):
                    raise ValueError('Native context changed the final caller audio marker')
                parsed=codec.parse_assistant_response_ids([thinking,*suffix] if options['enable_thinking'] else suffix,tokenizer)
                if (parsed['content'] or '').strip()!=sample.response.strip() or parsed['tool_calls']:
                    raise ValueError(f'Native final target does not round-trip {sample.name}')
                focus=None
                if sample.name in other:
                    op_prefix,op_suffix,op_labels=encoded(other[sample.name])
                    if op_prefix!=prefix:
                        raise ValueError('Opposite affect altered shared native generation prefix')
                    def span_input(response):
                        ids,mask=encoder.render_tokens_and_labels([*messages,{'role':'assistant','content':response}],visible,**options)
                        positions=[i for i in range(len(prefix),len(ids)) if mask[i]!=-100]
                        return torch.tensor([ids]),torch.tensor(positions),torch.tensor([mask[i] for i in positions])
                    focus=reply_contrast_span(span_input(sample.response),span_input(other[sample.name]),tokens=1).start
                if sample.name in history_names:history_prefixes[(sample.name,lane)]=prefix
                targets[lane]={'prefix_tokens':len(prefix),'assistant_tokens':len(labels),'first_contrast_token':focus}
            rows.append({'id':sample.name,'split':split,'targets':targets})
        for pair in paired_histories(history[split]).values():
            for lane in LANES:
                if history_prefixes[pair['expressive'].name,lane]==history_prefixes[pair['neutral'].name,lane]:
                    raise ValueError('Prior user context collapsed to the shared final caller utterance')
    result={'registration_sha256':digest(root/'registration.json'),'profile_sha256':plan['profile_sha256'],
            'cases':len(rows),'native_targets':len(rows)*len(LANES),
            'contrasts':sum(t['first_contrast_token'] is not None for r in rows for t in r['targets'].values()),
            'longest_prefix':max(t['prefix_tokens'] for r in rows for t in r['targets'].values()),'rows':rows}
    write(root/'native-codec-preflight.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--root',type=Path,required=True);run(cli.parse_args().root)
