"""Train shared graded Talker condition vectors from verified provider-native code targets."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from random import Random
import os

import torch
from torch import nn
from safetensors.torch import load_file, save_file

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_native_delivery import DeliveryConditions, decode, objective, prepare_lexical_anchor, lexical_replay_loss, projected_frames, retention_loss
from training_suite.training.sophon_voice.affect_strength import apply_strength


STRENGTH = {'low':.5,'medium':1.,'high':1.5,'extreme':1.5}


def load(path):
    return read_pinned(path, digest(path))


def register(committed, inverse, out):
    projection = load(committed/'capture/summary.json')
    decision = load(committed/'control-decision.json')
    original = load(inverse/'capture/summary.json')
    representations = {row['id']:row for row in projection['rows'] if row['group']=='inverse'}
    guards = {row['id'].removesuffix('-teacher'):row for row in decision['rows'] if row['group']=='inverse-teacher' and row['arm']=='committed-zero'}
    rows, rejected = [], []
    for case in original['rows']:
        if case['partition'] != 'fit':
            raise ValueError('Only fitting scripts can enter shared cue training')
        ref = representations[case['id']]
        gate = guards[case['id']]
        if case['strength'] not in STRENGTH or case['style']=='neutral':
            rejected.append({'id':case['id'],'reason':'Neutral is held at exact zero, or no supported continuous grade'})
            continue
        if not gate['passed'] or not gate['exact'] or ref['exact_codes'] != ref['target_codes']:
            rejected.append({'id':case['id'],'reason':'Actual committed-code teacher failed independent words, code fidelity, peak or identity'})
            continue
        take = case['takes']['code-residual-fit']
        rows.append({**case,'strength_value':STRENGTH[case['strength']],
                     'fitted_frames':take['frame_file'],'fitted_sha256':take['frame_sha256'],
                     'committed_pcm':ref['takes']['committed-zero']['file'],'committed_pcm_sha256':ref['takes']['committed-zero']['sha256']})
    rehearsal = [row for row in projection['rows'] if row['group']=='stock' and row['partition']=='fit']
    if not rows or not rehearsal:
        raise ValueError('Require independently admitted provider code targets and unrelated fitting native rehearsal')
    write_json(out/'registration.json',{'scope':'Fit only shared graded condition weights across actual independently qualified fitting provider-native speech-code targets. Exclude all internal and separate families and preserve neutral exact zero. Original Talker, hard speech codec and E2/HiFT frozen.',
               'projection_sha256':digest(committed/'control-decision.json'),'inverse_sha256':digest(inverse/'capture/summary.json'),
               'styles':sorted({row['style'] for row in rows}),'rows':rows,'rejected':rejected,'rehearsal':rehearsal})


def fit(args):
    registration = load(args.root/'registration.json')
    first = registration['rows'][0]
    identity = load(Path(first['native_source']).parent/'source.json')
    engine, core = load_audited_engine(args, identity)
    model, spec, adapter = core.m.eval().requires_grad_(False), engine.S, core.m2.eval().requires_grad_(False)
    styles = registration['styles']
    controls = DeliveryConditions(model,len(styles),graded=True)
    optimizer = torch.optim.AdamW(controls.parameters(),lr=.003,foreach=False)
    args.out.mkdir(mode=0o700)
    examples = []
    for row in registration['rows']:
        fitted, source, feature = (Path(row[key]) for key in ('fitted_frames','native_latent_file','target_features'))
        if (digest(fitted)!=row['fitted_sha256'] or digest(source)!=row['native_latent_sha256']
                or digest(feature)!=row['target_features_sha256'] or digest(Path(row['committed_pcm']))!=row['committed_pcm_sha256']):
            raise ValueError('Qualified provider code target changed')
        native = load_file(source,device='cuda')
        if 'text_condition' in native:
            raise ValueError('Delivery supervision requires the original neutral compiled text memory')
        tensors = (load_file(fitted,device='cuda')['frames'].float(),native['text_memory'],load_file(feature,device='cuda')['speech_token'].flatten().long(),row['text_alignment'])
        examples.append((row,tensors))
    # Rehearsal uses actual unrelated fitting families. No calibration or held data
    # is read by the optimizer. Native code anchors protect lexical content and timing.
    rehearsal = []
    for row in registration['rehearsal']:
        path = Path(row['frames'])
        if digest(path)!=row['frames_sha256']:
            raise ValueError('Changed fitting-only native rehearsal frames')
        stock = load(path.with_suffix('.json'))
        tensor = load_file(path,device='cuda')
        if 'text_condition' in tensor or 'text_memory' not in tensor:
            continue
        frames, memory = tensor['frames'].float(),tensor['text_memory']
        clock = stock['text_alignment']
        with torch.no_grad():
            neutral,_ = decode(model,spec,frames,memory,clock,clock['pre_step_cursors'],None)
            anchor=prepare_lexical_anchor(model,spec,adapter,frames,neutral,{'code_count':stock['replay_samples']//960,'opening_code_count':0})
        rehearsal.append((row,frames,memory,clock,neutral,anchor))
    if not rehearsal:
        raise ValueError('No neutral fitting rehearsal anchor available')
    write_json(args.out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'memory_mib':args.memory_mib,'examples':len(examples),'rehearsal':len(rehearsal)})
    counts=Counter(row['style'] for row,_ in examples)
    history=[]
    total=8*len(examples)
    for epoch in range(1,9):
        order=list(range(len(examples)))
        Random(20261217+epoch).shuffle(order)
        for item in order:
            row,example=examples[item]
            direction=styles.index(row['style'])
            amount=row['strength_value']
            condition=apply_strength(controls(model)[direction],amount,controls.curvature[direction])
            optimizer.zero_grad()
            delivery,terms=objective(model,spec,adapter,example,condition,training=True)
            # Deterministically rotate unrelated fitting families for cross-text
            # lexical and terminal retention without hardcoding a requested phrase.
            choices=[x for x in rehearsal if x[0]['family']!=row['family']]
            if not choices:
                raise ValueError('No unrelated fitting rehearsal family')
            _,frames,memory,clock,neutral,anchor=choices[len(history)%len(choices)]
            decoded,_=decode(model,spec,frames,memory,clock,clock['pre_step_cursors'],condition)
            retain,_=retention_loss(model,neutral,decoded)
            replay,_=lexical_replay_loss(adapter,projected_frames(model,spec,decoded,training=True),anchor)
            loss=(delivery+.25*retain+.2*replay+.02*condition.square().mean())/counts[row['style']]
            loss.backward()
            grad=nn.utils.clip_grad_norm_(controls.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            history.append({'epoch':epoch,'id':row['id'],'style':row['style'],'grade':amount,'loss':float(loss.detach()),'gradient':float(grad),
                            'code_exact':int(terms['code_exact']),'code_total':int(terms['code_total']),
                            'native_rehearsal_loss':float(retain.detach()),'lexical_rehearsal_loss':float(replay.detach())})
            print(f'update {len(history)}/{total} {row["style"]} grade {amount} code {history[-1]["code_exact"]}/{history[-1]["code_total"]} loss {history[-1]["loss"]:.5f}',flush=True)
        if epoch in (4,8):
            checkpoint=args.out/f'epoch-{epoch}.safetensors'
            save_file({'global_condition':controls(model).detach().cpu().contiguous(),'strength_curvature':controls.curvature.detach().cpu().contiguous()},str(checkpoint))
    write_json(args.out/'summary.json',{'scope':'Shared graded cue condition weights, frozen original Talker and codec. Fitting-only actual provider targets, unrelated stock rehearsal, fixed 4 and 8 epoch candidate checkpoints. No internal teacher entered fitting or epoch selection. Actual autoregressive speech qualification required.',
               'registration_sha256':digest(args.root/'registration.json'),'styles':styles,'updates':history,
               'checkpoints':[{'epoch':i,'file':f'epoch-{i}.safetensors','sha256':digest(args.out/f'epoch-{i}.safetensors')} for i in (4,8)],
               'peak_mib':torch.cuda.max_memory_reserved()/1024**2})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('register','fit'))
    cli.add_argument('--out',type=Path,required=True)
    for name in ('root','committed','inverse','model','audit','upstream'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--gpu')
    cli.add_argument('--memory-mib',type=int)
    args=cli.parse_args()
    if args.mode=='register':register(args.committed,args.inverse,args.out)
    else:fit(args)
