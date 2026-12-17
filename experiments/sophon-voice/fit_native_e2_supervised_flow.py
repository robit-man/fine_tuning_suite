"""Supervise the original E2 conditional velocity with measured waveform log-mels."""

from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from random import Random
import sys

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from audit_opening_breath import digest, read_pinned, write_json
from fit_opening_codes import reserve_device
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets


SEED = 20261217
CHUNK = 16
LEFT = 12
SEGMENT = 128
RANK = 8
EPOCHS = 2


class LowRankLinear(nn.Module):
    def __init__(self, original, rank):
        super().__init__()
        self.original = original.requires_grad_(False)
        self.down = nn.Linear(original.in_features, rank, bias=False, device=original.weight.device)
        self.up = nn.Linear(rank, original.out_features, bias=False, device=original.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, value):
        return self.original(value) + self.up(self.down(value))


def adapter_paths(estimator):
    paths = ['proj_out']
    for index in range(len(estimator.transformer_blocks)-4, len(estimator.transformer_blocks)):
        prefix = f'transformer_blocks.{index}.'
        paths.extend(prefix + suffix for suffix in ('attn.to_q','attn.to_v','attn.to_out.0','ff.ff.0.0','ff.ff.2'))
    return paths


def replace_linear(estimator, path, value):
    parent, name = path.rsplit('.',1) if '.' in path else ('',path)
    setattr(estimator.get_submodule(parent) if parent else estimator,name,value)


def install(estimator):
    adapters = {}
    for path in adapter_paths(estimator):
        layer = estimator.get_submodule(path)
        if not isinstance(layer,nn.Linear):
            raise ValueError(f'Native E2 projection layout changed: {path}')
        patch = LowRankLinear(layer,RANK)
        replace_linear(estimator,path,patch)
        adapters[path] = patch
    return adapters


def merge(estimator, checkpoint):
    """Apply a fixed qualified low-rank update to native inference weights."""
    factors=load_file(checkpoint,device='cuda')
    for path in adapter_paths(estimator):
        layer=estimator.get_submodule(path)
        update=factors[path+'.up'] @ factors[path+'.down']
        if update.shape!=layer.weight.shape:
            raise ValueError('Native flow adapter weight geometry changed')
        with torch.no_grad():
            layer.weight.add_(update.to(layer.weight))


def native_velocity(estimator, signal, mu, prompt, speaker, time, prefix):
    """The released streaming E2 attention geometry, including prompt and history."""
    length=signal.shape[-1]
    position=torch.arange(length,device=signal.device)
    chunk=torch.where(position<prefix,-1,(position-prefix)//CHUNK)
    visible=(chunk[None,:]<=chunk[:,None]) & (chunk[None,:]>=chunk[:,None]-LEFT)
    visible[:,:prefix]=True
    time_embed=estimator.time_embed(time.repeat(signal.shape[0]))
    state=estimator.input_embed(signal.transpose(1,2),prompt.transpose(1,2),mu.transpose(1,2),speaker)
    rope=estimator.rotary_embed.forward_from_seq_len(state.shape[1]);initial=state
    for block in estimator.transformer_blocks:
        state=block(state,time_embed,mask=visible[None,None].bool(),rope=rope)
    if estimator.long_skip_connection is not None:
        state=estimator.long_skip_connection(torch.cat((state,initial),dim=-1))
    return estimator.proj_out(estimator.norm_out(state,time_embed)).transpose(1,2)


def load_original(args):
    audit=read_pinned(args.audit,digest(args.audit))
    if _verified_sources(args.upstream,audit['source_revision'])!=audit['upstream_sources']:
        raise ValueError('Original E2 source differs from audited model')
    verify_speech_assets(args.model,audit)
    reserve_device(args.gpu,args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',E2V2_CFG='0')
    torch.manual_seed(SEED)
    sys.path.insert(0,str(args.upstream))
    sys.path.insert(0,str(args.upstream/'sophon_expressive'))
    from sophon_expressive.e2_model import load_all
    adapter,decoder,speaker,hift,config=load_all('cuda')
    if config['soft_g']!=0:
        raise ValueError('Expected the released hard speech-code pathway')
    for model in (adapter,decoder,speaker,hift):
        model.eval().requires_grad_(False)
    return adapter,decoder,speaker,hift,audit


@torch.no_grad()
def encode_rows(dataset, adapter, speaker):
    prompts={};encoded=[]
    for row in dataset['rows']:
        target=Path(row['target_file']);reference=Path(row['prompt']['file'])
        if digest(target)!=row['target_sha256'] or digest(reference)!=row['prompt']['sha256']:
            raise ValueError('Measured audio flow target or prompt changed')
        n=load_file(target,device='cuda')
        pin=row['prompt']['sha256']
        if pin not in prompts:
            prompt=load_file(reference,device='cuda')
            pm=adapter.pla(adapter.emb(prompt['codes'].long())).repeat_interleave(2,dim=1).transpose(1,2).float()
            identity=speaker(prompt['embedding'].float())
            prompts[pin]=(pm.cpu(),prompt['mel'].float().cpu(),identity.cpu())
        mu=adapter.pla(adapter.emb(n['codes'].long())).repeat_interleave(2,dim=1).transpose(1,2).float()
        gold=n['mel'].float()
        if mu.shape!=gold.shape:
            raise ValueError('Measured E2 mel and native speech code clock disagree')
        encoded.append((row,mu.cpu(),gold.cpu(),prompts[pin]))
    return encoded


def loss_window(criterion, example, start, time, generator, sigma):
    row,mu,gold,prompt=example
    p_mu,p_gold,spk=(x.cuda() for x in prompt)
    lower=max(0,start-LEFT*CHUNK);end=min(gold.shape[-1],start+SEGMENT)
    prefix=p_gold.shape[-1]
    x1=torch.cat((p_gold,gold[...,lower:end].cuda()),dim=-1)
    enc=torch.cat((p_mu,mu[...,lower:end].cuda()),dim=-1)
    cond=torch.zeros_like(x1);cond[...,:prefix]=p_gold
    noise=torch.randn(x1.shape,generator=generator,device='cuda',dtype=x1.dtype)
    signal=(1-(1-sigma)*time)*noise+time*x1
    target=x1-(1-sigma)*noise
    with torch.autocast('cuda',dtype=torch.bfloat16):
        velocity=native_velocity(criterion,signal,enc,cond,spk,time.reshape(1),prefix)
    offset=prefix+start-lower
    return F.mse_loss(velocity[...,offset:].float(),target[...,offset:].float())


@torch.no_grad()
def validate(estimator, examples, sigma):
    losses=defaultdict(list)
    for row,mu,gold,prompt in examples:
        key=int(sha256(row['id'].encode()).hexdigest()[:12],16)
        windows=list(range(0,gold.shape[-1],SEGMENT))
        start=windows[key%len(windows)]
        gen=torch.Generator(device='cuda').manual_seed(SEED+key%1000000)
        time=torch.tensor(0. if key%2 else 1-math.cos(math.pi/4),device='cuda')
        value=loss_window(estimator,(row,mu,gold,prompt),start,time,gen,sigma)
        losses[row['kind']].append(float(value))
    return {kind:{'examples':len(values),'mean_velocity_mse':sum(values)/len(values)} for kind,values in losses.items()}


def fit(args):
    data=read_pinned(args.dataset/'summary.json',digest(args.dataset/'summary.json'))
    adapter,decoder,speaker,hift,audit=load_original(args)
    del hift;torch.cuda.empty_cache()
    examples=encode_rows(data,adapter,speaker)
    del adapter,speaker;torch.cuda.empty_cache()
    train=[item for item in examples if item[0]['partition']=='fit']
    internal=[item for item in examples if item[0]['partition']=='internal-calibration']
    if len(train)+len(internal)!=len(examples) or not train or not internal:
        raise ValueError('Training and internal calibration partitions must remain distinct')
    estimator=decoder.estimator
    adapters=install(estimator)
    parameters=[p for unit in adapters.values() for p in (unit.down.weight,unit.up.weight)]
    optimizer=torch.optim.AdamW(parameters,lr=0.00015,weight_decay=0.0001,foreach=False)
    sigma=float(decoder.sigma_min)
    windows=[(index,start) for index,item in enumerate(train) for start in range(0,item[2].shape[-1],SEGMENT)]
    contract={'scope':'Direct supervised native E2 conditional velocity on actual clean 24k measured mel, independent same-speaker prompt, released speech codes, original causal attention. Fit all registered human/provider fitting chunks with last four DiT block attention/FF and output low-rank weights. Internal speakers/subjects excluded from optimizer.',
              'dataset_sha256':digest(args.dataset/'summary.json'),'audit_sha256':digest(args.audit),'rank':RANK,'epochs':EPOCHS,
              'layers':list(adapters),'train_cases':len(train),'validation_cases':len(internal),'windows_per_epoch':len(windows),
              'segment_mel_frames':SEGMENT,'sigma_min':sigma,'seed':SEED}
    args.out.mkdir(mode=0o700,exist_ok=args.resume)
    state_path=args.out/'resume.pt'
    progress=0;history=[];baseline=None;calibration=[]
    if args.resume:
        if read_pinned(args.out/'contract.json',digest(args.out/'contract.json'))!=contract:
            raise ValueError('Resume changes the actual flow fitting contract')
        state=torch.load(state_path,map_location='cuda',weights_only=True)
        for name,patch in adapters.items():patch.load_state_dict(state['weights'][name],strict=False)
        optimizer.load_state_dict(state['optimizer']);progress=state['progress'];history=state['history'];baseline=state['baseline'];calibration=state['calibration']
    else:
        write_json(args.out/'contract.json',contract)
    write_json(args.out/'ready.json',{'pid':os.getpid(),'gpu':args.gpu,'memory_mib':args.memory_mib,'updates':len(windows)*EPOCHS}) if not (args.out/'ready.json').exists() else None
    def weights():
        return {name:{'down.weight':patch.down.weight.detach().cpu(),'up.weight':patch.up.weight.detach().cpu()} for name,patch in adapters.items()}
    def save_resume():
        tmp=args.out/'resume.tmp'
        torch.save({'weights':weights(),'optimizer':optimizer.state_dict(),'progress':progress,'history':history,
                    'baseline':baseline,'calibration':calibration},tmp);tmp.replace(state_path)
    if baseline is None:
        print('validation baseline start',flush=True)
        baseline=validate(estimator,internal,sigma)
        print('validation baseline '+json.dumps(baseline),flush=True)
        save_resume()
    for epoch in range(1,EPOCHS+1):
        order=windows.copy();Random(SEED+epoch).shuffle(order)
        for slot,(index,start) in enumerate(order):
            planned=(epoch-1)*len(windows)+slot
            if planned<progress:continue
            row=train[index][0]
            gen=torch.Generator(device='cuda').manual_seed(SEED+1000+planned)
            time=(torch.tensor(0. if planned%4==0 else 1-math.cos(math.pi/4),device='cuda') if planned%2==0
                  else torch.rand((),generator=gen,device='cuda'))
            optimizer.zero_grad(set_to_none=True)
            physical=loss_window(estimator,train[index],start,time,gen,sigma)
            regularizer=sum(unit.up.weight.square().mean() for unit in adapters.values())*0.002
            loss=physical+regularizer
            loss.backward()
            norm=nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            optimizer.step();progress=planned+1
            history.append({'update':progress,'epoch':epoch,'id':row['id'],'chunk_start':start,'time':float(time),
                            'velocity_mse':float(physical.detach()),'grad_norm':float(norm)})
            print(f'update {progress}/{len(windows)*EPOCHS} epoch {epoch} {row["kind"]} velocity MSE {float(physical.detach()):.5f}',flush=True)
            if progress%100==0:save_resume()
        path=args.out/f'epoch-{epoch}.safetensors'
        if not path.exists():
            save_file({key+'.'+factor:weight.contiguous() for key,value in weights().items() for factor,weight in
                       (('down',value['down.weight']),('up',value['up.weight']))},str(path))
        if not any(row['epoch']==epoch for row in calibration):
            print(f'validation epoch {epoch} start',flush=True)
            score=validate(estimator,internal,sigma)
            calibration.append({'epoch':epoch,'scores':score});print('validation '+json.dumps(calibration[-1]),flush=True)
        save_resume()
    write_json(args.out/'summary.json',{'scope':contract['scope'],'contract_sha256':digest(args.out/'contract.json'),
               'baseline':baseline,'calibration':calibration,'updates':history,
               'checkpoints':[{'epoch':e,'file':f'epoch-{e}.safetensors','sha256':digest(args.out/f'epoch-{e}.safetensors')} for e in range(1,EPOCHS+1)],
               'peak_mib':torch.cuda.max_memory_reserved()/1024**2})


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('dataset','model','audit','upstream','out'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--gpu',required=True);parser.add_argument('--memory-mib',required=True,type=int);parser.add_argument('--resume',action='store_true')
    fit(parser.parse_args())
