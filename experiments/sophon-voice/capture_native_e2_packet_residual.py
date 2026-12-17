"""Capture the original native E2 mels of every admitted same-voice fitting source."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import os
import sys

import torch
from safetensors.torch import load_file, save_file

from audit_opening_breath import digest, read_pinned, write_json
from fit_opening_codes import reserve_device
from render_native_e2_supervised_flow import PROMPT_CODES, SEED
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets


def load(path):
    return read_pinned(path, digest(path))


def register(dataset, previous, out):
    manifest = load(dataset / 'summary.json')
    baseline = load(previous / 'base/summary.json')
    control = next(row for row in baseline['rows'] if row['mode']=='same-voice')
    rows = [row for row in manifest['rows'] if row['partition']=='fit']
    if not rows or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Missing or duplicated native fitting sources')
    out.mkdir(exist_ok=True)
    write_json(out/'registration.json', {
        'scope':'Original native causal two-step E2 generated mels against all 772 already admitted measured fitting source mels. Existing held baseline replays solely verify the graph; held sources do not fit the phase residual.',
        'dataset_sha256':digest(dataset/'summary.json'),
        'control_summary_sha256':digest(previous/'base/summary.json'),
        'control':control,'rows':rows,
    })


def capture(args):
    registration = load(args.root/'registration.json')
    contract = load(args.audit)
    if _verified_sources(args.upstream, contract['source_revision']) != contract['upstream_sources']:
        raise ValueError('Original native E2 source changed')
    verify_speech_assets(args.model, contract)
    reserve_device(args.gpu, args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model), S220_NT='2', E2V2_CFG='0',
                      E2V2_KVC='1', S220_E2B_ALL='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    torch.manual_seed(SEED)
    sys.path.insert(0,str(args.upstream))
    sys.path.insert(0,str(args.upstream/'sophon_expressive'))
    import engine220 as engine
    from sophon_expressive.e2_model import load_all
    adapter,decoder,aff,hift,config = load_all('cuda')
    if config['soft_g'] != 0:
        raise ValueError('Original hard speech-code inference required')
    decoder.inference_cfg_rate = 0.
    # Keep the same native loading/seed order. The waveform generator is unused
    # in the feature-only diagnostic.
    del hift
    voice=load_file(args.model/'voices/chelsie.safetensors',device='cuda')
    core = SimpleNamespace(m2=adapter,dec=decoder,aff=aff,pool=[],
        prompts={lang:(voice[f'prompt_mu.{lang}'],voice[f'prompt_mel.{lang}']) for lang in ('en','zh','ja')},
        spk={lang:voice[f'spk.{lang}'].float() for lang in ('en','zh','ja')})
    if not hasattr(engine._ES.Stream,'gen0'):
        engine._ES.Stream.gen0=engine._ES.Stream.gen
    engine.EN.E2Batch.BK=(1,2,4,8,16)
    core.eb=engine.EN.E2Batch(core)
    out=args.out
    out.mkdir(mode=0o700)
    (out/'features').mkdir()
    prompts={}

    def render(row):
        target,ref=Path(row['target_file']),Path(row['prompt']['file'])
        if digest(target)!=row['target_sha256'] or digest(ref)!=row['prompt']['sha256']:
            raise ValueError('Registered fitting source mel, codes or speaker prompt changed')
        pin=row['prompt']['sha256']
        if pin not in prompts:
            data=load_file(ref,device='cuda')
            count=min(data['codes'].shape[-1],PROMPT_CODES)
            pm=adapter.pla(adapter.emb(data['codes'][...,:count].long())).repeat_interleave(2,dim=1).transpose(1,2).float().contiguous()
            prompts[pin]=((pm,data['mel'][...,:count*2].float().contiguous()),data['embedding'].float())
        core.prompts['en'],core.spk['en']=prompts[pin]
        data=load_file(target,device='cuda')
        condition=adapter.pla(adapter.emb(data['codes'].long())).repeat_interleave(2,dim=1).transpose(1,2).float()
        native=engine.Render(core,'en')
        native.pend=condition
        native.u=1
        parts=[]
        while (block:=native.take(True,1)) is not None:
            features,final=block
            mel,=engine.e2b_all(core.eb,[(native.v2,features)])
            native.after_mel(mel,final)
            parts.append(mel[0].detach().float().cpu())
        mel=torch.cat(parts,dim=-1)
        if mel.shape != data['mel'].reshape(80,-1).shape or not torch.isfinite(mel).all():
            raise ValueError('Original native mel clock or shape changed')
        return mel

    control=registration['control']
    actual=render(control)
    path=Path(control['mel_file'])
    if digest(path)!=control['mel_sha256'] or not torch.equal(actual,load_file(path)['mel']):
        raise ValueError('Feature-only graph failed exact original native E2 control')
    write_json(out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'exact_control':control['id'],'memory_mib':args.memory_mib})
    rows=[]
    for row in registration['rows']:
        mel=render(row)
        path=out/'features'/f'{row["id"]}.safetensors'
        save_file({'mel':mel.contiguous()},str(path))
        rows.append({**row,'mel_file':str(path),'mel_sha256':digest(path),'frames':mel.shape[-1]})
        print(f'render {len(rows)}/{len(registration["rows"])} {row["kind"]} {row["id"]}',flush=True)
    write_json(out/'summary.json',{'scope':'Actual original native causal E2 mel features only, no generated PCM or voice-quality claim.',
        'registration_sha256':digest(args.root/'registration.json'),'exact_control':control['id'],'rows':rows})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('register','capture'))
    for name in ('dataset','previous','root','out','audit','model','upstream'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--gpu')
    cli.add_argument('--memory-mib',type=int)
    args=cli.parse_args()
    if args.mode=='register':
        register(args.dataset,args.previous,args.out)
    else:
        with torch.inference_mode():
            capture(args)
