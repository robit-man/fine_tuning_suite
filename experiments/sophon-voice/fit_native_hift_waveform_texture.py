"""Train the native causal feature correction against actual emitted waveform texture."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import os
import random
import sys

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_hift_context_correction import GEOMETRY, MODEL, collate, read_examples
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.native_hift_context import NativeHiFTContextCorrection, NativeHiFTContextInput
from training_suite.training.sophon_voice.native_packet_phase_loss import packet_phase_vector
from training_suite.training.sophon_voice.native_texture_loss import matched_texture_losses


BANDS = ((25,110),(110,300))
MODEL = {**MODEL,'corrected_channels':80}
STRENGTHS = {'quarter-waveform':.25,'half-waveform':.5,'full-waveform':1.}
SEED = 74517


def register(args):
    for root in (args.features,args.texture,args.source_fit):verify_manifest(root/'evidence.sha256')
    feature_plan=read_pinned(args.features/'registration.json',digest(args.features/'registration.json'))
    feature_fit=read_pinned(args.features/'fit.json',digest(args.features/'fit.json'))
    texture_plan=read_pinned(args.texture/'registration.json',digest(args.texture/'registration.json'))
    texture_targets=read_pinned(args.texture/'targets.json',digest(args.texture/'targets.json'))
    rows=feature_plan['rows'];targets={row['id']:row for row in texture_plan['rows']}
    if (feature_fit['checkpoint_sha256']!=digest(args.features/'context-correction.safetensors')
            or texture_targets['registration_sha256']!=digest(args.texture/'registration.json')
            or set(targets)!={row['id'] for row in rows} or any(row['partition']!='fit' for row in rows)
            or any(row['source_sha256']!=targets[row['id']]['source_sha256'] for row in rows)
            or feature_plan['geometry']!=GEOMETRY):
        raise ValueError('Actual full native source, texture or feature evidence changed')
    grouped=defaultdict(list)
    for row in rows:grouped[row['kind']].append(row)
    order=lambda row:sha256((str(SEED)+row['source_sha256']+row['id']).encode()).hexdigest()
    native=sorted([row for row in rows if row['mode']!='same-voice'],key=order)
    groups=[{'native':row['id'],'directed':[]} for row in native]
    for kind,values in sorted(grouped.items()):
        if kind.startswith('default-'):continue
        for i,row in enumerate(sorted(values,key=order)):
            groups[i%len(groups)]['directed'].append(row['id'])
    random.Random(SEED).shuffle(groups)
    actual=[name for group in groups for name in [*group['directed'],group['native']]]
    if len(actual)!=len(rows) or set(actual)!=set(targets) or any(len(group['directed'])<4 for group in groups):
        raise ValueError('Full-corpus matched source and native rehearsal schedule changed')
    args.out.mkdir(mode=0o700,exist_ok=True)
    plan={**feature_plan,'scope':'Direct original native waveform fit on every admitted fitting source: train the full-band causal correction after unchanged native F0. '
        'Warm start the learned causal context trunk with an exactly zero output head. Match authentic source spectral texture, stable periodicity and measured coherent population phase residual. '
        'Project acoustic gradients against original word/identity/level/speech-band and matched native rehearsal protection. Preserve original PCM clock. '
        'Full actual original/candidate PCM qualification at three predeclared strengths; no protected sources or listening labels used in optimization.',
        'initial_feature_fit':str(args.features),'initial_feature_evidence_sha256':digest(args.features/'evidence.sha256'),
        'initial_feature_checkpoint_sha256':feature_fit['checkpoint_sha256'],'texture':str(args.texture),'texture_evidence_sha256':digest(args.texture/'evidence.sha256'),
        'texture_targets_sha256':digest(args.texture/'targets.json'),'source_fit':str(args.source_fit),'source_fit_evidence_sha256':digest(args.source_fit/'evidence.sha256'),
        'source_model_audit_sha256':digest(args.source_fit/'model-audit.json'),'model':MODEL,'strengths':STRENGTHS,'seed':SEED,
        'learning_rate':.0003,'epochs':1,'groups':groups,'rows':rows}
    write_json(args.out/'registration.json',plan)
    print({'cases':len(rows),'groups':len(groups),'genuine_sources':len(rows)-len(native),'native_rehearsals':len(native),'strengths':STRENGTHS},flush=True)


def speech_spectrum(audio):
    size=512;window=torch.hann_window(size,device=audio.device)
    spectrum=torch.stft(audio.float(),n_fft=size,hop_length=128,window=window,return_complex=True)
    frequencies=torch.arange(spectrum.shape[0],device=audio.device)*24000/size
    return torch.log1p(20.*spectrum[(frequencies>=300)&(frequencies<=4000)].abs())


def feature_metrics(correction, feature_plan):
    correction.eval();examples=read_examples(feature_plan);rows=[]
    with torch.no_grad():
        for item in examples:
            x,target,weight=collate([item],1);weight=weight.cuda()/item['weight'];target=target.cuda()
            predicted=correction(x.cuda())[:,:target.shape[1]]
            rows.append({'id':item['id'],'kind':item['kind'],'mode':item['mode'],
                'baseline_target_mse':float((target.square().mean(1)*weight).sum()),
                'predicted_target_mse':float(((predicted-target).square().mean(1)*weight).sum()),
                'correction_mse':float((predicted.square().mean(1)*weight).sum())})
    return rows


def fit(args):
    from speechbrain.inference.classifiers import EncoderClassifier
    from torch.nn.utils import parametrize

    from fit_opening_codes import reserve_device
    from fit_native_e2_acoustic_retention import identity,waveform_windows
    from fit_native_e2_coherent_phase import direction
    from fit_native_e2_packet_phase_retention import wave_payload
    from fit_native_e2_supervised_flow import SEED as NATIVE_SEED
    from native_hift_replay import DecodeWindow,pcm16_bytes,render_with_excitation
    from native_hift_source import prepare_native_source,render_native_source
    from native_phone_supervision import phone_teacher,posterior,retention_kl
    from prepare_native_e2_gain_targets import level_loss,speech_packet_power
    from training_suite.training.sophon_voice.audit import _verified_sources,verify_speech_assets

    plan=read_pinned(args.out/'registration.json',args.plan_sha256)
    feature_fit=Path(plan['initial_feature_fit']);texture=Path(plan['texture']);source=Path(plan['source_fit'])
    for root,key in ((feature_fit,'initial_feature_evidence_sha256'),(texture,'texture_evidence_sha256'),(source,'source_fit_evidence_sha256')):
        verify_manifest(root/'evidence.sha256')
        if digest(root/'evidence.sha256')!=plan[key]:raise ValueError('Pinned actual waveform supervision changed')
    feature_plan=read_pinned(feature_fit/'registration.json',digest(feature_fit/'registration.json'))
    texture_targets=read_pinned(texture/'targets.json',plan['texture_targets_sha256'])
    texture_rows={row['id']:row for row in texture_targets['rows']}
    registered={row['id']:row for row in read_pinned(texture/'registration.json',texture_targets['registration_sha256'])['rows']}
    model_path=Path((source/'model.path').read_text().strip());audit=read_pinned(source/'model-audit.json',plan['source_model_audit_sha256'])
    if _verified_sources(args.upstream,audit['source_revision'])!=audit['upstream_sources']:raise ValueError('Original native model source changed')
    verify_speech_assets(model_path,audit);reserve_device(args.gpu,args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(model_path),S220_NT='2',E2V2_KVC='1',S220_E2B_ALL='1',E2V2_CFG='0',E2V2_OUT_GAIN='0.5',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0,str(args.upstream));sys.path.insert(0,str(args.upstream/'sophon_expressive'))
    from sophon_expressive.e2_model import load_all
    torch.manual_seed(NATIVE_SEED)
    adapter,decoder,aff,hift,config=load_all('cpu');del adapter,decoder,aff
    if config['soft_g']!=0:raise ValueError('Original hard native speech code path changed')
    hift=hift.cuda().eval().requires_grad_(False)
    for module in hift.modules():
        if parametrize.is_parametrized(module,'weight'):parametrize.remove_parametrizations(module,'weight')
    prepare_native_source(hift);base=hift.conv_pre
    correction=NativeHiFTContextCorrection(**plan['model']).cuda()
    initial=feature_fit/'context-correction.safetensors'
    if digest(initial)!=plan['initial_feature_checkpoint_sha256']:raise ValueError('Learned original context feature trunk changed')
    state=load_file(initial,device='cuda');new=correction.state_dict()
    for key,value in state.items():
        if key.startswith('output.'):continue
        if new[key].shape!=value.shape:raise ValueError('Native context trunk tensor geometry changed')
        new[key]=value
    correction.load_state_dict(new,strict=True)
    module=NativeHiFTContextInput(base,correction,1.).eval()
    manifest=read_pinned(args.speaker_manifest,digest(args.speaker_manifest))
    for name,pin in manifest['files'].items():
        if digest(args.speaker_teacher/name)!=pin:raise ValueError('Original native speaker teacher changed')
    speaker=EncoderClassifier.from_hparams(source=str(args.speaker_teacher),savedir=str(args.out/'speaker'),
        overrides={'pretrained_path':str(args.speaker_teacher)},run_opts={'device':'cuda'}).eval().requires_grad_(False)
    phones=phone_teacher(args.phones,read_pinned(args.phones,digest(args.phones))).cuda().eval().requires_grad_(False)
    parameters=list(correction.parameters());optimizer=torch.optim.AdamW(parameters,lr=plan['learning_rate'],weight_decay=.0001,foreach=False)
    state_path=args.out/'optimizer.pt';completed=0;history=[]
    if state_path.exists():
        saved=torch.load(state_path,map_location='cpu',weights_only=True)
        if saved['plan_sha256']!=args.plan_sha256:raise ValueError('Native waveform optimizer resume would change fitting plan')
        correction.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(saved['optimizer'])
        completed=saved['completed'];history=saved['history']

    def prepare(row,target):
        original=row['approved_pcm'];mel_path=Path(row['mel_file']);target_path=Path(target['feature_file'])
        if (digest(mel_path)!=row['mel_sha256'] or digest(Path(original['file']))!=original['sha256']
                or digest(target_path)!=target['feature_sha256'] or target['approved_sha256']!=original['sha256']):
            raise ValueError('Pinned actual source waveform or texture target changed')
        data=load_file(str(mel_path),device='cuda');mel=data['approved'].float();targets=load_file(str(target_path),device='cuda')
        hift.conv_pre=base;windows=waveform_windows(hift,mel.shape[-1],mel.device);excitation={}
        def observe(window,signal):excitation[(window.start,window.stop,window.final)]=signal.detach()
        with torch.no_grad():
            audio=render_native_source(hift,mel,windows,pitch_reference=mel,observe_excitation=observe)
            if pcm16_bytes(audio)!=wave_payload(Path(original['file'])):raise ValueError('Actual original native waveform changed')
            fixed=[[DecodeWindow(w.start,w.stop,excitation[(w.start,w.stop,w.final)],w.final,w.slices) for w in batch] for batch in windows]
            if not torch.equal(render_with_excitation(hift,mel,fixed),audio):raise ValueError('Fixed original native excitation replay changed waveform')
            base_embedding=identity(speaker,audio);base_phones=posterior(phones,audio);base_power=speech_packet_power(audio);base_spectrum=speech_spectrum(audio)
        desired=targets['original_phase'].clone()
        for index in range(len(BANDS)):
            group=texture_targets['groups'][row['kind']]['coherent_phase'].get(str(index))
            if group:desired[index]-=torch.tensor(group['mean_residual'],device=mel.device)
        return {'mel':mel,'windows':fixed,'targets':targets,'desired_phase':desired,'original':audio,'identity':base_embedding,
            'phones':base_phones,'power':base_power,'spectrum':base_spectrum,'reference_delta':.25*(data['source-concordant-300'][:,:7].float()-mel[:,:7])}

    def gradient(row,item):
        hift.conv_pre=module
        audio=render_with_excitation(hift,item['mel'],item['windows'],recompute=True)
        targets=item['targets'];phase_terms=[]
        for index,band in enumerate(BANDS):
            if targets['phase_mask'][index]:
                actual=packet_phase_vector(audio,band)
                if actual is None:raise ValueError('Native waveform lost original phase measurement clock')
                phase_terms.append(F.smooth_l1_loss(actual,item['desired_phase'][index]))
        phase=torch.stack(phase_terms).mean() if phase_terms else audio.sum()*0.
        texture_loss,harmonic=matched_texture_losses(audio,targets['original_pitch'],targets['reference_texture'],targets['reference_periodicity'],targets['texture_mask'],targets['voiced_mask'])
        embedding=checkpoint(identity,speaker,audio,use_reentrant=False)
        phone=checkpoint(posterior,phones,audio,use_reentrant=False)
        paired=embedding@item['identity'];phone_loss=retention_kl(phone,item['phones']);level=level_loss(audio,item['power'])
        speech=F.l1_loss(speech_spectrum(audio),item['spectrum'])
        delta=correction(item['mel']);anchor=F.mse_loss(delta[:,:7],item['reference_delta'])
        guard=2.*level+3.*(1.-paired)+.125*phone_loss+.5*speech+.01*delta.square().mean()
        primary=phase+4.*texture_loss+4.*harmonic+.1*anchor
        directed=row['mode']=='same-voice'
        if not directed:guard=guard+phase+4.*texture_loss+4.*harmonic+4.*F.l1_loss(audio,item['original'])
        result,dot=direction(primary,guard,parameters,directed)
        if not torch.isfinite(result).all():raise ValueError('Nonfinite learned native waveform gradient')
        return result,{'id':row['id'],'phase':float(phase.detach()),'texture':float(texture_loss.detach()),'harmonic':float(harmonic.detach()),
            'guard':float(guard.detach()),'identity':float(paired.detach()),'guard_dot':dot,'gradient_norm':float(result.norm())}

    for index,group in enumerate(plan['groups'],1):
        if index<=completed:continue
        sources=defaultdict(list);records=[];native_gradient=None
        for name in [*group['directed'],group['native']]:
            row=registered[name];item=prepare(row,texture_rows[name])
            if index==completed+1 and not records:
                if completed==0:
                    hift.conv_pre=module
                    with torch.no_grad():
                        if not torch.equal(render_with_excitation(hift,item['mel'],item['windows']),item['original']):
                            raise ValueError('Zero native waveform correction changed original approved PCM')
                write_json(args.out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'original_pcm_exact':True,'completed_groups':completed})
            result,record=gradient(row,item);records.append(record)
            if name==group['native']:native_gradient=result
            else:sources[row['kind']].append(result)
            del item
        source_direction=torch.stack([torch.stack(values).mean(0) for values in sources.values()]).mean(0)
        dot=source_direction@native_gradient
        if dot<0:source_direction=source_direction-dot/native_gradient.square().sum().clamp_min(1e-12)*native_gradient
        combined=.5*(source_direction+native_gradient)
        optimizer.zero_grad(set_to_none=True);offset=0
        for parameter in parameters:
            size=parameter.numel();parameter.grad=combined[offset:offset+size].reshape_as(parameter).clone();offset+=size
        norm=float(torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True))
        if index==1 and not norm>0:raise ValueError('Actual native texture and phase objectives produced no gradient')
        optimizer.step()
        history.append({'group':index,'gradient_norm':norm,'rehearsal_dot':float(dot),'rows':records})
        temporary=state_path.with_suffix('.tmp')
        torch.save({'plan_sha256':args.plan_sha256,'model':correction.state_dict(),'optimizer':optimizer.state_dict(),'completed':index,'history':history},temporary)
        temporary.replace(state_path)
        print(f'group {index}/{len(plan["groups"])} phase={sum(r["phase"] for r in records)/len(records):.6f} texture={sum(r["texture"] for r in records)/len(records):.6f} harmonic={sum(r["harmonic"] for r in records)/len(records):.6f}',flush=True)
    rows=feature_metrics(correction,feature_plan)
    checkpoint_path=args.out/'context-correction.safetensors'
    save_file({key:value.detach().cpu().contiguous() for key,value in correction.state_dict().items()},str(checkpoint_path))
    write_json(args.out/'fit.json',{'scope':plan['scope'],'registration_sha256':args.plan_sha256,'checkpoint_sha256':digest(checkpoint_path),
        'training_cases':len(plan['rows']),'optimizer_updates':len(history),'model':plan['model'],'strengths':plan['strengths'],'geometry':plan['geometry'],
        'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2,'history':history,'rows':rows})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','fit'))
    for name in ('features','texture','source-fit','out','upstream','speaker-teacher','speaker-manifest','phones'):
        cli.add_argument('--'+name,type=Path,required=name=='out')
    cli.add_argument('--plan-sha256');cli.add_argument('--gpu');cli.add_argument('--memory-mib',type=int)
    args=cli.parse_args();(register if args.mode=='register' else fit)(args)
