"""Freeze and render native context correction on the complete independent panel."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import os
import sys

from audit_opening_breath import digest, read_pinned, words, write_json
from qualify_approved_e2_packet_phase import APPROVED, load
from score_e2_word_progress import verify_manifest


def register(args):
    prior=args.previous;root=args.root
    for evidence in ('qualification-evidence.sha256','render-evidence.sha256','decision-evidence.sha256'):verify_manifest(prior/evidence)
    previous=load(prior/'qualification-contract.json');registration=read_pinned(prior/'registration.json',previous['evaluation_registration_sha256'])
    training=load(args.roster)['rows'];held=[row for row in registration['rows'] if row['partition']=='internal-calibration']
    if any(row['partition']!='fit' for row in training):raise ValueError('Protected source entered prospective native context fitting roster')
    for field in ('id','family','text','source_sha256'):
        def identity(row):return tuple(words(row[field])) if field=='text' else row.get(field)
        if ({identity(row) for row in training}-{None}) & ({identity(row) for row in held}-{None}):
            raise ValueError(f'Prospective native context training shares protected held {field}')
    root.mkdir(mode=0o700,exist_ok=True)
    for filename in ('registration.json','base/summary.json',f'{APPROVED}/summary.json','score-words.py','foundation-contract.json'):
        dest=root/filename;dest.parent.mkdir(exist_ok=True);dest.write_bytes((prior/filename).read_bytes())
    write_json(root/'prospective-contract.json',{'scope':'Original frozen 249 independent internal calibration and31 explicitly labeled historical fitting diagnostics. '
        'Select candidate solely by complete prospective fitting waveform gates. Original stock and approved production PCM and native E2 features exact archived controls. '
        'Both strict stock-relative and direct approved-relative independent metrics required.',
        'arm':args.arm,'previous':str(prior),'previous_evidence_sha256':digest(prior/'qualification-evidence.sha256'),
        'evaluation_registration_sha256':digest(root/'registration.json'),'source_roster':str(args.roster),'source_roster_sha256':digest(args.roster),
        'fit':str(args.fit),'qualification':str(args.qualification),'texture_required':args.texture_required,
        'training_cases':len(training),'held_cases':len(held),'historical_diagnostics':len(registration['rows'])-len(held)})
    print({'held':len(held),'historical_diagnostics':len(registration['rows'])-len(held),'original_pcm_controls':2*len(registration['rows']),'fitting_sources':len(training)},flush=True)


def bind(args):
    root=args.root;plan=load(root/'prospective-contract.json');fit=Path(plan['fit']);qualified=Path(plan['qualification'])
    prior=Path(plan['previous']);verify_manifest(prior/'qualification-evidence.sha256')
    verify_manifest(fit/'evidence.sha256');verify_manifest(qualified/'evidence.sha256')
    if digest(prior/'qualification-evidence.sha256')!=plan['previous_evidence_sha256']:
        raise ValueError('Original frozen panel evidence changed')
    roster=read_pinned(Path(plan['source_roster']),plan['source_roster_sha256'])
    fit_plan=load(fit/'registration.json');fit_result=load(fit/'fit.json');decision=load(qualified/'decision.json')
    qualification=load(qualified/'registration.json')
    if (fit_plan['rows']!=roster['rows'] or fit_result['registration_sha256']!=digest(fit/'registration.json')
            or qualification['fit_registration_sha256']!=digest(fit/'registration.json') or decision['registration_sha256']!=digest(qualified/'registration.json')
            or decision['checkpoint_sha256']!=fit_result['checkpoint_sha256'] or digest(fit/'context-correction.safetensors')!=fit_result['checkpoint_sha256']):
        raise ValueError('Completed fitting-only waveform qualification differs from the prospectively frozen roster')
    selection_file=qualified/'decision.json'
    if plan['texture_required']:
        verify_manifest(qualified/'texture-evidence.sha256');selection_file=qualified/'texture-decision.json'
        selection=load(selection_file)
        if selection['pcm_decision_sha256']!=digest(qualified/'decision.json'):raise ValueError('Texture gate describes a different actual PCM qualification')
    else:selection=decision
    selected=selection['selected_candidate']
    if selected is None:
        print('No fitting-qualified candidate; preserve the independent frozen panel.',flush=True);return False
    if (not all(decision['candidates'][selected]['gates'].values()) or len(decision['candidates'][selected]['rows'])!=plan['training_cases']
            or selected not in fit_result['strengths']):raise ValueError('Selected acoustic candidate failed actual fitting prerequisites')
    contract=load(prior/'qualification-contract.json')
    contract.update(scope=plan['scope'],arm=plan['arm'],fit=str(fit),previous=str(prior),module='native_context',
        projection_registration_sha256=digest(fit/'registration.json'),fit_evidence_sha256=digest(fit/'evidence.sha256'),
        fitting_qualification=str(qualified),fitting_qualification_sha256=digest(qualified/'evidence.sha256'),
        selection_sha256=digest(selection_file),selected_candidate=selected,strength=fit_result['strengths'][selected],
        model=fit_result['model'],checkpoint_file='context-correction.safetensors',checkpoint_sha256=fit_result['checkpoint_sha256'],
        prospective_contract_sha256=digest(root/'prospective-contract.json'),fit_examples=plan['training_cases'])
    write_json(root/'qualification-contract.json',contract)
    print({'selected':selected,'strength':contract['strength'],'checkpoint_sha256':contract['checkpoint_sha256']},flush=True);return True


def capture(args):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from torch.nn.utils import parametrize
    from fit_opening_codes import reserve_device
    from render_native_e2_supervised_flow import SEED
    from training_suite.training.sophon_voice.audit import _verified_sources,verify_speech_assets
    from training_suite.training.sophon_voice.latent_targets import _wav
    from training_suite.training.sophon_voice.native_hift_context import NativeHiFTContextCorrection,NativeHiFTContextInput

    root=args.root;contract=load(root/'qualification-contract.json');fit=Path(contract['fit']);foundation=Path(contract['foundation_fit'])
    verify_manifest(root/'binding-evidence.sha256');verify_manifest(fit/'evidence.sha256')
    if digest(fit/'evidence.sha256')!=contract['fit_evidence_sha256']:raise ValueError('Frozen fitting context evidence changed')
    checkpoint=fit/contract['checkpoint_file']
    if digest(checkpoint)!=contract['checkpoint_sha256']:raise ValueError('Frozen native context correction changed')
    registration=read_pinned(root/'registration.json',contract['evaluation_registration_sha256'])
    approved=read_pinned(root/APPROVED/'summary.json',contract['approved_sha256']);originals={row['id']:row for row in approved['rows']}
    model=Path((foundation/'model.path').read_text().strip());audit=read_pinned(foundation/'model-audit.json',contract['model_audit_sha256'])
    if digest(model/'e2/model.safetensors')!=contract['approved_model_sha256'] or _verified_sources(args.upstream,audit['source_revision'])!=audit['upstream_sources']:
        raise ValueError('Original native approved model and upstream source changed')
    verify_speech_assets(model,audit);reserve_device(args.gpu,args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(model),S220_NT='2',S220_HIFT_FOLD='1',S220_E2B_ALL='1',E2V2_KVC='1',E2V2_CFG='0',E2V2_OUT_GAIN='0.5',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    torch.manual_seed(SEED);sys.path.insert(0,str(args.upstream));sys.path.insert(0,str(args.upstream/'sophon_expressive'))
    import engine220 as engine
    from sophon_expressive.e2_model import load_all
    # Exact original seeded construction, only actual native vocoder resident
    # on CUDA. The E2 mel/code tensors are the exact production archive.
    adapter,decoder,aff,hift,config=load_all('cpu');del adapter,decoder,aff
    if config['soft_g']!=0:raise ValueError('Original native hard-code inference changed')
    hift=hift.cuda().eval().requires_grad_(False)
    for module in hift.modules():
        if parametrize.is_parametrized(module,'weight'):parametrize.remove_parametrizations(module,'weight')
    hift.f0_predictor.to(torch.float64);pitch_state={name:value.detach().clone() for name,value in hift.f0_predictor.state_dict().items()}
    base=hift.conv_pre;correction=NativeHiFTContextCorrection(**contract['model']).cuda().eval().requires_grad_(False)
    correction.load_state_dict(load_file(checkpoint,device='cuda'),strict=True)
    candidate=NativeHiFTContextInput(base,correction,contract['strength']).eval()
    pitches=[]
    def pitch_hook(_,inputs,output):pitches.append(sha256(output.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
    hook=hift.f0_predictor.register_forward_hook(pitch_hook)

    def replay(mel,batches,projection):
        hift.conv_pre=projection;pitches.clear();stream=SimpleNamespace(mel_cum=None,off=0);pieces=[];previous=0
        for batch in batches:
            if len(batch)!=1:raise ValueError('Registered single-stream native renderer batch changed')
            window=batch[0];prefix=window['prefix_frames'];start=window['start_frame'];final=window['final']
            if not previous<prefix<=mel.shape[-1] or start!=max(0,previous-40) or final!=(prefix==mel.shape[-1]):
                raise ValueError('Original native vocoder batch schedule changed')
            stream.mel_cum=mel[..., :prefix];waveform,=engine.EN._hift_batch(hift,[(stream,start,final)])
            pieces.append(engine.Render.after_wav(stream,waveform,start));previous=prefix
        output=np.concatenate(pieces)
        if previous!=mel.shape[-1] or len(output)!=mel.shape[-1]*480 or not np.isfinite(output).all():
            raise ValueError('Actual original native render length or finiteness changed')
        return (np.clip(output,-1,1)*32767).astype('<i2').tobytes(),list(pitches)

    out=root/contract['arm'];out.mkdir(mode=0o700,exist_ok=True)
    for name in ('audio','features','records'):(out/name).mkdir(exist_ok=True)
    rows=[]
    try:
        with torch.inference_mode():
            for row in registration['rows']:
                name=row['id'];old=originals[name];feature=Path(old['mel_file']);original_pcm=Path(old['file'])
                if digest(feature)!=old['mel_sha256'] or digest(original_pcm)!=old['sha256'] or digest(Path(row['source']))!=row['source_sha256']:
                    raise ValueError('Archived native production mel, waveform or source changed')
                mel=load_file(str(feature),device='cuda')['mel'].reshape(1,80,-1).float();batches=old['vocoder_batches']
                # Exact original production replay for every individual row,
                # preserving the same absolute phase tracker and emitted samples.
                baseline,original_pitch=replay(mel,batches,base)
                import wave
                with wave.open(str(original_pcm),'rb') as stream:expected=stream.readframes(stream.getnframes())
                if baseline!=expected or len(baseline)//2!=old['samples']:raise ValueError(f'Archived production mel did not reproduce exact original PCM: {name}')
                if not rows:
                    zero,zero_pitch=replay(mel,batches,NativeHiFTContextInput(base,correction,0.).eval())
                    if zero!=baseline or zero_pitch!=original_pitch:raise ValueError('Zero production context correction changed original PCM or pitch')
                    _wav(out/'approved-replay.wav',baseline);write_json(out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'original_pcm_exact':True,'zero_exact':True})
                record_path=out/'records'/f'{name}.json'
                if record_path.exists():
                    record=load(record_path)
                    if (record['approved_pcm_sha256']!=old['sha256'] or record['mel_sha256']!=old['mel_sha256']
                            or record['native_pitch_output_sha256']!=original_pitch or digest(Path(record['file']))!=record['sha256']):
                        raise ValueError('Completed native held context PCM evidence differs')
                else:
                    torch.cuda.synchronize();start=perf_counter();pcm,candidate_pitch=replay(mel,batches,candidate);torch.cuda.synchronize();elapsed=perf_counter()-start
                    if candidate_pitch!=original_pitch or len(pcm)!=len(baseline):raise ValueError('Learned production context correction changed F0 or PCM clock')
                    target=out/'audio'/f'{name}.wav';_wav(target,pcm);dest=out/'features'/f'{name}.safetensors'
                    if not dest.exists():os.link(feature,dest)
                    if digest(dest)!=old['mel_sha256']:raise ValueError('Original E2 cached mel and codes changed')
                    record={**row,'arm':contract['arm'],'file':str(target),'sha256':digest(target),'samples':len(pcm)//2,
                        'mel_file':str(dest),'mel_sha256':digest(dest),'vocoder_batches':batches,'original_source_pcm_exact':False,
                        'approved_mel_and_codes_exact':True,'approved_pcm_sha256':old['sha256'],'original_approved_replay_exact':True,
                        'native_pitch_output_sha256':candidate_pitch,'original_pitch_exact':True,'render_s':elapsed}
                    temporary=record_path.with_suffix('.tmp')
                    if temporary.exists():temporary.unlink()
                    write_json(temporary,record);temporary.replace(record_path)
                rows.append(record);print(f'render {len(rows)}/{len(registration["rows"])} {row["group"]} {name}',flush=True)
    finally:hook.remove()
    if any(not torch.equal(pitch_state[name],value) for name,value in hift.f0_predictor.state_dict().items()):raise ValueError('Actual native pitch state changed')
    write_json(out/'summary.json',{'scope':'Actual native production causal HiFT from cached original exact approved E2 mel/code and schedule. '
        'All original production PCM replay exact and per-case original F0 output and sample count exact. Only fitted context input correction changes.',
        'arm':contract['arm'],'registration_sha256':contract['evaluation_registration_sha256'],'qualification_contract_sha256':digest(root/'qualification-contract.json'),
        'checkpoint_sha256':contract['checkpoint_sha256'],'base_e2_sha256':contract['approved_model_sha256'],'approved_replay_sha256':digest(out/'approved-replay.wav'),
        'original_pitch_state_exact':True,'original_approved_pcm_exact':len(rows),'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2,'rows':rows})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','bind','capture'))
    for name in ('root','fit','qualification','previous','roster','upstream'):cli.add_argument('--'+name,type=Path,required=name=='root')
    cli.add_argument('--arm');cli.add_argument('--texture-required',action='store_true');cli.add_argument('--gpu');cli.add_argument('--memory-mib',type=int)
    args=cli.parse_args()
    if args.mode=='register':register(args)
    elif args.mode=='bind':sys.exit(0 if bind(args) else 3)
    else:capture(args)
