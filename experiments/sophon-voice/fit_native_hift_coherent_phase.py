"""Train the native HiFT output projection with protected approved speech."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import os

import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from audit_opening_breath import digest, read_pinned, write_json
from compare_provider_packet_phase import BANDS
from fit_e2_native_waveform_projection import native_mels
from fit_native_e2_acoustic_retention import identity
from fit_native_e2_coherent_phase import direction, result_values, summary
from fit_native_e2_packet_phase_retention import core_for, make_item, save_audio
from fit_native_e2_projected_rehearsal_pilot import combine_gradients
from native_hift_source import render_native_source
from native_phone_supervision import posterior, retention_kl
from prepare_native_e2_gain_targets import level_loss, speech_packet_power
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.native_packet_phase_loss import packet_phase_vector


def native_audio(core,item,stock,gradient):
    torch.set_rng_state(stock['cpu_rng']);torch.cuda.set_rng_state(stock['cuda_rng'])
    audio=render_native_source(core.hift,stock['mel'],item['windows'],recompute=gradient,pitch_reference=stock['mel'])
    if audio.numel()!=item['mu'].shape[-1]*480:
        raise ValueError('Native HiFT training must retain the exact original emitted PCM clock')
    return audio


def speech_spectrum(audio,window):
    # Preserve the original speech-band spectrum above the two packet-phase
    # measurement bands. This is a training loss on actual native PCM.
    spectrum=torch.stft(audio.float(),n_fft=512,hop_length=128,window=window,return_complex=True)
    return torch.log1p(20.*spectrum[7:].abs())


def losses(core,item,stock,speaker,phones,window,gradient):
    audio=native_audio(core,item,stock,gradient)
    if gradient:
        embedding=checkpoint(identity,speaker,audio,use_reentrant=False)
        phone=checkpoint(posterior,phones,audio,use_reentrant=False)
    else:
        embedding=identity(speaker,audio);phone=posterior(phones,audio)
    paired_identity=embedding@stock['identity'];paired_phone=retention_kl(phone,stock['phones'])
    level=level_loss(audio,stock['power'])
    spectral=F.l1_loss(speech_spectrum(audio,window),stock['speech_spectrum'])
    guard=2.*level+3.*(1.-paired_identity)+.125*paired_phone+.5*spectral
    phase_terms=[];phase_values={}
    for name,limits in BANDS.items():
        if name not in stock['phase_target']:
            continue
        value=packet_phase_vector(audio,limits)
        if value is None:
            raise ValueError('Native output lost registered phase support')
        phase_values[name]=value
        phase_terms.append(F.smooth_l1_loss(value,stock['phase_target'][name]))
    primary=torch.stack(phase_terms).mean() if phase_terms else audio.sum()*0.
    metrics={'stock_mel':audio.new_zeros(()),'stock_level':level,'stock_identity':paired_identity,'stock_phone':paired_phone,
        'stock_speech_spectrum':spectral,'source_identity':embedding@item['identity'],'source_phone':retention_kl(phone,item['phones']),
        'coherent_target_loss':primary,'guard':guard}
    return primary,guard,metrics,phase_values,audio


@torch.no_grad()
def evaluate(core,items,stocks,speaker,phones,window,label,output=None):
    rows=[]
    for key,item in items.items():
        _,_,metrics,values,audio=losses(core,item,stocks[key],speaker,phones,window,False)
        row=result_values(key,metrics,values,stocks[key])
        if output is not None:
            row['pcm_sha256']=save_audio(output/f'{key}.wav',audio)
        rows.append(row)
        print(f'validate {label} {len(rows)}/{len(items)} {key}',flush=True)
    return rows


def fit(args):
    original=args.source_fit
    verify_manifest(original/'evidence.sha256');verify_manifest(args.gradient_probe/'evidence.sha256')
    previous=read_pinned(original/'fit.json',digest(original/'fit.json'))
    registration=read_pinned(args.out/'registration.json',args.plan_sha256)
    audit=read_pinned(args.coherent_audit,args.coherent_audit_sha256)
    probe=read_pinned(args.gradient_probe/'result.json',digest(args.gradient_probe/'result.json'))
    route=probe['summary']['hift-output']
    if (previous['plan_sha256']!=args.plan_sha256 or audit['registration_sha256']!=args.plan_sha256
            or audit['fit_evidence_sha256']!=digest(original/'evidence.sha256') or previous['audit_sha256']!=digest(args.audit)
            or route['target_loss_improved']!=route['cases'] or route['stock_speaker_ge_98']!=route['cases']):
        raise ValueError('Native output projection fitting requires measured original approved-source gradient support')
    target_summary=read_pinned(args.targets,registration['gain_targets_sha256'])
    targets={row['id']:row for row in target_summary['rows']}
    source_rows={row['id']:row for row in audit['rows']}
    core,engine,speaker,phones,anchors=core_for(args)
    residual={name:torch.tensor(value['mean_approved_minus_source_db'],device='cuda') for name,value in audit['prospective_differentiable_residual'].items()}
    window=torch.hann_window(512,device='cuda')
    write_json(args.out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'groups':len(registration['groups'])})
    (args.out/'before').mkdir();(args.out/'after').mkdir();(args.out/'epochs').mkdir()
    items={};stocks={}
    for index,row in enumerate(registration['rows'],1):
        key=row['id'];item=make_item(row,targets[key],core,engine,anchors,speaker,phones)
        if row['partition']!='fit':
            raise ValueError('Held source entered native HiFT fitting')
        with torch.no_grad():
            torch.manual_seed(int(row['source_sha256'][:8],16))
            core.prompts['en'],core.spk['en']=item['prompt'],item['spk']
            mel=native_mels(engine,core,'en',item['mu'],gradient=False)
            cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state()
            audio=render_native_source(core.hift,mel,item['windows'],pitch_reference=mel)
            pin=save_audio(args.out/'before'/f'{key}.wav',audio)
            if pin!=digest(original/'before'/f'{key}.wav'):
                raise ValueError(f'Approved waveform changed before native HiFT fitting: {key}')
            desired={};source={}
            if row['mode']=='same-voice':
                if source_rows[key]['approved_pcm_sha256']!=pin:
                    raise ValueError('Original coherent source waveform evidence changed')
                for name,limits in BANDS.items():
                    approved=packet_phase_vector(audio,limits);authentic=packet_phase_vector(item['source_wave'],limits)
                    if approved is not None and authentic is not None:
                        desired[name]=approved-residual[name];source[name]=authentic
            stocks[key]={'mel':mel.detach(),'identity':identity(speaker,audio),'phones':posterior(phones,audio),
                         'power':speech_packet_power(audio).detach(),'speech_spectrum':speech_spectrum(audio,window),
                         'phase_target':desired,'source_phase':source,'pcm_sha256':pin,'cpu_rng':cpu_rng,'cuda_rng':cuda_rng}
            # The E2 waveform conditions are frozen. Verify the cached original
            # mel path reproduces the actual approved emitted PCM exactly.
            cached=native_audio(core,item,stocks[key],False)
            if not torch.equal(cached,audio):
                raise ValueError(f'Cached native mel changed the approved waveform: {key}')
        items[key]=item
        print(f'prepare {index}/{len(registration["rows"])} {key}',flush=True)
    parameters=list(core.hift.conv_post.parameters())
    for parameter in parameters:parameter.requires_grad_(True)
    before=evaluate(core,items,stocks,speaker,phones,window,'reference')
    best=summary(before)
    if best['stock_identity_ge_98']!=len(items):
        raise ValueError('Original approved native HiFT identity guard is not exact')
    optimizer=torch.optim.AdamW(parameters,lr=args.learning_rate,weight_decay=0.,foreach=False)
    original_projection={name:value.detach().cpu().clone() for name,value in core.hift.conv_post.state_dict().items()}
    history=[];attempted=0;accepted_updates=0;n=len(registration['groups']);total=n*args.epochs
    for epoch in range(args.epochs):
        saved=[p.detach().clone() for p in parameters];state=deepcopy(optimizer.state_dict());rate=optimizer.param_groups[0]['lr']
        records=[]
        for group in registration['groups']:
            gradients=[];group_rows=[]
            for key in group:
                item=items[key];primary,guard,metrics,values,_=losses(core,item,stocks[key],speaker,phones,window,True)
                update,dot=direction(primary,guard,parameters,item['row']['mode']=='same-voice')
                gradients.append(update);group_rows.append({**result_values(key,metrics,values,stocks[key]),'guard_dot':dot})
            combined,rehearsal_dot=combine_gradients(gradients[:3],gradients[3],True)
            optimizer.zero_grad(set_to_none=True);offset=0
            for parameter in parameters:
                count=parameter.numel();parameter.grad=combined[offset:offset+count].reshape_as(parameter).clone();offset+=count
            torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);optimizer.step();attempted+=1
            records.append({'update':attempted,'rehearsal_dot':rehearsal_dot,'rows':group_rows})
            print(f'group {attempted}/{total} coherent_target={sum(row["coherent_target_loss"] for row in group_rows[:3])/3:.6f}',flush=True)
        measured=evaluate(core,items,stocks,speaker,phones,window,f'epoch-{epoch+1}');observed=summary(measured)
        accept=(observed['stock_identity_ge_98']==len(items) and all(observed['bands'][name]['coherent_residual_amplitude_db']<best['bands'][name]['coherent_residual_amplitude_db'] for name in BANDS))
        if accept:
            best=observed;accepted_updates+=n
        else:
            with torch.no_grad():
                for parameter,value in zip(parameters,saved,strict=True):parameter.copy_(value)
            optimizer.load_state_dict(state)
            for group in optimizer.param_groups:group['lr']=max(1e-6,rate*.5)
        row={'epoch':epoch+1,'rate':rate,'accepted':accept,'actual_summary':observed,'actual_updates':records}
        write_json(args.out/'epochs'/f'epoch-{epoch+1}.json',row)
        history.append({'epoch':epoch+1,'rate':rate,'accepted':accept,'actual_summary':observed})
        print(f'epoch {epoch+1}/{args.epochs} accepted={accept} identity={observed["stock_identity_ge_98"]}/{len(items)}',flush=True)
    after=evaluate(core,items,stocks,speaker,phones,window,'final',args.out/'after')
    trained={name:value.detach().cpu().contiguous() for name,value in core.hift.conv_post.state_dict().items()}
    save_file(trained,str(args.out/'hift-output.safetensors'))
    restored=all(torch.equal(value,original_projection[name]) for name,value in trained.items())
    starting,final=summary(before),summary(after)
    gates={'coherent_residual_reduced_both':all(final['bands'][name]['coherent_residual_amplitude_db']<starting['bands'][name]['coherent_residual_amplitude_db'] for name in BANDS),
           'all_stock_identity_retained':final['stock_identity_ge_98']==len(after),'nonzero_accepted_update':accepted_updates>0 and not restored}
    write_json(args.out/'fit.json',{'scope':'Actual shared native HiFT spectral output projection fit. Frozen exact approved E2 mel frames and pitch/source, matched population phase residual target, original speaker/phone/level/high-band spectral gradient guard. Whole fitting epochs accepted only with both pooled phase residuals reduced and every original speaker teacher threshold retained; rejected parameter and optimizer states restored. Held acoustic and perceptual qualification separate.',
        'plan_sha256':args.plan_sha256,'audit_sha256':digest(args.audit),'coherent_audit_sha256':args.coherent_audit_sha256,
        'gradient_probe_sha256':digest(args.gradient_probe/'result.json'),'checkpoint_sha256':digest(args.out/'hift-output.safetensors'),
        'attempted_updates':attempted,'accepted_updates':accepted_updates,'history':history,'summary':{'before':starting,'after':final},'fitting_gates':gates,'before':before,'after':after})
    print({'before':starting,'after':final,'attempted_updates':attempted,'accepted_updates':accepted_updates,'fitting_gates':gates},flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for name in ('source-fit','coherent-audit','gradient-probe','targets','out','model','audit','upstream','speaker-teacher','speaker-manifest','phones'):
        cli.add_argument('--'+name,type=Path,required=True)
    for name in ('plan-sha256','coherent-audit-sha256','gpu'):cli.add_argument('--'+name,required=True)
    cli.add_argument('--memory-mib',type=int,required=True);cli.add_argument('--learning-rate',type=float,default=.0005);cli.add_argument('--epochs',type=int,default=5)
    fit(cli.parse_args())
