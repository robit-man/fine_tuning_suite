"""Jointly fit native E2 source-concordant mels and original HiFT F0 retention."""

from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import os

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from compare_provider_packet_phase import BANDS, vector_summary
from fit_e2_native_waveform_projection import native_mels
from fit_native_e2_acoustic_retention import checkpoint_weights, identity
from fit_native_e2_packet_phase_retention import core_for, make_item, render, save_audio, wave_payload
from fit_native_e2_supervised_flow import SEED, install
from fit_native_e2_true_transcript import actual_pcm
from native_hift_replay import pcm16_bytes
from native_hift_source import render_native_source
from native_phone_supervision import posterior, retention_kl
from prepare_native_e2_transcript_teacher import TranscriptTeacher
from probe_native_e2_overlap_context import PERIODS, phase_bands, phase_residual
from score_e2_word_progress import verify_manifest
from training_suite.evals.transcription import word_error_counts


def register(args):
    for root in (args.diagnostic, args.source_targets, args.overlap, args.source_fit):
        verify_manifest(root/'evidence.sha256')
    targets = read_pinned(args.source_targets/'targets.json', digest(args.source_targets/'targets.json'))
    plan = read_pinned(args.overlap/'registration.json', targets['registration_sha256'])
    diagnostic = read_pinned(args.diagnostic/'result.json', digest(args.diagnostic/'result.json'))
    if any(row['partition'] != 'fit' for row in plan['rows']) or len(diagnostic['rows']) != len(plan['rows']):
        raise ValueError('Joint source pitch fitting requires all original fitting-only cases')
    retained = [row['arms']['quarter-retained'] for row in diagnostic['rows']]
    if not all(row['approved_identity'] >= .98 for row in retained):
        raise ValueError('Quarter source target no longer retains original pitch and paired identity')
    args.out.mkdir(mode=0o700, exist_ok=True)
    write_json(args.out/'registration.json', {'scope': 'Actual original two-step E2 and native HiFT F0 predictor fit. Quarter common source-concordant displacement in first seven native mel channels. Supervise original native pitch of every original fitting case at exact emitted window geometry, preserve all other mel channels and nineteen native rehearsal targets. Optimize only original decoder attention/MLP LoRA and native F0 input convolution; actual own-pitch full native PCM qualification after each transactional epoch.',
        'source_evidence_sha256': digest(args.source_targets/'evidence.sha256'),
        'diagnostic_evidence_sha256': digest(args.diagnostic/'evidence.sha256'),
        'overlap_evidence_sha256': digest(args.overlap/'evidence.sha256'),
        'source_fit_evidence_sha256': digest(args.source_fit/'evidence.sha256'),
        'target_sha256': digest(args.source_targets/'targets.json'), 'original_registration_sha256': targets['registration_sha256'],
        'gain_targets_sha256': targets['gain_targets_sha256'], 'fraction': .25, 'epochs': args.epochs,
        'groups': plan['groups'], 'rows': plan['rows']})
    print({'groups': len(plan['groups']), 'rows': len(plan['rows']), 'updates': len(plan['groups'])*args.epochs}, flush=True)


def native_pitch(predictor, mel, batches):
    lookahead = predictor.condnet[0].causal_padding
    pieces = []
    for batch in batches:
        for window in batch:
            stop = window.stop + (0 if window.final else lookahead)
            view = mel[..., window.start:stop].expand(len(window.slices), -1, -1)
            pitch = predictor(view.to(torch.float64), finalize=window.final).to(view)
            if pitch.shape[-1] != window.stop-window.start:
                raise ValueError('Learned native F0 lost the original emitted frame clock')
            pieces.append(pitch.flatten())
    return torch.cat(pieces)


def observed_pitch_loss(predictor, mel, item):
    predicted = native_pitch(predictor, mel, item['native']['windows'])
    if predicted.shape != item['pitch'].shape:
        raise ValueError('Original source F0 target clock changed')
    return F.smooth_l1_loss(predicted/5., item['pitch']/5.)


def predict_mel(core, engine, item, gradient):
    native = item['native']
    torch.manual_seed(int(native['row']['source_sha256'][:8],16))
    core.prompts['en'], core.spk['en'] = native['prompt'], native['spk']
    return native_mels(engine, core, 'en', native['mu'], gradient=gradient)


@torch.no_grad()
def evaluate(core,engine,items,speaker,phones,teacher,label,output=None):
    rows=[]
    for key,item in items.items():
        mel,audio=render(core,engine,item['native'],False)
        if audio.numel()!=item['reference']['samples']:
            raise ValueError('Fitted native audio lost the approved sample clock')
        logits=teacher.logits(actual_pcm(audio)); decoded=teacher.decoded(logits)
        edits,count=word_error_counts(item['native']['row']['text'],decoded)
        if output is None:
            path=item['scratch']
        else:
            path=output/f'{key}.wav'
        pin=save_audio(path,audio)
        result={'id':key,'kind':item['native']['row']['kind'],'mode':item['native']['row']['mode'],
                'edits':edits,'words':count,'decoded':decoded,'teacher_ctc':float(teacher.loss(logits,item['tokens'])),
                'approved_identity':float(identity(speaker,audio)@item['identity']),
                'approved_phone_kl':float(retention_kl(posterior(phones,audio),item['phones'])),
                'target_mse':float(F.mse_loss(mel,item['target'])), 'low_target_mse':float(F.mse_loss(mel[:,:7],item['target'][:,:7])),
                'pitch_abs_hz':float((native_pitch(core.hift.f0_predictor,mel,item['native']['windows'])-item['pitch']).abs().mean()),
                'source_phase':item['source_phase'],'phase':phase_bands(pcm16(path,pin)),'sha256':pin,'samples':audio.numel()}
        if output is not None:
            result['file']=str(path)
        else:
            path.unlink()
        rows.append(result)
        print(f'validate {label} {len(rows)}/{len(items)} {key} edits={edits}',flush=True)
    return rows


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row['kind']].append(row)
    result={}
    for kind,group in groups.items():
        value={'cases':len(group),'edits':sum(row['edits'] for row in group),'identity_ge_98':sum(row['approved_identity']>=.98 for row in group),
               'target_mse':sum(row['target_mse'] for row in group)/len(group),'pitch_abs_hz':sum(row['pitch_abs_hz'] for row in group)/len(group),'bands':{}}
        for band in BANDS:
            value['bands'][band]={}
            for period in map(str,PERIODS):
                pairs=[(row['source_phase'][band][period],row['phase'][band][period]) for row in group]
                measured=vector_summary([phase_residual(a,b) for a,b in pairs if a is not None and b is not None])
                if measured['count']:
                    measured['coherent_phase_ms']*=int(period)/PERIODS[0]
                value['bands'][band][period]=measured
        result[kind]=value
    return result


def coherent_score(summary):
    values=[value['bands'][band]['16']['coherent_amplitude_db'] for kind,value in summary.items()
            if not kind.startswith('default-') for band in BANDS]
    return sum(values)/len(values)


def pass_guards(rows, baseline, base_summary, best):
    reference={row['id']:row for row in baseline}; current=summarize(rows)
    phase_ok=all(value['bands'][band][period]['coherent_amplitude_db']<=base_summary[kind]['bands'][band][period]['coherent_amplitude_db']+.28
                 for kind,value in current.items() for band in BANDS for period in map(str,PERIODS)
                 if value['bands'][band][period]['count'])
    return {'all_original_words_retained':all(row['edits']<=reference[row['id']]['edits'] for row in rows),
            'all_paired_identity_retained':all(row['approved_identity']>=.98 for row in rows),
            'all_coherent_periods_retained':phase_ok,'same_voice_coherent_320ms_improved':coherent_score(current)<best},current


def fit(args):
    plan=read_pinned(args.out/'registration.json',args.plan_sha256)
    for root,key in ((args.diagnostic,'diagnostic_evidence_sha256'),(args.source_targets,'source_evidence_sha256'),
                     (args.overlap,'overlap_evidence_sha256'),(args.source_fit,'source_fit_evidence_sha256')):
        verify_manifest(root/'evidence.sha256')
        if digest(root/'evidence.sha256')!=plan[key]:raise ValueError('Pinned joint acoustic fitting source changed')
    verify_manifest(args.teacher/'evidence.sha256')
    supervision=read_pinned(args.source_targets/'targets.json',plan['target_sha256'])
    measured=read_pinned(args.diagnostic/'result.json',digest(args.diagnostic/'result.json'))
    originals=read_pinned(args.targets,plan['gain_targets_sha256'])
    by_id={row['id']:row for row in originals['rows']}; features={row['id']:row for row in supervision['rows']}
    evidence={row['id']:row for row in measured['rows']}
    core,engine,speaker,phones,anchors=core_for(args)
    teacher=TranscriptTeacher(args.teacher,'cuda')
    predictor=core.hift.f0_predictor
    write_json(args.out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'cases':len(plan['rows'])})
    (args.out/'before').mkdir();(args.out/'after').mkdir();(args.out/'epochs').mkdir()
    items={}
    for row in plan['rows']:
        key=row['id'];path=Path(features[key]['file']);reference=evidence[key]['arms']['approved']
        if digest(path)!=features[key]['sha256'] or digest(Path(reference['file']))!=reference['sha256']:
            raise ValueError('Actual approved PCM or source mel changed')
        mels=load_file(path,device='cuda');native=make_item(row,by_id[key],core,engine,anchors,speaker,phones)
        with torch.no_grad():
            mel,audio=render(core,engine,native,False)
            if not torch.equal(mel,mels['approved']) or pcm16_bytes(audio)!=wave_payload(Path(reference['file'])):
                raise ValueError('Joint source pitch baseline differs from approved native emission')
            target=mel+plan['fraction']*(mels['source-concordant-300']-mel)
            pitch=native_pitch(predictor,mel,native['windows'])
            items[key]={'native':native,'base':mel,'target':target,'pitch':pitch,'reference':reference,
                        'identity':identity(speaker,audio),'phones':posterior(phones,audio),'tokens':teacher.tokens(row['text']),
                        'source_phase':evidence[key]['source_phase'],'scratch':args.out/'validation-probe.wav'}
        print(f'prepare {len(items)}/{len(plan["rows"])} {key}',flush=True)
    first=items[plan['rows'][0]['id']]
    pitch_values=[];torch.manual_seed(int(first['native']['row']['source_sha256'][:8],16))
    with torch.no_grad():
        render_native_source(core.hift,first['base'],first['native']['windows'],pitch_reference=first['base'],
                             observe_pitch=lambda _,p:pitch_values.append(p.flatten()))
        if not torch.equal(torch.cat(pitch_values),first['pitch']):raise ValueError('Original native F0 supervision differs from actual waveform input')
    adapters=install(core.dec.estimator)
    flow_params=[p for module in adapters.values() for p in (module.down.weight,module.up.weight)]
    predictor.requires_grad_(False);input_conv=predictor.condnet[0];input_conv.requires_grad_(True)
    pitch_params=list(input_conv.parameters());parameters=flow_params+pitch_params
    pitch_initial=[parameter.detach().clone() for parameter in pitch_params]
    optimizer=torch.optim.AdamW([{'params':flow_params,'lr':args.learning_rate},{'params':pitch_params,'lr':args.pitch_learning_rate}],weight_decay=.0001,foreach=False)
    with torch.no_grad():
        mel,audio=render(core,engine,first['native'],False)
        if not torch.equal(mel,first['base']) or pcm16_bytes(audio)!=wave_payload(Path(first['reference']['file'])):
            raise ValueError('Zero native joint fitting weights changed original emission')
    before=evaluate(core,engine,items,speaker,phones,teacher,'reference',args.out/'before')
    original_summary=summarize(before);best=coherent_score(original_summary)
    attempted=accepted=0;history=[];total=len(plan['groups'])*args.epochs
    torch.manual_seed(SEED)
    for epoch in range(args.epochs):
        saved=[p.detach().clone() for p in parameters];state=deepcopy(optimizer.state_dict());rates=[g['lr'] for g in optimizer.param_groups]
        logs=[]
        for group in plan['groups']:
            optimizer.zero_grad(set_to_none=True);metrics=[]
            for key in group:
                item=items[key];mel=predict_mel(core,engine,item,True)
                low=F.mse_loss(mel[:,:7],item['target'][:,:7]);protected=F.mse_loss(mel[:,7:],item['base'][:,7:])
                transition=F.smooth_l1_loss(mel.diff(dim=-1),item['target'].diff(dim=-1))
                pitch=observed_pitch_loss(predictor,mel,item)
                original_pitch=observed_pitch_loss(predictor,item['base'],item)
                target_pitch=observed_pitch_loss(predictor,item['target'],item)
                objective=low+4.*protected+.5*transition+.05*pitch+.1*original_pitch+.1*target_pitch
                (objective/len(group)).backward()
                metrics.append({'id':key,'low_mel_mse':float(low.detach()),'protected_mel_mse':float(protected.detach()),
                                'native_pitch':float(pitch.detach()),'original_pitch':float(original_pitch.detach()),'target_pitch':float(target_pitch.detach())})
            regularizer=sum(F.mse_loss(p,ref) for p,ref in zip(pitch_params,pitch_initial,strict=True))
            (.01*regularizer).backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);optimizer.step();attempted+=1
            logs.append({'update':attempted,'rows':metrics});print(f'group {attempted}/{total}',flush=True)
        evaluated=evaluate(core,engine,items,speaker,phones,teacher,f'epoch-{epoch+1}')
        gates,current=pass_guards(evaluated,before,original_summary,best)
        if all(gates.values()):
            accepted+=len(plan['groups']);best=coherent_score(current)
        else:
            with torch.no_grad():
                for parameter,old in zip(parameters,saved,strict=True):parameter.copy_(old)
            optimizer.load_state_dict(state)
            for group,rate in zip(optimizer.param_groups,rates,strict=True):group['lr']=rate*.5
        report={'epoch':epoch+1,'accepted':all(gates.values()),'gates':gates,'rates':rates,'actual_summary':current}
        write_json(args.out/'epochs'/f'epoch-{epoch+1}.json',{**report,'updates':logs,'validation':evaluated});history.append(report)
        state_path=args.out/'epochs'/f'epoch-{epoch+1}.pt'
        temporary=state_path.with_suffix('.pending')
        torch.save({'registration_sha256':args.plan_sha256,'epoch':epoch+1,'attempted':attempted,'accepted':accepted,
                    'parameters':[p.detach().cpu() for p in parameters],'optimizer':optimizer.state_dict()},temporary)
        temporary.replace(state_path)
        print(f'epoch {epoch+1}/{args.epochs} accepted={report["accepted"]} coherent={coherent_score(current):.5f}',flush=True)
    after=evaluate(core,engine,items,speaker,phones,teacher,'final',args.out/'after')
    gates,summary=pass_guards(after,before,original_summary,coherent_score(original_summary));gates['accepted_updates']=accepted>0
    flow_path=args.out/'e2-source-pitch.safetensors';pitch_path=args.out/'hift-pitch.safetensors'
    checkpoint_weights(adapters,flow_path)
    save_file({name:value.detach().cpu().contiguous() for name,value in input_conv.state_dict().items()},str(pitch_path))
    write_json(args.out/'fit.json',{'scope':plan['scope'],'registration_sha256':args.plan_sha256,'attempted_updates':attempted,'accepted_updates':accepted,
        'flow_sha256':digest(flow_path),'pitch_sha256':digest(pitch_path),'pitch_module':'f0_predictor.condnet.0',
        'fitting_gates':gates,'before':before,'after':after,'history':history,'summary':{'before':original_summary,'after':summary}})
    print({'attempted':attempted,'accepted':accepted,'gates':gates},flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','fit'))
    for name in ('diagnostic','source-targets','overlap','source-fit','teacher','targets','out','model','audit','upstream','speaker-teacher','speaker-manifest','phones'):
        cli.add_argument('--'+name,type=Path,required=name in ('diagnostic','source-targets','overlap','source-fit','out'))
    cli.add_argument('--plan-sha256');cli.add_argument('--gpu');cli.add_argument('--memory-mib',type=int)
    cli.add_argument('--epochs',type=int,default=3);cli.add_argument('--learning-rate',type=float,default=5e-5);cli.add_argument('--pitch-learning-rate',type=float,default=1e-5)
    args=cli.parse_args();(register if args.mode=='register' else fit)(args)
