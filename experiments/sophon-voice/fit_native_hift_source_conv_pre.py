"""Distill source-concordant acoustic features into the existing HiFT input convolution."""

from argparse import ArgumentParser
from pathlib import Path
import os

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from fit_native_e2_acoustic_retention import identity
from fit_native_e2_packet_phase_retention import core_for, make_item, render, save_audio, wave_payload
from fit_native_e2_source_pitch import native_pitch, pass_guards, summarize, coherent_score
from fit_native_e2_true_transcript import actual_pcm
from native_hift_replay import pcm16_bytes
from native_phone_supervision import posterior, retention_kl
from prepare_native_e2_transcript_teacher import TranscriptTeacher
from probe_native_e2_overlap_context import phase_bands
from score_e2_word_progress import verify_manifest
from training_suite.evals.transcription import word_error_counts


RIDGES={'quarter-ridge-01':.01,'quarter-ridge-10':.1}


def register(args):
    for root in (args.joint_fit,args.source_targets,args.overlap,args.source_fit):verify_manifest(root/'evidence.sha256')
    previous=read_pinned(args.joint_fit/'fit.json',digest(args.joint_fit/'fit.json'))
    targets=read_pinned(args.source_targets/'targets.json',digest(args.source_targets/'targets.json'))
    registration=read_pinned(args.overlap/'registration.json',targets['registration_sha256'])
    if any(row['partition']!='fit' for row in registration['rows']) or len(previous['before'])!=len(registration['rows']):
        raise ValueError('Native acoustic input distillation requires the complete fitting-only roster')
    args.out.mkdir(mode=0o700,exist_ok=True)
    plan={'scope':'Actual native HiFT existing input convolution weight fit by regularized feature distillation at each original causal window. Use quarter source-concordant low-band teacher mel, original fixed F0 and unchanged native E2 output. Regress native input convolution preactivations from original mel, with all 19 native default rehearsal targets exact and 57 authentic source corrections. Two predetermined normalized ridge penalties; actual full native waveform evaluation and original F0 verification follow. No runtime filter or extra inference head.',
          'joint_evidence_sha256':digest(args.joint_fit/'evidence.sha256'),'source_target_evidence_sha256':digest(args.source_targets/'evidence.sha256'),
          'overlap_evidence_sha256':digest(args.overlap/'evidence.sha256'),'source_fit_evidence_sha256':digest(args.source_fit/'evidence.sha256'),
          'targets_sha256':digest(args.source_targets/'targets.json'),'original_registration_sha256':targets['registration_sha256'],
          'gain_targets_sha256':targets['gain_targets_sha256'],'ridging':RIDGES,'fraction':.25,'rows':registration['rows']}
    write_json(args.out/'registration.json',plan)
    print({'cases':len(plan['rows']),'actual_candidate_pcm':len(plan['rows'])*len(RIDGES)},flush=True)


def conv_inputs(module,mel,window):
    data=mel[...,window.start:window.stop]
    padding=module.causal_padding
    if window.final:
        actual=module(data)
        padded=F.pad(data,(0,padding))
    else:
        actual=module(data[...,:-padding],data[...,-padding:])
        padded=data
    kernel=module.weight.shape[-1]
    windows=padded.unfold(-1,kernel,1).permute(0,2,1,3).reshape(-1,module.weight.shape[1]*kernel)
    if windows.shape[0]!=actual.shape[-1]:raise ValueError('Native convolution feature geometry changed')
    # cuDNN convolutions and GEMM can use different FP32/TF32 algorithms on A100.
    # Check the actual identical convolution and the regression layout separately
    # in double precision, before accumulating the measured native activations.
    replay=F.conv1d(padded.contiguous(),module.weight,module.bias)
    if not torch.equal(replay,actual):
        raise ValueError(f'Native convolution replay changed by {float((replay-actual).abs().max())}')
    weights=module.weight.double()
    bias=module.bias.double()
    matrix=F.linear(windows.double(),weights.flatten(1),bias)
    reference=F.conv1d(padded.double().contiguous(),weights,bias)
    if not torch.allclose(matrix,reference[0].T,rtol=1e-10,atol=1e-10):
        raise ValueError('Double-precision regression design differs from native convolution geometry')
    features=torch.cat((windows.double(),torch.ones((windows.shape[0],1),device=windows.device,dtype=torch.float64)),dim=1)
    return features,actual[0].T.double()


@torch.no_grad()
def evaluate(core,engine,items,speaker,phones,teacher,base_rows,asr_cache,arm,out):
    (out/arm/'audio').mkdir(parents=True)
    result=[]
    for name,item in items.items():
        mel,audio=render(core,engine,item['native'],False)
        if not torch.equal(mel,item['base']):raise ValueError('Native HiFT-only input fit altered E2 mel')
        pitch=native_pitch(core.hift.f0_predictor,mel,item['native']['windows'])
        if not torch.equal(pitch,item['pitch']):raise ValueError('HiFT input convolution changed exact native F0')
        path=out/arm/'audio'/f'{name}.wav';pin=save_audio(path,audio);before=base_rows[name]
        if audio.numel()!=before['samples']:raise ValueError('HiFT input fitting changed original sample clock')
        if pin==before['sha256']:
            row={**before,'file':str(path),'exact_original_pcm':True,'pitch_abs_hz':0.}
        else:
            text=item['native']['row']['text'];key=(pin,text)
            if key not in asr_cache:
                logits=teacher.logits(actual_pcm(audio));decoded=teacher.decoded(logits);edits,count=word_error_counts(text,decoded)
                asr_cache[key]={'teacher_ctc':float(teacher.loss(logits,item['tokens'])),'decoded':decoded,'edits':edits,'words':count}
            row={**before,**asr_cache[key],'file':str(path),'sha256':pin,'samples':audio.numel(),'exact_original_pcm':False,
                 'phase':phase_bands(pcm16(path,pin)),'approved_identity':float(identity(speaker,audio)@item['identity']),
                 'approved_phone_kl':float(retention_kl(posterior(phones,audio),item['phones'])),'pitch_abs_hz':0.}
        result.append(row);print(f'validate {arm} {len(result)}/{len(items)} {name} edits={row["edits"]}',flush=True)
    return result


@torch.no_grad()
def fit(args):
    plan=read_pinned(args.out/'registration.json',args.plan_sha256)
    for root,key in ((args.joint_fit,'joint_evidence_sha256'),(args.source_targets,'source_target_evidence_sha256'),
                     (args.overlap,'overlap_evidence_sha256'),(args.source_fit,'source_fit_evidence_sha256')):
        verify_manifest(root/'evidence.sha256')
        if digest(root/'evidence.sha256')!=plan[key]:raise ValueError('Original native input distillation evidence changed')
    verify_manifest(args.teacher/'evidence.sha256')
    prior=read_pinned(args.joint_fit/'fit.json',digest(args.joint_fit/'fit.json'))
    targets=read_pinned(args.source_targets/'targets.json',plan['targets_sha256'])
    gold=read_pinned(args.targets,plan['gain_targets_sha256'])
    prepared={row['id']:row for row in targets['rows']};source={row['id']:row for row in gold['rows']};base_rows={row['id']:row for row in prior['before']}
    core,engine,speaker,phones,anchors=core_for(args);teacher=TranscriptTeacher(args.teacher,'cuda')
    conv=core.hift.conv_pre
    if conv.causal_type!='right' or conv.groups!=1 or conv.dilation!=(1,) or conv.stride!=(1,) or conv.bias is None:
        raise ValueError('Original causal HiFT input convolution geometry changed')
    write_json(args.out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'cases':len(plan['rows'])})
    dimensions=conv.weight.shape[1]*conv.weight.shape[2]+1;output_dim=conv.weight.shape[0]
    gram=torch.zeros((dimensions,dimensions),dtype=torch.float64,device='cpu');cross=torch.zeros((dimensions,output_dim),dtype=torch.float64,device='cpu')
    items={};asr_cache={};feature_residual=0.
    for row in plan['rows']:
        key=row['id'];feature_file=Path(prepared[key]['file']);before=base_rows[key]
        if digest(feature_file)!=prepared[key]['sha256'] or digest(Path(before['file']))!=before['sha256']:
            raise ValueError('Actual original fitting waveform or measured mel changed')
        mels=load_file(feature_file,device='cuda');native=make_item(row,source[key],core,engine,anchors,speaker,phones)
        mel,audio=render(core,engine,native,False)
        if not torch.equal(mel,mels['approved']) or pcm16_bytes(audio)!=wave_payload(Path(before['file'])):
            raise ValueError('Original native feature distillation reference changed')
        target=mel+plan['fraction']*(mels['source-concordant-300']-mel)
        if row['mode']!='same-voice' and not torch.equal(target,mel):raise ValueError('Native default rehearsal changed')
        X=[];Y=[]
        for batch in native['windows']:
            for window in batch:
                x,original_result=conv_inputs(conv,mel,window);_,teacher_result=conv_inputs(conv,target,window)
                X.append(x.cpu());Y.append((teacher_result-original_result).cpu())
        x=torch.cat(X);y=torch.cat(Y);weight=1./len(x)
        # Each source utterance supplies equal fitting weight, with original
        # native rehearsal represented on the same convolution clock.
        gram.add_(x.T@x,alpha=weight);cross.add_(x.T@y,alpha=weight)
        feature_residual+=float(y.square().mean())
        items[key]={'native':native,'base':mel,'pitch':native_pitch(core.hift.f0_predictor,mel,native['windows']),
                    'identity':identity(speaker,audio),'phones':posterior(phones,audio),'tokens':teacher.tokens(row['text'])}
        asr_cache[(before['sha256'],row['text'])]={k:before[k] for k in ('teacher_ctc','decoded','edits','words')}
        print(f'prepare {len(items)}/{len(plan["rows"])} {key}',flush=True)
    scales=gram.diag().clamp_min(1e-10).sqrt()
    normalized=gram/scales[:,None]/scales[None,:];rhs=cross/scales[:,None]
    original_weight=conv.weight.detach().clone();original_bias=conv.bias.detach().clone()
    baseline=list(base_rows.values());base_summary=summarize(baseline);score=coherent_score(base_summary)
    records={}
    for arm,penalty in RIDGES.items():
        solved=torch.linalg.solve(normalized+penalty*torch.eye(dimensions,dtype=torch.float64),rhs)/scales[:,None]
        if not torch.isfinite(solved).all():raise ValueError('Nonfinite trained native convolution weight')
        delta_weight=solved[:-1].T.reshape_as(original_weight);delta_bias=solved[-1]
        conv.weight.copy_(original_weight+delta_weight.to(original_weight));conv.bias.copy_(original_bias+delta_bias.to(original_bias))
        checkpoint=args.out/f'{arm}.safetensors';save_file({'weight':conv.weight.detach().cpu().contiguous(),'bias':conv.bias.detach().cpu().contiguous()},str(checkpoint))
        rows=evaluate(core,engine,items,speaker,phones,teacher,base_rows,asr_cache,arm,args.out)
        gates,summary=pass_guards(rows,baseline,base_summary,score);gates['original_native_f0_exact']=all(row['pitch_abs_hz']==0. for row in rows)
        records[arm]={'ridge':penalty,'checkpoint_sha256':digest(checkpoint),'weight_delta_rms':float(delta_weight.square().mean().sqrt()),
                      'bias_delta_rms':float(delta_bias.square().mean().sqrt()),'gates':gates,'summary':summary,'rows':rows}
        print(f'fit {arm} pass={all(gates.values())} score={coherent_score(summary):.5f}',flush=True)
    conv.weight.copy_(original_weight);conv.bias.copy_(original_bias)
    eligible=[arm for arm in records if all(records[arm]['gates'].values())]
    selected=min(eligible,key=lambda arm:coherent_score(records[arm]['summary'])) if eligible else None
    write_json(args.out/'fit.json',{'scope':plan['scope'],'registration_sha256':args.plan_sha256,'module':'conv_pre',
        'feature_teacher_mean_squared_displacement':feature_residual/len(items),'training_cases':len(items),'trained_candidates':len(records),
        'selected_candidate':selected,'baseline':base_summary,'candidates':records})
    print({'trained_candidates':len(records),'selected_candidate':selected},flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','fit'))
    for name in ('joint-fit','source-targets','overlap','source-fit','teacher','targets','out','model','audit','upstream','speaker-teacher','speaker-manifest','phones'):
        cli.add_argument('--'+name,type=Path,required=name in ('joint-fit','source-targets','overlap','source-fit','out'))
    cli.add_argument('--plan-sha256');cli.add_argument('--gpu');cli.add_argument('--memory-mib',type=int)
    args=cli.parse_args();(register if args.mode=='register' else fit)(args)
