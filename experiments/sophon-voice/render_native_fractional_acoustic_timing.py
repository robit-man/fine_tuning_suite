"""Render and independently score the registered continuous native conditioning clock."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean
import os

from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import verified_word_clocks, word_catalog
from score_native_duration_code_targets import duration


def load(path):
    return read_pinned(path,digest(path))


def capture(args):
    import torch
    from safetensors.torch import load_file, save_file
    from capture_native_word_mels import load_audited_engine
    from fit_native_duration_code_targets import atomic_json
    from probe_committed_native_codes import components, decode
    from training_suite.training.sophon_voice.latent_targets import _wav

    registration=read_pinned(args.registration,args.registration_sha256)
    prior=Path(registration['source_capture'])
    previous=read_pinned(prior,registration['source_capture_sha256'])
    if registration['selected_audit_sha256']!=digest(args.audit) or registration['selected_e2_sha256']!=previous['selected_e2_sha256']:
        raise ValueError('Original approved native decoder or source timing capture changed')
    first=registration['rows'][0]
    identity=read_pinned(Path(first['native_wav']).parent/'source.json',first['native_source_sha256'])
    engine,core=load_audited_engine(args,{**identity,'audit_sha256':registration['selected_audit_sha256']})
    if core.m2.soft_g!=0.:
        raise ValueError('Expected original native hard-code adapter')
    args.out.mkdir(mode=0o700)
    (args.out/'audio').mkdir();(args.out/'features').mkdir()
    write_json(args.out/'ready.json',{'pid':os.getpid(),'gpu':args.gpu,'memory_mib':args.memory_mib})
    rows=[]
    for row in registration['rows']:
        source=Path(row['native_latent']); pcm_source=Path(row['native_wav'])
        if digest(source)!=row['native_latent_sha256'] or digest(pcm_source)!=row['native_wav_sha256']:
            raise ValueError('Original native Talker frames or audio changed')
        meta=read_pinned(pcm_source.with_suffix('.json'),row['native_meta_sha256'])
        source_identity=read_pinned(pcm_source.parent/'source.json',row['native_source_sha256'])
        if source_identity['audit_sha256']!=row['native_source_audit_sha256'] or source_identity['voice_sha256']!=identity['voice_sha256']:
            raise ValueError('Original native source configuration changed')
        frames=load_file(source,device='cuda')['frames'].float()
        seed=int(row['native_latent_sha256'][:8],16)
        torch.manual_seed(seed)
        with torch.no_grad():
            codes,condition,_=components(engine,core,frames,meta['native_adapter_plans'])
            baseline_pcm=decode(engine,core,'en',condition)
        baseline=args.out/'audio'/f'{row["id"]}-baseline.wav'
        _wav(baseline,baseline_pcm)
        if digest(baseline)!=row['baseline']['sha256']:
            raise ValueError(f'Original approved native conditioning replay changed: {row["id"]}')
        record={**row,'baseline':{**row['baseline'],'file':str(baseline.relative_to(args.out))},'grades':{}}
        for grade,registered in row['grades'].items():
            plan=registered['plan']
            take={'plan':plan,'prior_status':registered['prior_status'],'status':registered['status']}
            if plan['source_frames']!=condition.shape[-1]:
                raise ValueError('Original decoder feature clock differs from registered timing')
            if take['status']=='unrepresentable':
                take.update(record['baseline']);take['status']='unrepresentable'
            else:
                try:
                    mapping=torch.tensor(plan['frame_map'],device=condition.device,dtype=torch.float32)
                    left=mapping.floor().long(); right=mapping.ceil().long()
                    target=torch.lerp(condition[...,left],condition[...,right],(mapping-left)[None,None,:]).contiguous()
                    torch.manual_seed(seed)
                    with torch.no_grad():
                        output=decode(engine,core,'en',target)
                    if len(output)!=plan['target_frames']*480*2:
                        raise ValueError('Native decoder did not emit the registered acoustic frame clock')
                    path=args.out/'audio'/f'{row["id"]}-{grade}.wav';_wav(path,output)
                    feature=args.out/'features'/f'{row["id"]}-{grade}.safetensors'
                    save_file({'native_codes':codes.cpu().contiguous(),'source_conditioning':condition.cpu().contiguous(),
                        'target_conditioning':target.cpu().contiguous(),'frame_map':mapping.cpu().contiguous()},str(feature))
                    take.update(status='captured',file=str(path.relative_to(args.out)),sha256=digest(path),samples=len(output)//2,
                        feature_file=str(feature.relative_to(args.out)),feature_sha256=digest(feature))
                except (RuntimeError, ValueError) as error:
                    take.update(status='failed',error=str(error));torch.cuda.empty_cache()
            record['grades'][grade]=take
            print(f'capture {row["id"]} {grade} {take["status"]} {plan["represented_delta_ms"]:.0f} ms',flush=True)
        rows.append(record)
        atomic_json(args.out/'summary.json',{'scope':'Actual original approved native E2 continuous conditioning interpolation feasibility. No PCM stretching; decoder input clock diagnostic only. Independent lexical/timing/voice qualification separate.',
            'registration_sha256':args.registration_sha256,'selected_audit_sha256':registration['selected_audit_sha256'],'rows':rows})


def decide(args):
    root=args.out
    plan=read_pinned(args.registration,args.registration_sha256)
    report=load(root/'summary.json')
    aliases=load(root/'logical-audio.json')
    catalog=word_catalog(root); clocks=verified_word_clocks(root,catalog)
    audibility={row['id']:row for row in load(root/'audibility.json')['rows']}
    speaker=load(root/'speaker.json')
    if report['registration_sha256']!=args.registration_sha256 or aliases['render_sha256']!=digest(root/'summary.json') or speaker['catalog_sha256']!=digest(root/'whisper-input.json'):
        raise ValueError('Independent actual native timing evidence changed')
    voices={(row['id'],row['grade']):row for row in speaker['rows']}
    expected={(row['id'],grade) for row in plan['rows'] for grade in row['grades']}
    cases=[]
    for row in report['rows']:
        name=row['id'];base_key=aliases['aliases'][f'{name}:baseline'];base_edits,base_spans,*_=clocks[base_key]
        for grade,take in row['grades'].items():
            case={'id':name,'grade':grade,'style':row['style'],'prior_status':take['prior_status'],'status':take['status'],'passed':False,'gates':{'captured':take['status']=='captured'}}
            if take['status']!='captured':
                cases.append(case);continue
            key=aliases['aliases'][f'{name}:{grade}'];edits,spans,*_=clocks[key];actual=audibility[key]; voice=voices[name,grade]
            observed=[]
            for word in take['plan']['words']:
                index=word['index']
                if word['consensus_ms'] is None or word['native_overlap_s'] is None:
                    continue
                supported=index in spans and index in base_spans
                measured={clock:duration(spans[index],clock)-duration(base_spans[index],clock) if supported else None for clock in ('ctc','whisper')}
                observed.append({'index':index,'edited':word['edited'],'target_ms':{clock:word[clock+'_ms'] for clock in ('ctc','whisper')},
                    'actual_ms':measured,'allocated_ms':word['allocated_ms']})
            timing={}
            for clock in ('ctc','whisper'):
                valid=[word for word in observed if word['actual_ms'][clock] is not None]
                timing[clock]={'registered':len(observed),'supported':len(valid),'neutral_error_ms':mean(abs(word['target_ms'][clock]) for word in valid) if valid else None,
                    'actual_error_ms':mean(abs(word['target_ms'][clock]-word['actual_ms'][clock]) for word in valid) if valid else None}
            changed=[word for word in observed if word['edited']]
            gates={'captured':True,'baseline_words_exact':not any(base_edits),'candidate_words_exact':not any(edits),
                'all_original_supported_words_retained':set(base_spans)<=set(spans),
                'final_retained':audibility[base_key]['final_word_supported'] and actual['final_word_supported'],
                'edited_word_timing_supported':bool(changed) and all(all(v is not None for v in word['actual_ms'].values()) for word in changed),
                'both_timing_errors_improved':all(value['actual_error_ms'] is not None and value['actual_error_ms']<value['neutral_error_ms'] for value in timing.values()),
                'paired_identity':min(voice['cam'],voice['ecapa'])>=.98,
                'no_peak_breach':actual['full_scale_samples']==0 and actual['oversampled_peak_dbfs']<=0.}
            case.update(gates=gates,passed=all(gates.values()),baseline_edits=base_edits,candidate_edits=edits,voice=voice,timing=timing,observations=observed,
                packet_db={'baseline':audibility[base_key]['packet_modulation_db'],'candidate':actual['packet_modulation_db']})
            cases.append(case)
    if {(row['id'],row['grade']) for row in cases}!=expected or len(cases)!=len(expected):
        raise ValueError('Continuous native target panel is incomplete')
    summary={'registered':len(cases),'captured':sum(row['status']=='captured' for row in cases),
        'acoustic_gates_passed':sum(row['passed'] for row in cases),
        'prior_unrepresentable_captured':sum(row['prior_status']=='unrepresentable' and row['status']=='captured' for row in cases),
        'gate_misses':dict(Counter(gate for row in cases for gate,passed in row['gates'].items() if not passed))}
    write_json(root/'fractional-decision.json',{'scope':'Original-level continuous decoder timing feasibility: exact original neutral PCM, dual word clock and supported anchors, both external paired voice scores and peak guard. Successful cases can motivate learned decoder timing supervision. No claim of exact modified Talker codes or live qualification.',
        'registration_sha256':args.registration_sha256,'capture_sha256':digest(root/'summary.json'),'clock_evidence_sha256':digest(root/'clock-evidence.sha256'),
        'speaker_sha256':digest(root/'speaker.json'),'summary':summary,'rows':cases})
    print(summary,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('capture','decide'))
    for name in ('registration','out','audit','model','upstream'):
        cli.add_argument('--'+name,type=Path,required=name in ('registration','out'))
    cli.add_argument('--registration-sha256',required=True);cli.add_argument('--gpu');cli.add_argument('--memory-mib',type=int)
    args=cli.parse_args();{'capture':capture,'decide':decide}[args.mode](args)
