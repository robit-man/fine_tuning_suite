"""Qualify constructed native duration teachers on original PCM and independent timing/identity evidence."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean
import json

from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import verified_word_clocks, word_catalog


def load(root):
    return read_pinned(root/'summary.json',digest(root/'summary.json'))


def stage(args):
    root=args.root; report=load(root)
    catalog={}; aliases={}
    for row in report['rows']:
        for arm,take in [('baseline',row['baseline']),*row['grades'].items()]:
            logical=f'{row["id"]}:{arm}'
            if take.get('status') not in ('captured','unrepresentable'):
                continue
            path=root/take['file']
            if not path.resolve().is_relative_to(root.resolve()) or digest(path)!=take['sha256']:
                raise ValueError('Native retiming original output changed')
            pin=take['sha256']; name=f"{row['id']}-{arm}"
            if pin not in catalog:
                catalog[pin]={'id':name,'file':take['file'],'text':row['text'],'waveform_sha256':pin,'samples':take['samples'],
                              'sample_rate_hz':24000,'language':'en','max_arrival_gap_ms':None}
            elif catalog[pin]['text']!=row['text']:
                raise ValueError('Identical native waveform has different registered words')
            aliases[logical]=catalog[pin]['id']
    rows=list(catalog.values())
    write_json(root/'whisper-input.json',{'cases':rows})
    write_json(root/'ctc-input.json',{'review':[{'parent':row['id'],'annotation':row['text'],
                  'playback':{'file':str(root/row['file']),'sha256':row['waveform_sha256']},'speaker':'default-native','review_stratum':'duration-code-target'} for row in rows]})
    write_json(root/'logical-audio.json',{'render_sha256':digest(root/'summary.json'),'aliases':aliases,'logical':len(aliases),'unique':len(rows)})
    print(json.dumps({'logical':len(aliases),'unique':len(rows)}),flush=True)


def speaker(args):
    import numpy as np
    import onnxruntime as ort
    import soundfile
    import torch
    from torchaudio.functional import resample
    from torchaudio.compliance import kaldi
    from speechbrain.inference.speaker import EncoderClassifier

    root=args.root
    teacher=read_pinned(args.teacher_manifest,args.teacher_manifest_sha256)
    for filename,pin in teacher['files'].items():
        if digest(args.teacher/filename)!=pin:
            raise ValueError('Original external ECAPA speaker teacher changed')
    if digest(args.cam)!=args.cam_sha256:
        raise ValueError('Original external CAM++ teacher changed')
    torch.set_num_threads(2)
    ecapa=EncoderClassifier.from_hparams(source=str(args.teacher),savedir=str(root/'teacher'),overrides={'pretrained_path':str(args.teacher)},run_opts={'device':'cpu'}).eval().requires_grad_(False)
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    cam=ort.InferenceSession(str(args.cam),sess_options=opts,providers=['CPUExecutionProvider'])
    name=cam.get_inputs()[0].name
    corpus=word_catalog(root); vectors={}
    for number,row in enumerate(corpus.values(),1):
        path=root/row['file']
        if digest(path)!=row['waveform_sha256']:
            raise ValueError('Speaker source waveform changed')
        samples,rate=soundfile.read(path,dtype='float32')
        if rate!=24000 or samples.ndim!=1:
            raise ValueError('Expected original 24 kHz mono audio')
        wave=resample(torch.from_numpy(samples)[None],rate,16000)
        with torch.no_grad():
            e=torch.nn.functional.normalize(ecapa.encode_batch(wave).flatten(),dim=0).cpu().numpy()
            fb=kaldi.fbank(wave,num_mel_bins=80,dither=0,sample_frequency=16000)
            fb-=fb.mean(0,keepdim=True)
        c,=cam.run(None,{name:fb[None].numpy()})
        c=c.reshape(-1);c/=np.linalg.norm(c)
        if not np.isfinite(c).all() or not np.isfinite(e).all():
            raise ValueError('Invalid independent speaker vector')
        vectors[row['id']]=c,e
        print(f'speaker {number}/{len(corpus)} {row["id"]}',flush=True)
    aliases=read_pinned(root/'logical-audio.json',digest(root/'logical-audio.json'))['aliases']
    results=[]
    for row in load(root)['rows']:
        identifier=row['id']; a=vectors[aliases[f'{identifier}:baseline']]
        for grade in row['grades']:
            logical=f'{identifier}:{grade}'
            if logical not in aliases:
                continue
            b=vectors[aliases[logical]]
            results.append({'id':identifier,'grade':grade,'cam':float(a[0]@b[0]),'ecapa':float(a[1]@b[1])})
    write_json(root/'speaker.json',{'scope':load(root).get('speaker_scope','Independent CAM++ and ECAPA cosine on paired original emitted PCM of the same baked default voice.'),
              'teacher_manifest_sha256':args.teacher_manifest_sha256,'cam_sha256':args.cam_sha256,
              'catalog_sha256':digest(root/'whisper-input.json'),'rows':results})


def duration(span,clock):
    if clock=='ctc': return 1000.*(span['ctc']['end_s']-span['ctc']['start_s'])
    return 1000.*(span['whisper'][1]-span['whisper'][0])


def decision(args):
    root=args.root; registration=read_pinned(args.registration,args.registration_sha256); report=load(root)
    if report['registration_sha256']!=args.registration_sha256:
        raise ValueError('Native duration capture registration changed')
    expected={row['id'] for row in registration['fitting_rows'] if row['id'] in registration['pilot_ids']}
    if {row['id'] for row in report['rows']}!=expected:
        raise ValueError('Pilot result has incomplete denominators')
    alias_record=read_pinned(root/'logical-audio.json',digest(root/'logical-audio.json'))
    if alias_record['render_sha256']!=digest(root/'summary.json'):
        raise ValueError('Logical output mapping changed')
    aliases=alias_record['aliases']; clocks=verified_word_clocks(root,word_catalog(root))
    audibility={row['id']:row for row in read_pinned(root/'audibility.json',digest(root/'audibility.json'))['rows']}
    speaker_record=read_pinned(root/'speaker.json',digest(root/'speaker.json'))
    if speaker_record['catalog_sha256']!=digest(root/'whisper-input.json'):
        raise ValueError('Speaker evidence has another waveform set')
    voices={(row['id'],row['grade']):row for row in speaker_record['rows']}
    results=[]; coverage=Counter()
    for row in report['rows']:
        name=row['id']; base_id=aliases[f'{name}:baseline']; base_edit,base_spans,*_=clocks[base_id]; base_audio=audibility[base_id]
        for grade,take in row['grades'].items():
            logical=f'{name}:{grade}'; case={'id':name,'style':row['style'],'grade':grade,'text':row['text'],'status':take['status'],
                   'plan':take['plan'],'gates':{},'passed':False}
            if take['status']!='captured':
                case['gates']['representable_and_captured']=False
                results.append(case);continue
            key=aliases[logical]; edits,spans,*_=clocks[key]; measured=audibility[key]; voice=voices[(name,grade)]
            observations=[]
            for target in take['plan']['words']:
                index=target['index']
                if target['consensus_ms'] is None or target['native_overlap_s'] is None:
                    continue
                actual={clock:duration(spans[index],clock)-duration(base_spans[index],clock) if index in spans and index in base_spans else None for clock in ('ctc','whisper')}
                observations.append({'index':index,'target_ms':{'ctc':target['ctc_ms'],'whisper':target['whisper_ms']},'actual_ms':actual,
                                     'allocated_ms':target['allocated_ms'],'edited':bool(target['edited_codes'])})
            edited=[word for word in observations if word['edited']]
            stats={}
            for clock in ('ctc','whisper'):
                supported=[word for word in observations if word['actual_ms'][clock] is not None]
                stats[clock]={'registered':len(observations),'supported':len(supported),
                              'neutral_error_ms':mean(abs(word['target_ms'][clock]) for word in supported) if supported else None,
                              'actual_error_ms':mean(abs(word['target_ms'][clock]-word['actual_ms'][clock]) for word in supported) if supported else None}
            timing = all(value['actual_error_ms'] is not None and value['actual_error_ms']<value['neutral_error_ms'] for value in stats.values())
            gates={'representable_and_captured':bool(take['plan']['edited_cells']), 'all_target_codes':take['exact_codes']==take['target_codes'],
                   'both_baseline_words_exact':not any(base_edit),'both_candidate_words_exact':not any(edits),
                   'all_original_supported_words_retained':set(base_spans)<=set(spans),
                   'no_final_word_lost':base_audio['final_word_supported'] and measured['final_word_supported'],
                   'edited_word_timing_supported':bool(edited) and all(all(word['actual_ms'][clock] is not None for clock in ('ctc','whisper')) for word in edited),
                   'actual_timing_error_improved_both':timing,'paired_identity':voice['cam']>=.98 and voice['ecapa']>=.98,
                   'no_peak_breach':measured['full_scale_samples']==0 and measured['oversampled_peak_dbfs']<=0}
            if report.get('diagnostic'):
                case['route'] = take['route']
                case['acoustic_checks_passed'] = all(gates.values())
                gates['native_frame_route'] = take['route'] in ('native-prior', 'native-refined')
                case['residual_mse'] = take['residual_mse']
            case.update(gates=gates,passed=all(gates.values()),baseline_edits=base_edit,candidate_edits=edits,voice=voice,
                        timing=stats,observations=observations,packet_db={'baseline':base_audio['packet_modulation_db'],'candidate':measured['packet_modulation_db']})
            if case['passed']:coverage[(row['style'],grade)]+=1
            results.append(case)
    result={'scope':'Fitting-only feasibility of native retimed latent targets. Exact code identity to measured retiming plan, complete dual-recognizer words and original supported anchors, paired same-voice CAM++/ECAPA >=.98, no peaks and actual improvement of both independent word clocks. Packet modulation independently reported. Held model evaluation and shared training separate.',
            'registration_sha256':args.registration_sha256,'capture_sha256':digest(root/'summary.json'),'clock_evidence_sha256':digest(root/'clock-evidence.sha256'),
            'speaker_sha256':digest(root/'speaker.json'),'registered':len(results),'qualified':sum(case['passed'] for case in results),
            'gate_misses':dict(Counter(gate for case in results for gate,passed in case['gates'].items() if not passed)),
            'qualified_controls':[{'style':style,'grade':grade,'count':count} for (style,grade),count in sorted(coverage.items())],'rows':results}
    write_json(root/'duration-target-decision.json',result)
    print(json.dumps({key:result[key] for key in ('registered','qualified','gate_misses','qualified_controls')}),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('stage','speaker','decision'))
    parser.add_argument('--root',type=Path,required=True)
    for name in ('registration','teacher','teacher-manifest','cam'):
        parser.add_argument('--'+name,type=Path)
    for name in ('registration-sha256','teacher-manifest-sha256','cam-sha256'):
        parser.add_argument('--'+name)
    args=parser.parse_args(); {'stage':stage,'speaker':speaker,'decision':decision}[args.mode](args)
