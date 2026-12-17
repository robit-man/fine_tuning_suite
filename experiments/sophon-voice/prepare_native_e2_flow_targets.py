"""Prepare measured 24 kHz flow targets and distinct same-speaker native prompts."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json

MEL_SOURCE_SHA256 = 'c72d2a9bff906887332d4368081948b4646fb4077460162eb7bf73908232f9f0'


def register(cache, teacher, out):
    contract = read_pinned(cache/'contract.json', digest(cache/'contract.json'))
    corpus_path = Path(contract['source'])
    corpus = read_pinned(corpus_path, contract['admission']['manifest_sha256'])
    source_rows = {row['id']: row for row in corpus['samples']}
    humans = []
    for split, partition in [('train','fit'),('dev','internal-calibration')]:
        for line in (cache/f'{split}.jsonl').read_text().splitlines():
            row = json.loads(line)
            source = source_rows[row['id']]
            if source['split'] != split or source['audio']['sha256'] != row['wav_sha256']:
                raise ValueError('Human feature source identity changed')
            humans.append({'id':'human-'+row['id'],'partition':partition,'kind':'human','speaker':row['speaker_id'],
                           'family':row['session_id'],'text':source['text_verbatim'],'style':'read narration',
                           'source':str(corpus_path.parent/source['audio']['path']),'source_sha256':row['wav_sha256'],
                           'samples':source['audio']['frames'],'code_count':row['codes'],
                           'feature':str(cache/row['feature_file']),'feature_sha256':row['feature_sha256']})
    provider_capture = read_pinned(teacher/'capture/summary.json',digest(teacher/'capture/summary.json'))
    provider = []
    for row in provider_capture['rows']:
        if row['partition'] not in ('fit','internal-calibration') or row['status']!='captured':
            continue
        provider.append({'id':'provider-'+row['id'],'partition':row['partition'],'kind':'provider','speaker':row['speaker'],
                         'family':row['script_family'],'text':row['text'],'style':row['requested_style'],
                         'strength':row['requested_strength'],'source':row['source'],'source_sha256':row['sha256'],
                         'samples':row['source_samples'],'code_count':row['codec_frames'],'feature':row['feature_file'],
                         'feature_sha256':row['feature_sha256']})
    rows, omitted = [], []
    by_speaker = defaultdict(list)
    for row in humans+provider:
        by_speaker[row['kind'], row['speaker']].append(row)
    for row in humans+provider:
        candidates = [other for other in by_speaker[row['kind'],row['speaker']]
                      if other['family'] != row['family'] and words(other['text']) != words(row['text']
                      ) and other['samples'] >= 48000 and (other['partition'] == row['partition'] if row['kind']=='human'
                                                            else other['partition']=='fit')]
        if not candidates:
            omitted.append({**row,'reason':'No distinct text/session same-speaker enrollment in permitted reference partition'})
            continue
        reference = min(candidates,key=lambda item:(item['style'] not in ('neutral','read narration'),
                         abs(item['samples']-96000),sha256((row['id']+item['id']).encode()).hexdigest()))
        rows.append({**row,'reference':reference})
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'registration.json',{'scope':'Measured waveform flow targets. Human train/dev speakers disjoint, provider fitting targets only with an independent same-speaker fitting reference; internal provider targets use fitting references. Diagnostic-only provider sources excluded. Preserve missing reference cases.',
               'human_contract_sha256':digest(cache/'contract.json'),'human_corpus_sha256':digest(corpus_path),
               'provider_capture_sha256':digest(teacher/'capture/summary.json'),'codec_sha256':contract['codec_sha256'],
               'speaker_sha256':contract['speaker_sha256'],'extractor_sha256':contract['source_sha256'],
               'mel_source_sha256':MEL_SOURCE_SHA256,'rows':rows,'omitted':omitted})


def prepare(root, upstream, frontend, out):
    registration=read_pinned(root/'registration.json',digest(root/'registration.json'))
    for name, key in [('speech_tokenizer_v3.onnx','codec_sha256'),('campplus.onnx','speaker_sha256')]:
        if digest(frontend/name)!=registration[key]:
            raise ValueError('The released voice frontend changed')
    from vllm_omni.model_executor.models.cosyvoice3 import utils
    if digest(Path(utils.__file__))!=registration['mel_source_sha256']:
        raise ValueError('Native mel extractor identity changed')
    clone_path=upstream/'e2e/plugin/sophon_realtime/clone.py'
    if digest(clone_path)!=registration['extractor_sha256']:
        raise ValueError('Released native voice enrollment implementation changed')
    spec=importlib.util.spec_from_file_location('flow_target_clone',clone_path)
    clone=importlib.util.module_from_spec(spec);spec.loader.exec_module(clone)
    torch.set_num_threads(2)
    out.mkdir(mode=0o700);(out/'features').mkdir(mode=0o700);(out/'prompts').mkdir(mode=0o700)
    prompts={};result=[]
    def check_source(row):
        path=Path(row['source'])
        if digest(path)!=row['source_sha256']:
            raise ValueError('Registered actual source audio changed')
        return path
    with torch.inference_mode():
        for index,row in enumerate(registration['rows'],1):
            path=check_source(row);feature=Path(row['feature'])
            if digest(feature)!=row['feature_sha256']:
                raise ValueError('Released speech codes changed')
            codes=load_file(feature)['speech_token'].long().reshape(1,-1)
            if codes.shape[1]!=row['code_count']:
                raise ValueError('Registered speech-code count changed')
            # Use actual 24 kHz features on the exact released code clock. Preserve
            # the original waveform digest and any crop/zero pad in the receipt.
            waveform=torch.from_numpy(pcm16(path,row['source_sha256']).copy()).float()[None]
            samples=codes.shape[1]*960
            delta=samples-waveform.shape[-1]
            if abs(delta)>2880:
                raise ValueError('Source mel and native code clock differ by over three codec frames')
            signal=F.pad(waveform,(0,max(0,delta)))[...,:samples]
            mel=utils.mel_spectrogram(signal,n_fft=1920,num_mels=80,sampling_rate=24000,hop_size=480,win_size=1920,fmin=0,fmax=None,center=False).float()
            if mel.shape!=(1,80,codes.shape[1]*2):
                raise ValueError(f'Native code and actual source mel clock disagree for {row["id"]}')
            feature_path=out/'features'/f'{row["source_sha256"]}.safetensors'
            if not feature_path.exists():
                save_file({'codes':codes.contiguous(),'mel':mel.contiguous()},str(feature_path))
            ref=row['reference'];pin=ref['source_sha256']
            if pin not in prompts:
                ref_path=check_source(ref)
                if ref['kind']=='human':
                    cached=Path(ref['feature'])
                    if digest(cached)!=ref['feature_sha256']:
                        raise ValueError('Reference feature identity changed')
                    data=load_file(cached)
                else:
                    data=clone.from_clip(str(ref_path),str(frontend))
                # Native enrollment uses the released 16 kHz frontend. Cap the
                # acoustic history at four seconds on every same-speaker prompt.
                num=min(data['speech_token'].shape[-1],100)
                if num<25:
                    raise ValueError('Reference too short for native prompt')
                path_out=out/'prompts'/f'{pin}.safetensors'
                save_file({'codes':data['speech_token'][...,:num].long().contiguous(),
                           'mel':data['speech_feat'][:,:num*2,:].transpose(1,2).float().contiguous(),
                           'embedding':F.normalize(data['embedding'].float(),dim=-1).contiguous()},str(path_out))
                prompts[pin]={'file':str(path_out),'sha256':digest(path_out),'codes':num}
            result.append({**row,'target_file':str(feature_path),'target_sha256':digest(feature_path),'source_clock_adjustment_samples':delta,
                           'prompt':prompts[pin]})
            print(f'prepared {index}/{len(registration["rows"])} {row["partition"]} {row["kind"]}',flush=True)
    write_json(out/'summary.json',{'scope':registration['scope'],'registration_sha256':digest(root/'registration.json'),
               'rows':result,'omitted':registration['omitted']})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('register','prepare'));cli.add_argument('--out',type=Path,required=True)
    for name in ('cache','teacher','root','upstream','frontend'):cli.add_argument('--'+name,type=Path)
    args=cli.parse_args()
    if args.mode=='register':register(args.cache,args.teacher,args.out)
    else:prepare(args.root,args.upstream,args.frontend,args.out)
