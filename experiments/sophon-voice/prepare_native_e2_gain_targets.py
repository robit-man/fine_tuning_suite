"""Prepare emitted-level-correct native mel and actual speech energy supervision."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from fit_native_e2_acoustic_retention import exact_clock, HOP
from probe_provider_hift_quality import MEL_SOURCE_SHA256

RATE=24000
PACKET=16
NATIVE_GAIN=.5


def speech_packet_power(signal):
    """Speech-band mean-square energy on the native causal packet clock."""
    if signal.ndim!=1 or signal.numel()%HOP:
        raise ValueError('Actual speech energy must use the registered native sample clock')
    frames=signal.reshape(-1,HOP).float()
    window=torch.hann_window(HOP,device=frames.device,dtype=frames.dtype)
    spectrum=torch.fft.rfft(frames*window,dim=-1)
    # Parseval power using a Hann-window correction and 300–4000 Hz at 50 Hz bins.
    energy=2.*spectrum[...,6:81].abs().square().sum(-1)/(HOP*window.square().sum())
    return torch.stack([chunk.mean() for chunk in energy.split(PACKET)])


def level_loss(signal,target):
    actual=speech_packet_power(signal)
    if actual.shape!=target.shape:
        raise ValueError('Actual output speech envelope lost its registered packet clock')
    # Only reference-active packets contribute; natural source pauses stay in
    # the independent measured mel and phonetic objectives.
    active=target>1e-5
    if not bool(active.any()):
        raise ValueError('Admitted speech source has no measurable speech-band activity')
    observed=actual[active];wanted=target[active]
    local=F.smooth_l1_loss(.5*torch.log(observed+1e-8),.5*torch.log(wanted+1e-8))
    aggregate=F.smooth_l1_loss(.5*torch.log(observed.mean()+1e-8),.5*torch.log(wanted.mean()+1e-8))
    return local+aggregate


def extract(frontend,signal):
    return frontend.mel_spectrogram(signal[None],n_fft=1920,num_mels=80,sampling_rate=RATE,
        hop_size=HOP,win_size=1920,fmin=0,fmax=None,center=False).float()


def prepare(registration,out):
    from vllm_omni.model_executor.models.cosyvoice3 import utils
    if digest(Path(utils.__file__))!=MEL_SOURCE_SHA256:
        raise ValueError('Original native measured mel source changed')
    registered=read_pinned(registration,digest(registration))
    out.mkdir(exist_ok=True);features=out/'features';features.mkdir()
    torch.set_num_threads(2)
    rows=[];kinds=Counter()
    for count,row in enumerate(registered['rows'],1):
        if row['partition'] not in ('fit','internal-calibration'):
            raise ValueError('Gain-aware target preparation cannot access an external held partition')
        original=Path(row['target_file'])
        if digest(original)!=row['target_sha256']:
            raise ValueError('Original native mel/codec target changed')
        gold=load_file(original)['mel'].float().reshape(1,80,-1)
        source=Path(row['source'])
        audio=torch.from_numpy(pcm16(source,row['source_sha256']).copy()).float()
        aligned=exact_clock(audio,gold.shape[-1]*HOP)
        level=speech_packet_power(aligned)
        if not bool((level>1e-5).any()):
            raise ValueError(f"No active speech energy in admitted source {row['id']}")
        corrected=None;raw_error=None
        if row['mode']=='same-voice':
            raw=extract(utils,aligned)
            if raw.shape!=gold.shape:
                raise ValueError('Original measured source-mel clock changed')
            raw_error=float((raw-gold).abs().max())
            if raw_error>1e-4:
                raise ValueError(f"Original measured source mel no longer reproduces {row['id']} ({raw_error})")
            corrected=extract(utils,aligned/NATIVE_GAIN)
            if corrected.shape!=gold.shape:
                raise ValueError('Gain-aware measured source-mel clock changed')
            kinds['same-voice']+=1
        else:
            # These targets are already the native pre-output-gain mel that
            # emitted the registered stock PCM. Applying gain again is wrong.
            if row['mode'] not in ('default-code','native-history'):
                raise ValueError('Unknown existing native mel target role')
            kinds['native-rehearsal']+=1
        path=features/f'{row["id"]}.safetensors'
        values={'speech_packet_power':level.contiguous()}
        if corrected is not None:
            values['gain_aware_mel']=corrected.contiguous()
        save_file(values,str(path))
        rows.append({'id':row['id'],'mode':row['mode'],'partition':row['partition'],'kind':row['kind'],
            'source_sha256':row['source_sha256'],'target_sha256':row['target_sha256'],'feature_file':str(path),'feature_sha256':digest(path),
            'mel_frames':gold.shape[-1],'packets':level.numel(),'original_raw_mel_max_error':raw_error,
            'mean_mel_change':float((corrected-gold).mean()) if corrected is not None else 0.})
        if count%25==0 or count==len(registered['rows']):
            print(f'prepared {count}/{len(registered["rows"])}',flush=True)
    write_json(out/'summary.json',{'scope':'Measured source mels on exact native code clock, compensating fixed .5 emitted gain only for raw real-source targets. Native default stock pre-gain mel targets unchanged. All original-level target PCM is used unscaled for actual speech packet energy. Internal monitor remains excluded from optimization.',
        'registration_sha256':digest(registration),'mel_source_sha256':MEL_SOURCE_SHA256,'native_gain':NATIVE_GAIN,
        'counts':dict(kinds),'rows':rows})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--registration',type=Path,required=True);cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args();prepare(args.registration,args.out)
