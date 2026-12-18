"""Validate differentiable packet-phase measurements against actual original PCM."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from audit_chunk_seams import pcm16
from audit_opening_breath import read_pinned, write_json
from compare_native_expression import word_catalog
from compare_provider_packet_phase import BANDS
from training_suite.training.sophon_voice.native_packet_phase_loss import packet_phase_vector


def run(args):
    torch.set_num_threads(2)
    original=read_pinned(args.evidence,args.evidence_sha256)
    roots={'provider':args.provider,'native':args.native}
    catalogs={arm:{row['waveform_sha256']:row for row in word_catalog(root).values()} for arm,root in roots.items()}
    rows=[]
    for index,case in enumerate(original['rows'],1):
        for arm,root in roots.items():
            take=case['takes'][arm]
            if take is None:
                continue
            source=catalogs[arm][take['sha256']]
            pcm=torch.tensor(pcm16(root/source['file'],take['sha256']),dtype=torch.float32)
            pcm.requires_grad_(index==1)
            for name,band in BANDS.items():
                reference=take['bands'][name]['full']
                vector=packet_phase_vector(pcm,band)
                if reference is None:
                    if vector is not None:
                        raise ValueError('Differentiable phase minimum duration differs')
                    continue
                if vector is None or not torch.isfinite(vector).all():
                    raise ValueError('Differentiable native phase vector is invalid')
                values=vector.detach().numpy()
                expected=np.array([reference['cos_db'],reference['sin_db']])
                grad=None
                if pcm.requires_grad:
                    gradient=torch.autograd.grad(vector.square().sum(),pcm)[0]
                    grad=bool(torch.isfinite(gradient).all() and gradient.abs().sum()>0)
                rows.append({'family':case['family'],'grade':case['grade'],'arm':arm,'band':name,
                             'sha256':take['sha256'],'measured_coefficients_db':expected.tolist(),
                             'differentiable_coefficients_db':values.tolist(),
                             'coefficient_mae_db':float(np.abs(values-expected).mean()),
                             'amplitude_error_db':abs(float(2*np.linalg.norm(values))-reference['amplitude_db']),
                             'finite_nonzero_gradient':grad})
    totals={}
    for arm in roots:
        totals[arm]={}
        for band in BANDS:
            selected=[row for row in rows if row['arm']==arm and row['band']==band]
            totals[arm][band]={'cases':len(selected),
                               'median_amplitude_error_db':median(row['amplitude_error_db'] for row in selected),
                               'mean_coefficient_mae_db':mean(row['coefficient_mae_db'] for row in selected),
                               'max_amplitude_error_db':max(row['amplitude_error_db'] for row in selected),
                               'tested_gradients':sum(row['finite_nonzero_gradient'] is not None for row in selected),
                               'finite_nonzero_gradients':sum(row['finite_nonzero_gradient'] is True for row in selected)}
    write_json(args.out,{'scope':'Differentiable FFT zero-phase band envelope coefficient approximation versus independent scipy SOS original PCM evidence. Actual provider and native audio, two bands, full original waveform. Prospective training objective qualification only; independent waveform gate remains authoritative.',
                         'original_evidence_sha256':args.evidence_sha256,'totals':totals,'rows':rows})
    print(totals,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('provider','native','evidence','out'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--evidence-sha256',required=True)
    run(parser.parse_args())
