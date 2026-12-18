"""Qualify actual native emitted texture against the original matched sources."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean,median

import torch
from safetensors.torch import load_file

from audit_chunk_seams import pcm16
from audit_opening_breath import digest,read_pinned,write_json
from audit_voiced_grain import inventory,window
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.native_texture_loss import matched_texture_losses


def run(args):
    q=args.root;verify_manifest(q/'evidence.sha256');verify_manifest(args.texture/'evidence.sha256')
    registration=read_pinned(q/'registration.json',digest(q/'registration.json'))
    captured=read_pinned(q/'capture.json',digest(q/'capture.json'))
    pcm_decision=read_pinned(q/'decision.json',digest(q/'decision.json'))
    target_data=read_pinned(args.texture/'targets.json',digest(args.texture/'targets.json'))
    if (captured['registration_sha256']!=digest(q/'registration.json') or pcm_decision['registration_sha256']!=digest(q/'registration.json')
            or pcm_decision['capture_sha256']!=digest(q/'capture.json')):raise ValueError('Original native candidate PCM decision or registration changed')
    rows={row['id']:row for row in registration['rows']};targets={row['id']:row for row in target_data['rows']}
    if not rows.keys()<=targets.keys() or any(row['partition']!='fit' for row in rows.values()):raise ValueError('Protected source entered fitting texture scoring')
    torch.set_num_threads(args.threads);journal=q/'texture-cases';journal.mkdir(exist_ok=True)
    identity={'pcm_decision_sha256':digest(q/'decision.json'),'capture_sha256':digest(q/'capture.json'),
              'texture_evidence_sha256':digest(args.texture/'evidence.sha256'),'metric_sha256':digest(Path(__file__))}
    results=[]
    with torch.no_grad():
        for take in captured['rows']:
            name=take['id'];row=rows[name];target=targets[name];members={'approved':take['approved'],**take['arms']}
            if target['approved_sha256']!=members['approved']['sha256']:raise ValueError('Matched source texture target describes different original native PCM')
            path=journal/f'{name}.json'
            if path.exists():
                record=read_pinned(path,digest(path))
                if record['identity']!=identity or any(record['arms'][arm]['sha256']!=item['sha256'] or digest(Path(item['file']))!=item['sha256'] for arm,item in members.items()):
                    raise ValueError('Completed native paired texture record changed')
            else:
                feature=Path(target['feature_file'])
                if digest(feature)!=target['feature_sha256']:raise ValueError('Measured authentic source texture feature changed')
                data=load_file(str(feature),device='cpu');arms={}
                for arm,item in members.items():
                    wave=torch.from_numpy(pcm16(Path(item['file']),item['sha256']).copy()).float()
                    spectral,periodicity=matched_texture_losses(wave,data['original_pitch'],data['reference_texture'],data['reference_periodicity'],data['texture_mask'],data['voiced_mask'])
                    if arm=='approved':hnr=target['original_hnr']
                    else:
                        actual=inventory(Path(item['file']),item['sha256']);hnr=window(actual,0.,actual['duration_s'])
                    source=target['reference_hnr']
                    arms[arm]={'sha256':item['sha256'],'spectral_loss':float(spectral) if data['texture_mask'].any() else None,
                        'periodicity_loss':float(periodicity) if data['voiced_mask'].any() else None,
                        'hnr_absolute_source_error_db':abs(hnr['hnr_median_db']-source['hnr_median_db']) if hnr and source else None,
                        'hnr':hnr}
                record={'identity':identity,'id':name,'kind':row['kind'],'mode':row['mode'],'arms':arms}
                temporary=path.with_suffix('.tmp')
                if temporary.exists():temporary.unlink()
                write_json(temporary,record);temporary.replace(path)
            results.append(record);print(f'texture {len(results)}/{len(rows)} {name}',flush=True)
    groups=defaultdict(list)
    for row in results:groups[row['kind']].append(row)
    summary={}
    for kind,items in groups.items():
        summary[kind]={}
        for arm in items[0]['arms']:
            values=[row['arms'][arm] for row in items];metrics={'cases':len(values)}
            for name in ('spectral_loss','periodicity_loss','hnr_absolute_source_error_db'):
                available=[value[name] for value in values if value[name] is not None]
                metrics[name]={'cases':len(available),'mean':mean(available) if available else None,'median':median(available) if available else None}
            summary[kind][arm]=metrics
    source_kinds=[kind for kind in groups if not kind.startswith('default-')]
    def macro(arm,name):return mean(summary[kind][arm][name]['mean'] for kind in source_kinds if summary[kind][arm][name]['mean'] is not None)
    baseline={name:macro('approved',name) for name in ('spectral_loss','periodicity_loss','hnr_absolute_source_error_db')}
    candidates={}
    for arm,decision in pcm_decision['candidates'].items():
        measured={name:macro(arm,name) for name in baseline}
        guards={'original_pcm_fitting_gates_pass':all(decision['gates'].values()),
            'matched_spectral_texture_improved':measured['spectral_loss']<baseline['spectral_loss'],
            'matched_stable_periodicity_improved':measured['periodicity_loss']<baseline['periodicity_loss'],
            'independent_hnr_source_error_reduced':measured['hnr_absolute_source_error_db']<baseline['hnr_absolute_source_error_db']}
        ratios=[measured[name]/max(1e-12,baseline[name]) for name in baseline]
        ratios.append(decision['coherent_score']/max(1e-12,pcm_decision['baseline_score']))
        candidates[arm]={'gates':guards,'actual_source_texture':measured,'relative_combined_fitting_error':mean(ratios)}
    eligible=[arm for arm,item in candidates.items() if all(item['gates'].values())]
    selected=min(eligible,key=lambda arm:candidates[arm]['relative_combined_fitting_error']) if eligible else None
    write_json(q/'texture-decision.json',{'scope':'Actual original-level native waveform fitting qualification on every source, voicing-supported relative spectral texture, '
        'matched periodicity and independent Praat HNR source error. Requires original per-case words, voice, F0, phase and rehearsal gates first. '
        'Listening and independent held qualification remain separate.',**identity,'baseline':baseline,'cohorts':summary,'candidates':candidates,'selected_candidate':selected,'rows':results})
    print({'baseline':baseline,'candidates':candidates,'selected':selected},flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--root',type=Path,required=True);cli.add_argument('--texture',type=Path,required=True)
    cli.add_argument('--threads',type=int,default=2);run(cli.parse_args())
