"""Register and render the approved E2 phase refinement on the original fixed panel."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
import os
import sys

from audit_opening_breath import digest, read_pinned, words, write_json
from score_e2_word_progress import verify_manifest


APPROVED = 'provider-rich-final'
ARM = 'approved-packet-phase'


def load(path):
    return read_pinned(path, digest(path))


def register(args):
    previous, package, fit, root = args.previous, args.package, args.fit, args.root
    for evidence in (previous/'render-evidence.sha256', previous/'decision-evidence.sha256',
                     package/'package-evidence.sha256', fit/'inputs.sha256'):
        verify_manifest(evidence)
    registration = load(previous/'registration.json')
    fit_registration = load(fit/'registration.json')
    training = fit_registration['rows']
    held = [row for row in registration['rows'] if row['partition']=='internal-calibration']
    if any(row['partition']!='fit' for row in training):
        raise ValueError('Protected source entered the decoder fit')
    for key in ('id', 'family', 'text', 'source_sha256'):
        def identity(row):
            return tuple(words(row[key])) if key=='text' else row.get(key)
        if ({identity(row) for row in held}-{None}) & ({identity(row) for row in training}-{None}):
            raise ValueError(f'Phase pilot shares held {key} with the fixed panel')
    original = load(previous/'base/summary.json')
    approved = load(previous/APPROVED/'summary.json')
    manifest = load(package/'package.json')
    replay = load(package/'replay-verification.json')
    model = Path((fit/'model.path').read_text().strip())
    if (manifest['merged']['sha256'] != digest(model/'e2/model.safetensors')
            or replay['package_sha256'] != digest(package/'package.json')
            or replay['evaluation_render_sha256'] != digest(previous/'render-evidence.sha256')
            or replay['exact_pcm'] != replay['cases'] or replay['exact_mel'] != replay['cases']
            or replay['cases'] != len(registration['rows'])):
        raise ValueError('Approved runtime checkpoint does not reproduce the original panel')
    expected = {row['id'] for row in registration['rows']}
    reproduced = {row['id']:row for row in replay['rows']}
    for capture in (original, approved):
        if capture['registration_sha256'] != digest(previous/'registration.json') or {r['id'] for r in capture['rows']} != expected:
            raise ValueError('Archived native evaluation registration differs')
        for row in capture['rows']:
            if digest(Path(row['file']))!=row['sha256'] or digest(Path(row['mel_file']))!=row['mel_sha256']:
                raise ValueError('Archived native PCM or mel changed')
            if capture['arm']==APPROVED and (not reproduced[row['id']]['pcm_exact'] or
                  not reproduced[row['id']]['mel_exact'] or reproduced[row['id']]['expected_sha256']!=row['sha256']):
                raise ValueError('Approved package replay does not match original PCM')
    root.mkdir(mode=0o700, exist_ok=True)
    (root/'registration.json').write_bytes((previous/'registration.json').read_bytes())
    for arm in ('base', APPROVED):
        (root/arm).mkdir()
        (root/arm/'summary.json').write_bytes((previous/arm/'summary.json').read_bytes())
    (root/'score-words.py').write_bytes((previous/'score-words.py').read_bytes())
    write_json(root/'qualification-contract.json', {
        'scope':'Fixed original native E2 calibration and historical fitting-history diagnostic, with exact stock and operator-approved merged checkpoint PCM. Only one additional frozen phase-pilot arm. Original strict stock-relative gates and approved-relative measurements both retained.',
        'arm':ARM, 'approved_arm':APPROVED, 'fit':str(fit), 'previous':str(previous), 'package':str(package),
        'fit_registration_sha256':digest(fit/'registration.json'), 'evaluation_registration_sha256':digest(root/'registration.json'),
        'approved_model_sha256':manifest['merged']['sha256'], 'approved_replay_sha256':digest(package/'replay-verification.json'),
        'baseline_sha256':digest(root/'base/summary.json'), 'approved_sha256':digest(root/APPROVED/'summary.json'),
        'model_audit_sha256':digest(fit/'model-audit.json'), 'checkpoint_file':'phase-retention.safetensors',
        'fit_groups':len(fit_registration['groups']), 'fit_examples':len(training),
        'cohorts':dict(Counter(row['partition']+'-'+row['group'] for row in registration['rows']))})
    print({'registered':len(expected),'independent_calibration':len(held),'historical_fit_diagnostics':len(expected)-len(held),
           'native_renders_required':len(expected),'prior_pcm_controls':2*len(expected)},flush=True)


def capture(args):
    import torch
    from safetensors.torch import load_file, save_file
    from torch.nn.utils import parametrize
    from fit_native_e2_supervised_flow import merge
    from fit_opening_codes import reserve_device
    from probe_committed_native_codes import components
    from render_native_e2_supervised_flow import PROMPT_CODES, SEED, render_condition
    from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
    from training_suite.training.sophon_voice.latent_targets import _wav

    root=args.root
    contract=load(root/'qualification-contract.json')
    fit=Path(contract['fit'])
    verify_manifest(fit/'evidence.sha256')
    completed=load(fit/'fit.json')
    registration=read_pinned(root/'registration.json',contract['evaluation_registration_sha256'])
    read_pinned(fit/'registration.json',contract['fit_registration_sha256'])
    checkpoint=fit/contract['checkpoint_file']
    audit=read_pinned(fit/'model-audit.json',contract['model_audit_sha256'])
    model=Path((fit/'model.path').read_text().strip())
    if (completed['plan_sha256']!=contract['fit_registration_sha256'] or completed['audit_sha256']!=contract['model_audit_sha256']
            or completed['checkpoint_sha256']!=digest(checkpoint) or not completed['zero_exact']
            or completed['groups']!=contract['fit_groups'] or len(completed['before'])!=contract['fit_examples']
            or len(completed['after'])!=contract['fit_examples'] or digest(model/'e2/model.safetensors')!=contract['approved_model_sha256']):
        raise ValueError('Phase fit is incomplete or its approved native base changed')
    if _verified_sources(args.upstream,audit['source_revision'])!=audit['upstream_sources']:
        raise ValueError('Native E2 source changed')
    verify_speech_assets(model,audit)
    reserve_device(args.gpu,args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(model), S220_NT='2', S220_HIFT_FOLD='1',
                      S220_E2B_ALL='1', E2V2_KVC='1', E2V2_CFG='0', E2V2_OUT_GAIN='0.5',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    torch.manual_seed(SEED)
    sys.path.insert(0,str(args.upstream))
    sys.path.insert(0,str(args.upstream/'sophon_expressive'))
    import engine220 as engine
    from sophon_expressive.e2_model import load_all
    adapter,decoder,aff,hift,config=load_all('cuda')
    if config['soft_g']!=0:
        raise ValueError('Expected original hard speech-code inference')
    decoder.inference_cfg_rate=0.
    for module in hift.modules():
        if parametrize.is_parametrized(module,'weight'):
            parametrize.remove_parametrizations(module,'weight')
    merge(decoder.estimator,checkpoint)
    voice=load_file(model/'voices/chelsie.safetensors',device='cuda')
    core=SimpleNamespace(m2=adapter,dec=decoder,aff=aff,hift=hift,pool=[],
        prompts={key:(voice[f'prompt_mu.{key}'],voice[f'prompt_mel.{key}']) for key in ('en','zh','ja')},
        spk={key:voice[f'spk.{key}'].float() for key in ('en','zh','ja')})
    default_prompt,default_speaker=core.prompts['en'],core.spk['en']
    if not hasattr(engine._ES.Stream,'gen0'):
        engine._ES.Stream.gen0=engine._ES.Stream.gen
    engine.EN.E2Batch.BK=(1,2,4,8,16)
    core.eb=engine.EN.E2Batch(core)
    out=root/ARM
    out.mkdir(mode=0o700)
    (out/'audio').mkdir()
    (out/'features').mkdir()
    write_json(out/'ready.json',{'gpu':args.gpu,'pid':os.getpid(),'memory_mib':args.memory_mib,'checkpoint_sha256':digest(checkpoint)})
    prompts={}; rows=[]

    def feature(path,pin):
        if digest(Path(path))!=pin:
            raise ValueError('Registered native conditioning feature changed')
        return load_file(path,device='cuda')

    for row in registration['rows']:
        if digest(Path(row['source']))!=row['source_sha256']:
            raise ValueError('Registered native source changed')
        core.prompts['en'],core.spk['en']=default_prompt,default_speaker
        if row['mode']=='same-voice':
            ref=row['prompt']; pin=ref['sha256']
            if pin not in prompts:
                data=feature(ref['file'],pin)
                pm=adapter.pla(adapter.emb(data['codes'][...,:PROMPT_CODES].long()))
                pm=pm.repeat_interleave(2,dim=1).transpose(1,2).float().contiguous()
                prompts[pin]=((pm,data['mel'][...,:PROMPT_CODES*2].float().contiguous()),data['embedding'].float())
            core.prompts['en'],core.spk['en']=prompts[pin]
            codes=feature(row['target_file'],row['target_sha256'])['codes'].long()
        elif row['mode']=='default-code':
            codes=feature(row['feature'],row['feature_sha256'])['speech_token'].long()
        elif row['mode']=='native-history':
            frames=feature(row['frames'],row['frames_sha256'])['frames']
            codes,condition,_=components(engine,core,frames,row['adapter_plans'])
        else:
            raise ValueError('Unknown registered native input mode')
        if row['mode']!='native-history':
            condition=adapter.pla(adapter.emb(codes)).repeat_interleave(2,dim=1).transpose(1,2).float()
        torch.cuda.synchronize(); start=perf_counter()
        pcm,mel,batches=render_condition(engine,core,condition)
        torch.cuda.synchronize(); elapsed=perf_counter()-start
        dest=out/'audio'/f'{row["id"]}.wav'; _wav(dest,pcm)
        features=out/'features'/f'{row["id"]}.safetensors'
        save_file({'mel':mel.contiguous(),'codes':codes.cpu().contiguous()},str(features))
        rows.append({**row,'arm':ARM,'file':str(dest),'sha256':digest(dest),'samples':len(pcm)//2,
            'mel_file':str(features),'mel_sha256':digest(features),'vocoder_batches':batches,
            'original_source_pcm_exact':False,'render_s':elapsed})
        print(f'render {len(rows)}/{len(registration["rows"])} {row["group"]} {row["id"]}',flush=True)
    write_json(out/'summary.json',{'scope':'Actual native approved E2 plus frozen phase decoder adapter on complete original registered committed speech conditions.',
        'arm':ARM,'registration_sha256':contract['evaluation_registration_sha256'],'qualification_contract_sha256':digest(root/'qualification-contract.json'),
        'checkpoint_sha256':digest(checkpoint),'base_e2_sha256':contract['approved_model_sha256'],'rows':rows})


def direct_plan(root, relative, reference_arm, candidate_arm):
    """Use the same exact word-clock members for direct checkpoint identity."""
    plan=load(root/'lexical/plan.json')
    members={(row['id'],row['arm']):row for row in plan['members']}
    expected={row['id'] for row in load(root/'registration.json')['rows']}
    direct=[]
    for key in sorted(expected):
        before=members[key,reference_arm]; after=members[key,candidate_arm]
        direct.append({**after,'source':before['target'],'source_path':before['target_path'],'reference_type':'paired-checkpoint'})
    directory=root/relative
    (directory/'lexical').mkdir(parents=True)
    write_json(directory/'qualification-contract.json',{'scope':'Direct identical registered speaker comparisons between the named native checkpoints.',
        'qualification_contract_sha256':digest(root/'qualification-contract.json')})
    write_json(directory/'lexical/plan.json',{'source_plan_sha256':digest(root/'lexical/plan.json'),
        'reference_arm':reference_arm,'candidate_arm':candidate_arm,'members':direct,'reference_members':[]})


def direct_score(root, relative):
    """Measure paired lexical, speaker and physical packet phase between checkpoints."""
    import numpy as np
    from audit_chunk_seams import envelope, pcm16
    from compare_native_expression import verified_word_clocks, word_catalog
    from compare_provider_packet_phase import BANDS, HOP, components, measure

    plan=load(root/'lexical/plan.json')
    directory=root/relative
    direct=load(directory/'lexical/plan.json')
    speaker=load(directory/'speaker.json')
    if direct['source_plan_sha256']!=digest(root/'lexical/plan.json') or speaker['plan_sha256']!=digest(directory/'lexical/plan.json'):
        raise ValueError('Direct checkpoint qualification plan changed')
    registration=load(root/'registration.json')
    registered={row['id']:row for row in registration['rows']}
    identity={row['id']:row for row in speaker['rows']}
    if set(identity)!=set(registered) or len(identity)!=len(speaker['rows']):
        raise ValueError('Incomplete direct checkpoint speaker evidence')
    roots={name:Path(row['root']) for name,row in plan['archives'].items()}
    for name,path in roots.items():
        if digest(path/'clock-evidence.sha256')!=plan['archives'][name]['pin']:
            raise ValueError('Original native word-clock archive changed')
    if plan['new_unique_wavs']:
        roots['new']=root/'lexical'
    clocks={}; catalog={}
    for name,path in roots.items():
        catalog[name]=word_catalog(path)
        clocks[name]=verified_word_clocks(path,catalog[name])

    def take(value,text):
        name=value['archive']; key=value['name']; entry=catalog[name][key]
        if entry['waveform_sha256']!=value['sha256'] or entry['text']!=text:
            raise ValueError('Direct phase word clock does not match original waveform and text')
        clock=clocks[name][key]
        return clock,measure(roots[name],entry,clock)

    rows=[]; groups=defaultdict(list)
    for row in direct['members']:
        before,base_phase=take(row['source'],row['text']); after,new_phase=take(row['target'],row['text'])
        actual=registered[row['id']]; source=pcm16(Path(actual['source']),actual['source_sha256'])
        reference={}
        for band,limits in BANDS.items():
            level=envelope(source,limits)[HOP//2::HOP]
            reference[band]=components(level,np.ones(len(level),dtype=bool))
        if identity[row['id']]['target_sha256']!=row['target']['sha256']:
            raise ValueError('Direct speaker score refers to another candidate waveform')
        final=len(words(row['text']))-1
        lost=sorted(before[1].keys()-after[1].keys())
        result={'id':row['id'],'group':row['group'],'partition':row['partition'],'reference_sha256':row['source']['sha256'],
            'candidate_sha256':row['target']['sha256'],'source_edits':before[0],'target_edits':after[0],
            'lost_anchors':lost,'lost_final':final in before[1] and final not in after[1],
            'retained':not lost and all(b<=a for a,b in zip(before[0],after[0],strict=True)),
            'voice':{k:identity[row['id']][k] for k in ('cam','ecapa')},'reference_phase':base_phase,'candidate_phase':new_phase,'source_phase':reference}
        rows.append(result);groups[row['partition']+'-'+row['group']].append(result)
    summary={}
    for group,items in groups.items():
        metrics={'cases':len(items),'retained':sum(row['retained'] for row in items),'lost_finals':sum(row['lost_final'] for row in items),
            'paired_identity_both_ge_98':sum(min(row['voice'].values())>=.98 for row in items),
            'median_identity':{k:median(row['voice'][k] for row in items) for k in ('cam','ecapa')},'bands':{}}
        for band in BANDS:
            band_summary={}
            for scope in ('full','inside_supported_words','outside_all_timed_words'):
                pairs=[(row['reference_phase']['bands'][band][scope],row['candidate_phase']['bands'][band][scope],row['source_phase'][band]) for row in items]
                pairs=[(a,b,c) for a,b,c in pairs if a is not None and b is not None]
                value={'supported_pairs':len(pairs)}
                if pairs:
                    value.update(reference_amplitude_db=median(a['amplitude_db'] for a,b,c in pairs),candidate_amplitude_db=median(b['amplitude_db'] for a,b,c in pairs))
                if scope=='full':
                    matched=[(a,b,c) for a,b,c in pairs if c is not None]
                    value['matched_source_pairs']=len(matched)
                    if matched:
                        def distance(x,y):return float(np.hypot(x['cos_db']-y['cos_db'],x['sin_db']-y['sin_db']))
                        value.update(reference_source_distance_db=median(distance(a,c) for a,b,c in matched),candidate_source_distance_db=median(distance(b,c) for a,b,c in matched))
                band_summary[scope]=value
            metrics['bands'][band]=band_summary
        summary[group]=metrics
    write_json(directory/'decision.json',{'scope':'Complete direct checkpoint paired word/voice and measured waveform packet-phase comparison with original source. Acoustic diagnostics do not replace listener or strict stock-relative qualification.',
        'registration_sha256':digest(root/'registration.json'),'plan_sha256':digest(directory/'lexical/plan.json'),
        'reference_arm':direct['reference_arm'],'candidate_arm':direct['candidate_arm'],
        'speaker_sha256':digest(directory/'speaker.json'),'summary':summary,'rows':rows})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('register','capture','direct-plan','direct-score'))
    for name in ('root','fit','previous','package','upstream'):
        cli.add_argument('--'+name,type=Path,required=name=='root')
    cli.add_argument('--gpu');cli.add_argument('--memory-mib',type=int)
    cli.add_argument('--relative',default='approved-relative')
    cli.add_argument('--reference-arm',default=APPROVED);cli.add_argument('--candidate-arm',default=ARM)
    args=cli.parse_args()
    if args.mode=='register':register(args)
    elif args.mode=='capture':
        import torch
        with torch.inference_mode():capture(args)
    elif args.mode=='direct-plan':direct_plan(args.root,args.relative,args.reference_arm,args.candidate_arm)
    else:direct_score(args.root,args.relative)
