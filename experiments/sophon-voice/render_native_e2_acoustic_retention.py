"""Replay the fixed native acoustic-retention checkpoints on the exact original evaluation panel."""

from argparse import ArgumentParser
from pathlib import Path
import os
import sys
from time import perf_counter
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file
from torch.nn.utils import parametrize

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_e2_supervised_flow import merge
from fit_opening_codes import reserve_device
from probe_committed_native_codes import components
from render_native_e2_supervised_flow import PROMPT_CODES, SEED, render_condition
from reuse_e2_flow_baseline import reuse
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav


def load(path):
    return read_pinned(path, digest(path))


def register(fit, previous, out, arm):
    registration = load(previous / 'registration.json')
    trained = load(fit / 'registration.json')
    contract = load(fit / 'fit/contract.json')
    if (trained['dataset_sha256'] != registration['dataset_sha256']
            or contract['registration_sha256'] != digest(fit / 'registration.json')):
        raise ValueError('The new acoustic train set does not match the pinned evaluation cohort')
    joint = {row['id']: row for row in trained['rows']}
    for row in registration['rows']:
        original = joint[row['id']]
        if any(original[key] != row[key] for key in ('partition', 'mode', 'text', 'source_sha256')):
            raise ValueError('Native acoustic qualification cohort changed')
        if row['mode'] == 'same-voice' and (original['target_sha256'] != row['target_sha256']
                or original['prompt']['sha256'] != row['prompt']['sha256']):
            raise ValueError('Held speech codes or enrollment changed')
        if row['mode'] == 'default-code' and original['target_sha256'] != row['feature_sha256']:
            raise ValueError('Held default native codes changed')
        if row['mode'] == 'native-history' and original['frames_sha256'] != row['frames_sha256']:
            raise ValueError('Original native history changed')
    out.mkdir(exist_ok=True)
    (out / 'registration.json').write_bytes((previous / 'registration.json').read_bytes())
    reuse(previous, out)
    updates = sum(row['partition'] == 'fit' for row in trained['rows']) * contract['epochs']
    chosen = {'midpoint': ('update-400.safetensors', 400), 'final': ('epoch-1.safetensors', updates)}[arm]
    if contract['epochs'] != 1 or not 0 < 400 < updates:
        raise ValueError('The prospective acoustic evaluation checkpoint schedule changed')
    write_json(out / 'qualification-contract.json', {
        'scope': 'Frozen prospective update 400 and completed full epoch acoustic checkpoint comparisons. All registered held internal inputs and original fit-history diagnostic controls match the prior exact baseline. ECAPA is a training teacher; CAM++ and both word clocks remain external to this fit.',
        'arm': arm, 'checkpoint_file': chosen[0], 'update': chosen[1],
        'fit_registration_sha256': digest(fit / 'registration.json'),
        'fit_contract_sha256': digest(fit / 'fit/contract.json'),
        'evaluation_registration_sha256': digest(out / 'registration.json'),
        'previous_render_evidence_sha256': digest(previous / 'render-evidence.sha256'),
        'baseline_sha256': digest(out / 'base/summary.json'),
    })


def capture(args):
    root, fit = args.root, args.fit
    registration = load(root / 'registration.json')
    selection = load(root / 'qualification-contract.json')
    fit_contract = read_pinned(fit / 'fit/contract.json', selection['fit_contract_sha256'])
    training = read_pinned(fit / 'registration.json', selection['fit_registration_sha256'])
    if (selection['evaluation_registration_sha256'] != digest(root / 'registration.json')
            or registration['dataset_sha256'] != training['dataset_sha256']
            or fit_contract['registration_sha256'] != selection['fit_registration_sha256']):
        raise ValueError('The selected acoustic checkpoint or evaluation registration changed')
    checkpoint = fit / 'fit' / selection['checkpoint_file']
    if digest(checkpoint) != args.checkpoint_sha256:
        raise ValueError('Frozen acoustic checkpoint changed')
    audit = read_pinned(args.audit, fit_contract['audit_sha256'])
    if _verified_sources(args.upstream, audit['source_revision']) != audit['upstream_sources']:
        raise ValueError('Original E2 runtime sources changed')
    verify_speech_assets(args.model, audit)
    reserve_device(args.gpu, args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model), S220_NT='2', S220_HIFT_FOLD='1',
        S220_E2B_ALL='1', E2V2_KVC='1', E2V2_CFG='0', E2V2_OUT_GAIN='0.5',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    torch.manual_seed(SEED)
    sys.path.insert(0, str(args.upstream))
    sys.path.insert(0, str(args.upstream / 'sophon_expressive'))
    import engine220 as engine
    from sophon_expressive.e2_model import load_all

    adapter, decoder, aff, hift, config = load_all('cuda')
    if config['soft_g'] != 0:
        raise ValueError('Expected original hard speech-code inference')
    decoder.inference_cfg_rate = 0.
    for module in hift.modules():
        if parametrize.is_parametrized(module, 'weight'):
            parametrize.remove_parametrizations(module, 'weight')
    merge(decoder.estimator, checkpoint)
    voice = load_file(args.model / 'voices/chelsie.safetensors', device='cuda')
    core = SimpleNamespace(m2=adapter, dec=decoder, aff=aff, hift=hift, pool=[],
                           prompts={key: (voice[f'prompt_mu.{key}'], voice[f'prompt_mel.{key}']) for key in ('en','zh','ja')},
                           spk={key: voice[f'spk.{key}'].float() for key in ('en','zh','ja')})
    default_prompt, default_speaker = core.prompts['en'], core.spk['en']
    if not hasattr(engine._ES.Stream, 'gen0'):
        engine._ES.Stream.gen0 = engine._ES.Stream.gen
    engine.EN.E2Batch.BK = (1, 2, 4, 8, 16)
    core.eb = engine.EN.E2Batch(core)
    arm = selection['arm']
    out = root / arm
    out.mkdir(mode=0o700)
    (out / 'audio').mkdir()
    (out / 'features').mkdir()
    write_json(out / 'ready.json', {'gpu': args.gpu, 'pid': os.getpid(), 'memory_mib': args.memory_mib})
    prompts, rows = {}, []
    for row in registration['rows']:
        if digest(Path(row['source'])) != row['source_sha256']:
            raise ValueError('Registered source waveform changed')
        core.prompts['en'], core.spk['en'] = default_prompt, default_speaker
        if row['mode'] == 'same-voice':
            target, ref = Path(row['target_file']), Path(row['prompt']['file'])
            if digest(target) != row['target_sha256'] or digest(ref) != row['prompt']['sha256']:
                raise ValueError('Held native codes or same-voice prompt changed')
            pin = row['prompt']['sha256']
            if pin not in prompts:
                data = load_file(ref, device='cuda')
                pm = adapter.pla(adapter.emb(data['codes'][..., :PROMPT_CODES].long()))
                pm = pm.repeat_interleave(2, dim=1).transpose(1,2).float().contiguous()
                prompts[pin] = ((pm, data['mel'][..., :PROMPT_CODES*2].float().contiguous()), data['embedding'].float())
            core.prompts['en'], core.spk['en'] = prompts[pin]
            codes = load_file(target, device='cuda')['codes'].long()
            conditioning = adapter.pla(adapter.emb(codes)).repeat_interleave(2, dim=1).transpose(1,2).float()
        elif row['mode'] == 'default-code':
            path = Path(row['feature'])
            if digest(path) != row['feature_sha256']:
                raise ValueError('Default voice speech-code feature changed')
            codes = load_file(path, device='cuda')['speech_token'].long()
            conditioning = adapter.pla(adapter.emb(codes)).repeat_interleave(2, dim=1).transpose(1,2).float()
        else:
            path = Path(row['frames'])
            if digest(path) != row['frames_sha256']:
                raise ValueError('Original committed native Talker history changed')
            frames = load_file(path, device='cuda')['frames']
            codes, conditioning, _ = components(engine, core, frames, row['adapter_plans'])
        torch.cuda.synchronize()
        start = perf_counter()
        pcm, mel, batches = render_condition(engine, core, conditioning)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        dest = out / 'audio' / f'{row["id"]}.wav'
        _wav(dest, pcm)
        features = out / 'features' / f'{row["id"]}.safetensors'
        save_file({'mel': mel.contiguous(), 'codes': codes.cpu().contiguous()}, str(features))
        rows.append({**row, 'arm': arm, 'file': str(dest), 'sha256': digest(dest), 'samples': len(pcm)//2,
                     'mel_file': str(features), 'mel_sha256': digest(features), 'vocoder_batches': batches,
                     'original_source_pcm_exact': False, 'render_s': elapsed})
        print(f'render {len(rows)}/{len(registration["rows"])} {row["group"]} {row["id"]}', flush=True)
    write_json(out / 'summary.json', {'scope': 'Actual native two-step E2 and causal HiFT replay at a frozen acoustic-retention checkpoint, exact original held input conditions.',
        'registration_sha256': digest(root / 'registration.json'), 'qualification_contract_sha256': digest(root / 'qualification-contract.json'),
        'checkpoint_sha256': args.checkpoint_sha256, 'arm': arm, 'rows': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'capture'))
    for name in ('fit','previous','out','root','audit','model','upstream'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--arm',choices=('midpoint','final'))
    cli.add_argument('--checkpoint-sha256')
    cli.add_argument('--gpu')
    cli.add_argument('--memory-mib',type=int)
    args = cli.parse_args()
    if args.mode == 'register':
        register(args.fit, args.previous, args.out, args.arm)
    else:
        with torch.inference_mode():
            capture(args)
