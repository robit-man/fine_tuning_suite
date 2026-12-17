"""Merge and byte-verify the selected native E2 checkpoint in the production weight ABI."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn.utils import parametrize

from audit_opening_breath import digest, read_pinned, write_json
from fit_opening_codes import reserve_device
from fit_native_e2_supervised_flow import merge
from probe_committed_native_codes import components
from probe_native_causal_decoder_batches import read_pcm
from render_native_e2_supervised_flow import PROMPT_CODES, SEED, render_condition
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets


def load(path):
    return read_pinned(path, digest(path))


def inputs(args):
    verify_manifest(args.fit / 'fit-evidence.sha256')
    verify_manifest(args.evaluation / 'render-evidence.sha256')
    qualification = load(args.evaluation / 'qualification-contract.json')
    evaluated = load(args.evaluation / qualification['arm'] / 'summary.json')
    fit = read_pinned(args.fit / 'fit/contract.json', qualification['fit_contract_sha256'])
    checkpoint = args.fit / 'fit' / qualification['checkpoint_file']
    if digest(checkpoint) != evaluated['checkpoint_sha256']:
        raise ValueError('Selected package checkpoint differs from actual audition render')
    if digest(args.fit / 'registration.json') != qualification['fit_registration_sha256']:
        raise ValueError('Selected acoustic training registration changed')
    audit = read_pinned(args.audit, fit['audit_sha256'])
    if _verified_sources(args.upstream, audit['source_revision']) != audit['upstream_sources']:
        raise ValueError('Original native engine source changed')
    verify_speech_assets(args.model, audit)
    reserve_device(args.gpu, args.memory_mib)
    return qualification, evaluated, fit, checkpoint, audit


def pack(args):
    _, _, fit, checkpoint, audit = inputs(args)
    args.out.mkdir(exist_ok=True)
    weight_dir = args.out / 'model'
    weight_dir.mkdir()
    for directory in args.model.iterdir():
        if directory.name != 'e2':
            (weight_dir / directory.name).symlink_to(directory.resolve(), target_is_directory=directory.is_dir())
    (weight_dir / 'e2').mkdir()
    for file in (args.model / 'e2').iterdir():
        if file.name != 'model.safetensors':
            (weight_dir / 'e2' / file.name).symlink_to(file.resolve())
    original = args.model / 'e2/model.safetensors'
    dest = weight_dir / 'e2/model.safetensors'
    # Use the normal native module allocation and original inference merge. CUDA
    # chooses a different GEMM kernel for some standalone matrix allocations.
    # Export the actual merged module state rather than recomputing the product.
    os.environ.update(SOPHON_MODEL_DIR=str(args.model), S220_NT='2', S220_HIFT_FOLD='1',
        S220_E2B_ALL='1', E2V2_KVC='1', E2V2_CFG='0', E2V2_OUT_GAIN='0.5',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    torch.manual_seed(SEED)
    sys.path.insert(0, str(args.upstream))
    sys.path.insert(0, str(args.upstream / 'sophon_expressive'))
    import engine220
    from sophon_expressive.e2_model import load_all
    adapter, decoder, aff, hift, config = load_all('cuda')
    if config['soft_g'] != 0:
        raise ValueError('Production package changed native hard speech-code path')
    decoder.inference_cfg_rate = 0.
    for module in hift.modules():
        if parametrize.is_parametrized(module, 'weight'):
            parametrize.remove_parametrizations(module, 'weight')
    merge(decoder.estimator, checkpoint)
    state = load_file(original, device='cpu')
    changed = []
    for path in fit['layers']:
        key = 'decoder.estimator.' + path + '.weight'
        value = decoder.estimator.get_submodule(path).weight.detach().cpu().contiguous()
        if value.shape != state[key].shape or value.dtype != state[key].dtype or not torch.isfinite(value).all():
            raise ValueError(f'Invalid native E2 update for {path}')
        if torch.equal(value, state[key]):
            raise ValueError(f'Expected a nonzero learned update for {path}')
        state[key] = value
        changed.append(key)
    with safe_open(original, framework='pt', device='cpu') as source:
        metadata = source.metadata()
    save_file(state, str(dest), metadata=metadata)
    with safe_open(original, framework='pt', device='cpu') as old, safe_open(dest, framework='pt', device='cpu') as new:
        if old.keys() != new.keys() or old.metadata() != new.metadata():
            raise ValueError('Packaged model changed the original tensor inventory or metadata')
        actual_changed = []
        for key in old.keys():
            a, b = old.get_tensor(key), new.get_tensor(key)
            if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(b, state[key]):
                raise ValueError(f'Package bytes do not reproduce the merged tensor {key}')
            if not torch.equal(a, b):
                actual_changed.append(key)
        if set(actual_changed) != set(changed):
            raise ValueError('Unexpected native package tensor changes')
    write_json(args.out / 'package.json', {
        'scope': 'Exact selected full-strength original native runtime module merge into the float32 production tensor ABI.',
        'checkpoint_sha256': digest(checkpoint), 'source_revision': audit['source_revision'],
        'original': {'bytes': original.stat().st_size, 'sha256': digest(original)},
        'merged': {'bytes': dest.stat().st_size, 'sha256': digest(dest)},
        'changed_tensors': sorted(changed), 'total_tensors': len(state),
        'unchanged_tensors': len(state) - len(changed), 'audit_sha256': digest(args.audit)})
    write_json(args.out / 'pack-ready.json', {'pid': os.getpid(), 'gpu': args.gpu, 'packed_sha256': digest(dest)})
    print(f'packed {len(changed)} changed tensors, {dest.stat().st_size} bytes', flush=True)


def verify(args):
    qualification, evaluated, _, checkpoint, _ = inputs(args)
    weight_dir = args.out / 'model'
    record = load(args.out / 'package.json')
    if record['checkpoint_sha256'] != digest(checkpoint) or record['merged']['sha256'] != digest(weight_dir / 'e2/model.safetensors'):
        raise ValueError('Selected runtime-merged weight package changed')
    write_json(args.out / 'verify-ready.json', {'pid': os.getpid(), 'gpu': args.gpu})
    registration = read_pinned(args.evaluation / 'registration.json', qualification['evaluation_registration_sha256'])
    matches = {row['id']: row for row in evaluated['rows']}
    if set(matches) != {row['id'] for row in registration['rows']}:
        raise ValueError('Actual selected checkpoint render is incomplete')
    os.environ.update(SOPHON_MODEL_DIR=str(weight_dir), S220_NT='2', S220_HIFT_FOLD='1',
        S220_E2B_ALL='1', E2V2_KVC='1', E2V2_CFG='0', E2V2_OUT_GAIN='0.5',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    torch.manual_seed(SEED)
    sys.path.insert(0, str(args.upstream))
    sys.path.insert(0, str(args.upstream / 'sophon_expressive'))
    import engine220 as engine
    from sophon_expressive.e2_model import load_all
    adapter, decoder, aff, hift, config = load_all('cuda')
    if config['soft_g'] != 0:
        raise ValueError('Production package changed native hard speech-code path')
    decoder.inference_cfg_rate = 0.
    for module in hift.modules():
        if parametrize.is_parametrized(module, 'weight'):
            parametrize.remove_parametrizations(module, 'weight')
    voice = load_file(weight_dir / 'voices/chelsie.safetensors', device='cuda')
    core = SimpleNamespace(m2=adapter, dec=decoder, aff=aff, hift=hift, pool=[],
        prompts={key: (voice[f'prompt_mu.{key}'], voice[f'prompt_mel.{key}']) for key in ('en', 'zh', 'ja')},
        spk={key: voice[f'spk.{key}'].float() for key in ('en', 'zh', 'ja')})
    default_prompt, default_speaker = core.prompts['en'], core.spk['en']
    if not hasattr(engine._ES.Stream, 'gen0'):
        engine._ES.Stream.gen0 = engine._ES.Stream.gen
    engine.EN.E2Batch.BK = (1, 2, 4, 8, 16)
    core.eb = engine.EN.E2Batch(core)
    prompts = {}
    comparisons = []
    for row in registration['rows']:
        expected = matches[row['id']]
        core.prompts['en'], core.spk['en'] = default_prompt, default_speaker
        if row['mode'] == 'same-voice':
            if digest(Path(row['target_file'])) != row['target_sha256'] or digest(Path(row['prompt']['file'])) != row['prompt']['sha256']:
                raise ValueError('Frozen same-voice verification input changed')
            pin = row['prompt']['sha256']
            if pin not in prompts:
                prompt = load_file(row['prompt']['file'], device='cuda')
                mu = adapter.pla(adapter.emb(prompt['codes'][..., :PROMPT_CODES].long()))
                mu = mu.repeat_interleave(2, dim=1).transpose(1, 2).float().contiguous()
                prompts[pin] = ((mu, prompt['mel'][..., :PROMPT_CODES*2].float().contiguous()), prompt['embedding'].float())
            core.prompts['en'], core.spk['en'] = prompts[pin]
            codes = load_file(row['target_file'], device='cuda')['codes'].long()
            condition = adapter.pla(adapter.emb(codes)).repeat_interleave(2, dim=1).transpose(1, 2).float()
        elif row['mode'] == 'default-code':
            if digest(Path(row['feature'])) != row['feature_sha256']:
                raise ValueError('Frozen default-voice verification code input changed')
            codes = load_file(row['feature'], device='cuda')['speech_token'].long()
            condition = adapter.pla(adapter.emb(codes)).repeat_interleave(2, dim=1).transpose(1, 2).float()
        else:
            if digest(Path(row['frames'])) != row['frames_sha256']:
                raise ValueError('Frozen native Talker history changed')
            frames = load_file(row['frames'], device='cuda')['frames']
            _, condition, _ = components(engine, core, frames, row['adapter_plans'])
        pcm, mel, _ = render_condition(engine, core, condition)
        path = Path(expected['file'])
        if digest(path) != expected['sha256']:
            raise ValueError('Actual selected audition waveform changed')
        exact = pcm == read_pcm(path)
        expected_mel = Path(expected['mel_file'])
        if digest(expected_mel) != expected['mel_sha256']:
            raise ValueError('Actual selected audition feature changed')
        mel_exact = torch.equal(mel, load_file(expected_mel)['mel'])
        comparisons.append({'id': row['id'], 'group': row['group'], 'partition': row['partition'],
                            'expected_sha256': expected['sha256'], 'pcm_exact': exact,
                            'mel_exact': mel_exact, 'samples': len(pcm) // 2})
        print(f'verify {len(comparisons)}/{len(matches)} {row["id"]} pcm={exact} mel={mel_exact}', flush=True)
    write_json(args.out / 'replay-verification.json', {
        'scope': 'Original-level full selected 280-case native PCM and mel replay directly from merged production weights, no runtime LoRA application.',
        'package_sha256': digest(args.out / 'package.json'), 'evaluation_render_sha256': digest(args.evaluation / 'render-evidence.sha256'),
        'cases': len(comparisons), 'exact_pcm': sum(row['pcm_exact'] for row in comparisons),
        'exact_mel': sum(row['mel_exact'] for row in comparisons), 'rows': comparisons})
    if not all(row['pcm_exact'] and row['mel_exact'] for row in comparisons):
        raise ValueError('Merged native package differs from selected checkpoint actual PCM/mel evidence')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('fit', 'evaluation', 'model', 'audit', 'upstream', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--memory-mib', type=int, required=True)
    parser.add_argument('mode', choices=('pack', 'verify'))
    args = parser.parse_args()
    with torch.inference_mode():
        pack(args) if args.mode == 'pack' else verify(args)
