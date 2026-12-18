"""Qualify the frozen HiFT spectral projection using the original held native panel."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import os
import sys

from audit_opening_breath import digest, read_pinned, write_json
from qualify_approved_e2_packet_phase import APPROVED, load, register as register_original_panel
from score_e2_word_progress import verify_manifest


ARM = 'approved-hift-coherent-phase'


def register(args):
    previous = load(args.previous / 'qualification-contract.json')
    verify_manifest(args.previous / 'qualification-evidence.sha256')
    verify_manifest(args.fit / 'inputs.sha256')
    verify_manifest(args.fit / 'evidence.sha256')
    completed = load(args.fit / 'fit.json')
    foundation = Path(previous['fit'])
    fit_registration = load(args.fit / 'registration.json')
    checkpoint = args.fit / 'hift-output.safetensors'
    if (completed['plan_sha256'] != digest(args.fit / 'registration.json')
            or completed['plan_sha256'] != previous['fit_registration_sha256']
            or completed['audit_sha256'] != previous['model_audit_sha256']
            or completed['checkpoint_sha256'] != digest(checkpoint)
            or not all(completed['fitting_gates'].values())
            or len(completed['before']) != len(fit_registration['rows'])
            or len(completed['after']) != len(fit_registration['rows'])):
        raise ValueError('Completed shared HiFT fit is not from the verified approved native model and fitting plan')
    # The original panel registrar independently verifies archived PCM, all held
    # split boundaries and the production weight replay. The two fitting plans
    # have the exact same registration bytes.
    register_original_panel(SimpleNamespace(root=args.root, fit=foundation,
        previous=Path(previous['previous']), package=Path(previous['package'])))
    path = args.root / 'qualification-contract.json'
    contract = load(path)
    contract.update(scope='Frozen shared native HiFT output projection on the original approved E2, stock and approved PCM retained exactly. Original held gate followed by direct approved-relative words, identity and physical packet phase.',
        arm=ARM, fit=str(args.fit), foundation_fit=str(foundation), previous=str(args.previous),
        checkpoint_file=checkpoint.name, checkpoint_sha256=digest(checkpoint),
        fit_evidence_sha256=digest(args.fit / 'evidence.sha256'))
    path.rename(args.root / 'foundation-contract.json')
    write_json(path, contract)


def capture(args):
    import torch
    from safetensors.torch import load_file
    from torch.nn.utils import parametrize
    from fit_opening_codes import reserve_device
    from probe_committed_native_codes import components
    from render_native_e2_supervised_flow import PROMPT_CODES, SEED, render_condition
    from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
    from training_suite.training.sophon_voice.latent_targets import _wav

    root = args.root
    contract = load(root / 'qualification-contract.json')
    fit, foundation = Path(contract['fit']), Path(contract['foundation_fit'])
    read_pinned(fit / 'registration.json', contract['fit_registration_sha256'])
    verify_manifest(fit / 'evidence.sha256')
    if digest(fit / 'evidence.sha256') != contract['fit_evidence_sha256']:
        raise ValueError('Completed HiFT fit receipt changed')
    checkpoint = fit / contract['checkpoint_file']
    if digest(checkpoint) != contract['checkpoint_sha256']:
        raise ValueError('Frozen HiFT projection changed')
    registration = read_pinned(root / 'registration.json', contract['evaluation_registration_sha256'])
    original = read_pinned(root / APPROVED / 'summary.json', contract['approved_sha256'])
    approved = {row['id']: row for row in original['rows']}
    model = Path((foundation / 'model.path').read_text().strip())
    audit = read_pinned(foundation / 'model-audit.json', contract['model_audit_sha256'])
    if digest(model / 'e2/model.safetensors') != contract['approved_model_sha256']:
        raise ValueError('Approved E2 weights changed')
    if _verified_sources(args.upstream, audit['source_revision']) != audit['upstream_sources']:
        raise ValueError('Approved native synthesis source changed')
    verify_speech_assets(model, audit)
    reserve_device(args.gpu, args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(model), S220_NT='2', S220_HIFT_FOLD='1',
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
    native_projection = {name: tensor.detach().clone() for name, tensor in hift.conv_post.state_dict().items()}
    trained_projection = load_file(checkpoint, device='cuda')
    hift.conv_post.load_state_dict(trained_projection, strict=True)
    voice = load_file(model / 'voices/chelsie.safetensors', device='cuda')
    core = SimpleNamespace(m2=adapter, dec=decoder, aff=aff, hift=hift, pool=[],
        prompts={key: (voice[f'prompt_mu.{key}'], voice[f'prompt_mel.{key}']) for key in ('en', 'zh', 'ja')},
        spk={key: voice[f'spk.{key}'].float() for key in ('en', 'zh', 'ja')})
    default_prompt, default_speaker = core.prompts['en'], core.spk['en']
    if not hasattr(engine._ES.Stream, 'gen0'):
        engine._ES.Stream.gen0 = engine._ES.Stream.gen
    engine.EN.E2Batch.BK = (1, 2, 4, 8, 16)
    core.eb = engine.EN.E2Batch(core)
    out = root / ARM
    out.mkdir(mode=0o700)
    (out / 'audio').mkdir()
    (out / 'features').mkdir()
    write_json(out / 'ready.json', {'gpu': args.gpu, 'pid': os.getpid(), 'memory_mib': args.memory_mib,
        'checkpoint_sha256': digest(checkpoint)})
    prompts, rows = {}, []

    def feature(path, pin, device='cuda'):
        if digest(Path(path)) != pin:
            raise ValueError('Registered native conditioning feature changed')
        return load_file(path, device=device)

    for row in registration['rows']:
        if digest(Path(row['source'])) != row['source_sha256']:
            raise ValueError('Registered native source changed')
        core.prompts['en'], core.spk['en'] = default_prompt, default_speaker
        if row['mode'] == 'same-voice':
            ref = row['prompt']
            pin = ref['sha256']
            if pin not in prompts:
                data = feature(ref['file'], pin)
                pm = adapter.pla(adapter.emb(data['codes'][..., :PROMPT_CODES].long()))
                pm = pm.repeat_interleave(2, dim=1).transpose(1, 2).float().contiguous()
                prompts[pin] = ((pm, data['mel'][..., :PROMPT_CODES * 2].float().contiguous()), data['embedding'].float())
            core.prompts['en'], core.spk['en'] = prompts[pin]
            codes = feature(row['target_file'], row['target_sha256'])['codes'].long()
        elif row['mode'] == 'default-code':
            codes = feature(row['feature'], row['feature_sha256'])['speech_token'].long()
        elif row['mode'] == 'native-history':
            frames = feature(row['frames'], row['frames_sha256'])['frames']
            codes, condition, _ = components(engine, core, frames, row['adapter_plans'])
        else:
            raise ValueError('Unknown registered native input mode')
        if row['mode'] != 'native-history':
            condition = adapter.pla(adapter.emb(codes)).repeat_interleave(2, dim=1).transpose(1, 2).float()
        old = approved[row['id']]
        # First reproduce an approved PCM from the same loaded production
        # modules, then restore the initial RNG before the candidate. This
        # verifies the effect really comes from the changed projection.
        if not rows:
            cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            hift.conv_post.load_state_dict(native_projection, strict=True)
            pcm, _, _ = render_condition(engine, core, condition)
            probe = out / 'approved-replay.wav'
            _wav(probe, pcm)
            if digest(probe) != old['sha256']:
                raise ValueError('Approved production path cannot reproduce the first frozen PCM')
            hift.conv_post.load_state_dict(trained_projection, strict=True)
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng)
            print('approved native PCM replay exact', flush=True)
        torch.cuda.synchronize()
        start = perf_counter()
        pcm, mel, batches = render_condition(engine, core, condition)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        original_features = feature(old['mel_file'], old['mel_sha256'], 'cpu')
        if (not torch.equal(mel, original_features['mel'])
                or not torch.equal(codes.cpu(), original_features['codes'])
                or old['samples'] != len(pcm) // 2
                or old['vocoder_batches'] != batches):
            raise ValueError('HiFT-only candidate changed the approved E2 mel, speech codes or PCM clock')
        target = out / 'audio' / f'{row["id"]}.wav'
        _wav(target, pcm)
        features = out / 'features' / f'{row["id"]}.safetensors'
        os.link(old['mel_file'], features)
        rows.append({**row, 'arm': ARM, 'file': str(target), 'sha256': digest(target), 'samples': len(pcm) // 2,
            'mel_file': str(features), 'mel_sha256': digest(features), 'vocoder_batches': batches,
            'original_source_pcm_exact': False, 'approved_mel_and_codes_exact': True,
            'approved_pcm_sha256': old['sha256'], 'render_s': elapsed})
        print(f'render {len(rows)}/{len(registration["rows"])} {row["group"]} {row["id"]}', flush=True)
    write_json(out / 'summary.json', {'scope': 'Actual frozen native HiFT spectral output projection with exact original approved E2 mels, codes and emitted PCM clock on all registered cases.',
        'arm': ARM, 'registration_sha256': contract['evaluation_registration_sha256'],
        'qualification_contract_sha256': digest(root / 'qualification-contract.json'),
        'checkpoint_sha256': digest(checkpoint), 'base_e2_sha256': contract['approved_model_sha256'],
        'approved_replay_sha256': digest(out / 'approved-replay.wav'), 'rows': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'capture'))
    for name in ('root', 'fit', 'previous', 'upstream'):
        cli.add_argument('--' + name, type=Path, required=name == 'root')
    cli.add_argument('--gpu')
    cli.add_argument('--memory-mib', type=int)
    args = cli.parse_args()
    if args.mode == 'register':
        register(args)
    else:
        import torch
        with torch.inference_mode():
            capture(args)
