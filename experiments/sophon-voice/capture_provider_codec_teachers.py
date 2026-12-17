"""Screen provider expression targets decoded with the original Phosphor voice prompt."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import os
import sys
import wave

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from audit_opening_breath import digest, read_pinned, write_json
from fit_opening_codes import reserve_device
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav


def load(path):
    return read_pinned(path, digest(path))


def register(args):
    admission = load(args.provider / 'training-alignment-admission.json')
    labels = read_pinned(args.provider / 'paired-acoustic-labels.json', admission['paired_features_sha256'])
    archive = load(args.causal / 'summary.json')
    native = {}
    for source in archive['archives']:
        root = Path(source['root'])
        provenance = {row['id']: row for row in load(root / 'provenance.json')['rows']}
        for row in load(root / 'capture/summary.json')['rows']:
            name = row['id']
            if name.startswith('provider-align-'):
                native[row['tagged_text']] = (root, row, provenance[name])
    by_id = {row['id']: row for row in labels['rows']}
    takes, pairs = {}, []
    for pair in admission['pairs']:
        text = pair['text']
        root, stock, origin = native[text]
        for arm in ('neutral', 'directed'):
            name = pair[arm]
            row = by_id[name]
            if (row['text'] != text or row['split'] != 'train' or not row['lexical_exact_both']
                    or row['sha256'] != pair[f'{arm}_sha256'] or row['file'] != pair[f'{arm}_file']):
                raise ValueError(f'Provider target lacks the admitted complete transcript or training provenance: {name}')
            source = args.provider / row['file']
            anchor = root / 'capture' / f'{stock["id"]}.wav'
            if digest(source) != row['sha256'] or digest(anchor) != stock['waveform_sha256']:
                raise ValueError('Provider or causal native source changed')
            item = {key: row[key] for key in ('id', 'speaker', 'text', 'script_family', 'requested_style', 'requested_strength', 'samples', 'sha256')}
            item.update(source=str(source), native_source=str(anchor), native_sha256=stock['waveform_sha256'],
                        native_clock=str(root / 'clock'), native_id=stock['id'], partition=origin['partition'],
                        family=origin['family'])
            if takes.setdefault(name, item) != item:
                raise ValueError('Inconsistent provider target registration')
        pairs.append({key: pair[key] for key in ('neutral', 'directed', 'speaker', 'script_family', 'requested_style', 'requested_strength', 'text', 'matched_onsets')})
    write_json(args.out / 'registration.json', {
        'scope': 'Admitted provider-training speech codes, reconstructed with the original native voice conditioning. Existing fit, internal and diagnostic-only partitions preserved; no benchmark clips used.',
        'provider_admission_sha256': digest(args.provider / 'training-alignment-admission.json'),
        'provider_labels_sha256': admission['paired_features_sha256'],
        'native_archive_sha256': digest(args.causal / 'mel-evidence.sha256'),
        'rows': list(takes.values()), 'pairs': pairs,
        'partitions': dict(Counter(row['partition'] for row in takes.values())),
    })


def extract_codes(path, frontend, frontend_source):
    import soundfile
    import torchaudio
    from vllm_omni.model_executor.models.cosyvoice3.utils import log_mel_spectrogram

    waveform, rate = soundfile.read(path, dtype='float32', always_2d=True)
    if waveform.shape[1] != 1 or rate != 24000 or not np.isfinite(waveform).all():
        raise ValueError('Provider target must be complete 24 kHz mono PCM')
    audio = torch.from_numpy(waveform.T.copy())
    samples = audio.shape[-1]
    signal = torchaudio.functional.resample(audio, rate, 16000)
    mel = log_mel_spectrogram(signal, n_mels=128)
    # Enrollment's minimum-duration and maximum-reference guards are irrelevant
    # to a speech-code target. Use the released tokenizer on the full source.
    fe = frontend_source._frontend(str(frontend))['tok']
    result = fe.run(None, {fe.get_inputs()[0].name: mel.numpy(), fe.get_inputs()[1].name: np.array([mel.shape[2]], dtype=np.int32)})[0]
    codes = torch.as_tensor(result.reshape(1, -1), dtype=torch.int64)
    if not codes.numel() or codes.min() < 0 or codes.max() >= 6561:
        raise ValueError('The source did not produce released native speech codes')
    if abs(samples - codes.numel() * 960) > 2880:
        raise ValueError('Speech-code target differs from full source duration by more than three frames')
    return codes, samples


def render_sequence(engine, core, codes):
    native = engine.Render(core, 'en')
    mu = core.m2.pla(core.m2.emb(codes.cuda())).repeat_interleave(2, dim=1).transpose(1, 2).float()
    native.pend = mu
    native.u = 1
    pieces, mels, batches = [], [], []
    while (block := native.take(True, 1)) is not None:
        features, final = block
        mel, = engine.e2b_all(core.eb, [(native.v2, features)])
        mels.append(mel[0].detach().float().cpu().numpy().copy())
        offset, done = native.after_mel(mel, final)
        waveform, = engine.EN._hift_batch(core.hift, [(native, offset, done)])
        pieces.append(native.after_wav(waveform, offset))
        batches.append([{'prefix_frames': native.mel_cum.shape[-1], 'start_frame': offset, 'final': done}])
    values = np.concatenate(pieces)
    if len(values) != codes.numel() * 960 or not np.isfinite(values).all():
        raise ValueError('Causal native code reconstruction changed the codec clock')
    return (np.clip(values, -1, 1) * 32767).astype('<i2').tobytes(), np.concatenate(mels, axis=1), batches


def capture(args):
    registration = load(args.root / 'registration.json')
    audit = load(args.audit)
    if _verified_sources(args.upstream, audit['source_revision']) != audit['upstream_sources']:
        raise ValueError('The original native engine changed')
    verify_speech_assets(args.model, audit)
    reserve_device(args.gpu, args.memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model), S220_NT='2', S220_HIFT_FOLD='1', S220_E2B_ALL='1',
                      E2V2_KVC='1', E2V2_CFG='0', E2V2_OUT_GAIN='0.5', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    torch.manual_seed(20261217)
    sys.path.insert(0, str(args.upstream / 'sophon_expressive'))
    import engine220 as engine
    from sophon_expressive.e2_model import load_all
    adapter, decoder, aff, hift, config = load_all('cuda')
    if config['soft_g'] != 0:
        raise ValueError('Expected original hard speech-code embedding path')
    decoder.inference_cfg_rate = 0.0
    import torch.nn.utils.parametrize as parametrize
    for module in hift.modules():
        if parametrize.is_parametrized(module, 'weight'):
            parametrize.remove_parametrizations(module, 'weight')
    prompt = load_file(str(args.model / 'voices/chelsie.safetensors'), device='cuda')
    core = SimpleNamespace(m2=adapter, dec=decoder, aff=aff, hift=hift, pool=[],
                           prompts={lang: (prompt[f'prompt_mu.{lang}'], prompt[f'prompt_mel.{lang}']) for lang in ('zh', 'en', 'ja')},
                           spk={lang: prompt[f'spk.{lang}'].float() for lang in ('zh', 'en', 'ja')})
    if not hasattr(engine._ES.Stream, "gen0"):
        engine._ES.Stream.gen0 = engine._ES.Stream.gen
    engine.EN.E2Batch.BK = (1, 2, 4, 8, 16)
    core.eb = engine.EN.E2Batch(core)
    source = args.upstream / 'e2e/plugin/sophon_realtime/clone.py'
    spec = importlib.util.spec_from_file_location('audited_sophon_clone', source)
    frontend_source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frontend_source)
    frontend_pin = digest(args.frontend / 'speech_tokenizer_v3.onnx')
    if frontend_pin != args.tokenizer_sha256:
        raise ValueError('Released provider speech tokenizer changed')
    args.out.mkdir(mode=0o700)
    (args.out / 'audio').mkdir(mode=0o700)
    (args.out / 'features').mkdir(mode=0o700)
    write_json(args.out / 'ready.json', {'pid': os.getpid(), 'gpu': args.gpu, 'memory_mib': args.memory_mib})
    accepted = []
    for index, row in enumerate(registration['rows'], 1):
        source_path = Path(row['source'])
        if digest(source_path) != row['sha256']:
            raise ValueError('Changed admitted provider source')
        name = row['id']
        try:
            codes, samples = extract_codes(source_path, args.frontend, frontend_source)
        except ValueError as error:
            accepted.append({**row, 'status': 'rejected', 'reason': str(error)})
            print(f'capture {index}/{len(registration["rows"])} {name} rejected {error}', flush=True)
            continue
        pcm, mel, batches = render_sequence(engine, core, codes)
        path = args.out / 'audio' / f'{name}.wav'
        _wav(path, pcm)
        features = args.out / 'features' / f'{name}.safetensors'
        save_file({'speech_token': codes.contiguous().cpu(), 'mel': torch.from_numpy(mel.copy())}, str(features))
        accepted.append({**row, 'status': 'captured', 'file': str(path), 'pcm_sha256': digest(path), 'pcm_samples': len(pcm)//2,
                         'codec_frames': int(codes.numel()), 'feature_file': str(features), 'feature_sha256': digest(features),
                         'source_samples': samples, 'vocoder_batches': batches})
        print(f'capture {index}/{len(registration["rows"])} {name}', flush=True)
    write_json(args.out / 'summary.json', {'scope': 'Full provider training speech codes reconstructed by original native chronological E2/HiFT with pinned baked voice only. Complete actual PCM and code/mel teachers; independent lexical, identity, and acoustic grade qualification follows.',
               'registration_sha256': digest(args.root / 'registration.json'), 'audit_sha256': digest(args.audit),
               'tokenizer_sha256': frontend_pin, 'frontend_source_sha256': digest(source), 'rows': accepted,
               'counts': dict(Counter(row['status'] for row in accepted))})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('register', 'capture'))
    parser.add_argument('--out', required=True, type=Path)
    for name in ('provider', 'causal', 'root', 'audit', 'model', 'upstream', 'frontend'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--gpu')
    parser.add_argument('--memory-mib', type=int)
    parser.add_argument('--tokenizer-sha256')
    args = parser.parse_args()
    if args.phase == 'register':
        register(args)
    else:
        with torch.inference_mode():
            capture(args)
