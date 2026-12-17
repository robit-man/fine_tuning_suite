"""Measure actual frozen Talker latent and code prediction on retimed native histories."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_duration_readout import admitted_rows, decode_teacher, encode, load_talker
from fit_talker_code_targets import emit
from prepare_talker_codec_alignment import emitted_codes
from training_suite.training.sophon_voice.decoder_alignment import _load_adapter
from training_suite.training.sophon_voice.talker import refine_from_zero


@torch.no_grad()
def compare(adapter, predicted, target, code_target, scale):
    logits, _, residual = emit(adapter, predicted, len(code_target))
    inverse_logits, _, inverse_residual = emit(adapter, target, len(code_target))
    return {'frames': len(target), 'codes': len(code_target),
            'prediction_code_exact': int((logits.argmax(-1) == code_target).sum()),
            'target_code_exact_cpu': int((inverse_logits.argmax(-1) == code_target).sum()),
            'normalized_latent_mae': float(((predicted-target)/scale).abs().mean()),
            'normalized_latent_mse': float(F.mse_loss(predicted/scale, target/scale)),
            'native_detail_mse': float(F.mse_loss(residual, inverse_residual))}


def audit(args):
    torch.set_num_threads(args.threads)
    cursor = read_pinned(args.cursor, args.cursor_sha256)
    profile = read_pinned(args.profile, args.profile_sha256)
    styles = sorted(profile['commands'])
    entries = admitted_rows(args.capture, cursor)
    if not entries:
        raise ValueError('No actual admitted native duration targets')
    model, spec, source_audit = load_talker(args, cursor)
    device = torch.device('cpu')
    adapter = _load_adapter(args.upstream, args.model/'e2/config.json', args.model/'e2/model.safetensors', source_audit, device)
    scale = model.sd.detach()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    results = []
    for index, entry in enumerate(entries, 1):
        row, item, _ = entry
        sample = encode(model, spec, entry, styles, device, include_frames=True)
        directed = compare(adapter, sample['native_frames'], sample['target_frames'], sample['target_codes'], scale)

        # Control: the same original native teacher on its own actual emitted
        # history and compiled text memory, with no requested duration change.
        source = Path(row['native_latent'])
        saved = load_file(source)
        meta = read_pinned(source.with_suffix('.json'), row['native_meta_sha256'])
        clock = meta['text_alignment']
        frames = saved['frames'].float()
        cursors = torch.tensor([*clock['pre_step_cursors'], len(clock['token_ids'])-1])
        native = decode_teacher(model, spec, frames, saved['text_memory'].float(), clock, cursors,
                                saved.get('text_condition'), device)
        with torch.no_grad():
            stock = refine_from_zero(model.fm, native.hidden[0, :-1], native.base_frames[0, :-1], steps=spec.FNSTEP)
            original_logits, _, _ = emit(adapter, frames, emitted_codes(len(frames)))
        original_labels = original_logits.argmax(-1)
        baseline = compare(adapter, stock, frames, original_labels, scale)
        features = args.out/f'{row["id"]}-{sample["grade"]}.safetensors'
        tensors = {key: value.detach().contiguous() for key, value in sample.items() if isinstance(value, torch.Tensor)}
        tensors.update(source_history_hidden=native.hidden[0].float().detach().contiguous(),
                       source_predicted_frames=stock.detach().contiguous(), source_emitted_frames=frames.contiguous(),
                       source_codes=original_labels.contiguous(), scale=scale.clone().contiguous())
        save_file(tensors, str(features))
        results.append({'id': row['id'], 'text': row['text'], 'style': row['style'], 'grade': sample['grade'],
                        'baseline': baseline, 'retimed': directed, 'feature': features.name, 'feature_sha256': digest(features),
                        'source_latent_sha256': row['native_latent_sha256'], 'target_sha256': item['feature_sha256']})
        print(f'case {index}/{len(entries)} {row["id"]} {sample["grade"]} '
              f'original {baseline["prediction_code_exact"]}/{baseline["codes"]} '
              f'retimed {directed["prediction_code_exact"]}/{directed["codes"]}', flush=True)
    totals = {name: {'codes': sum(row[name]['codes'] for row in results),
                     'prediction_code_exact': sum(row[name]['prediction_code_exact'] for row in results),
                     'target_code_exact_cpu': sum(row[name]['target_code_exact_cpu'] for row in results),
                     'mean_normalized_latent_mae': mean(row[name]['normalized_latent_mae'] for row in results)}
              for name in ('baseline','retimed')}
    report = {'scope': 'Actual original audited Talker CPU float32 teacher-forced prediction, frozen native adapter code and residual measurements on original and admitted retimed native frame history. Component diagnostic; GPU graph, free generation, and held audio qualification separate.',
              'capture_sha256': cursor['capture_sha256'], 'cursor_sha256': args.cursor_sha256, 'audit_sha256': args.audit_sha256,
              'profile_sha256': args.profile_sha256, 'device': 'cpu', 'precision': 'float32',
              'registered': len(entries), 'totals': totals, 'rows': results}
    write_json(args.out/'feedback.json', report)
    print(totals, flush=True)


if __name__ == '__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('capture','cursor','profile','audit','model','upstream','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    for name in ('cursor-sha256','profile-sha256','audit-sha256'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--threads', type=int, default=2)
    audit(parser.parse_args())
