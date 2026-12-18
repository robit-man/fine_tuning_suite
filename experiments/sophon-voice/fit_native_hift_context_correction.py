"""Fit a causal acoustic residual from measured native input features on CPU."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import random

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from score_e2_word_progress import verify_manifest
from training_suite.training.sophon_voice.native_hift_context import NativeHiFTContextCorrection


GEOMETRY = {'packet_frames': 16, 'decoder_past_frames': 40, 'pitch_right_frames': 3, 'conv_right_frames': 4}
MODEL = {'channels': 80, 'corrected_channels': 7, 'history': 16, 'width': 48}
STRENGTHS = {'quarter-context': .25, 'half-context': .5}
SEED = 74181


def register(args):
    verify_manifest(args.capture / 'evidence.sha256')
    target_file = args.capture / 'targets.json'
    supervision = read_pinned(target_file, digest(target_file))
    roster = read_pinned(args.roster, supervision['registration_sha256'])
    rows = roster['rows']
    target_rows = {row['id']: row for row in supervision['rows']}
    if (len(target_rows) != len(rows) or {row['id'] for row in rows} != target_rows.keys()
            or any(row['partition'] != 'fit' for row in rows)):
        raise ValueError('Causal native acoustic fitting requires the complete fitting-only feature capture')
    if sum(frequency <= 300. for frequency in supervision['centers_hz']) != MODEL['corrected_channels']:
        raise ValueError('Native measured low-band feature geometry changed')
    for row in rows:
        target = target_rows[row['id']]
        if any(row[key] != target[key] for key in ('source_sha256', 'kind', 'mode')):
            raise ValueError('Original native source feature identity changed')
    args.out.mkdir(mode=0o700, exist_ok=True)
    plan = {'scope': 'Learn a content-dependent causal mel correction from the actual native 8+8/4+12 overlap targets. '
                     'The measured source-concordant low seven channels are the target; every high channel is preserved. '
                     'The original HiFT input convolution and F0 predictor remain frozen. '
                     'Balance source cohorts and exact native rehearsal with equal total weight. '
                     'Train on actual original streaming decoder window spans, using no additional future frames. '
                     'Evaluate quarter and half correction strength on actual original native PCM before independent qualification.',
            'source_capture': str(args.capture), 'source_evidence_sha256': digest(args.capture / 'evidence.sha256'),
            'source_roster': str(args.roster), 'source_roster_sha256': digest(args.roster),
            'targets_sha256': digest(target_file), 'geometry': GEOMETRY, 'model': MODEL, 'strengths': STRENGTHS,
            'seed': SEED, 'learning_rate': .002, 'batch_size': 8, 'epochs': args.epochs,
            'rows': rows, 'counts': dict(Counter(row['kind'] for row in rows))}
    write_json(args.out / 'registration.json', plan)
    print({'cases': len(rows), 'cohorts': plan['counts'], 'epochs': plan['epochs'], 'strengths': STRENGTHS}, flush=True)


def window_spans(frames, geometry):
    packet = geometry['packet_frames']
    for start in range(0, frames, packet):
        prefix = min(start + packet, frames)
        stop = prefix if prefix == frames else prefix - geometry['pitch_right_frames']
        yield max(0, start - geometry['decoder_past_frames']), stop


def read_examples(plan):
    capture = Path(plan['source_capture'])
    verify_manifest(capture / 'evidence.sha256')
    if digest(capture / 'evidence.sha256') != plan['source_evidence_sha256']:
        raise ValueError('Native feature capture evidence changed')
    targets = read_pinned(capture / 'targets.json', plan['targets_sha256'])
    targets = {row['id']: row for row in targets['rows']}
    cohort_sizes = Counter(row['kind'] for row in plan['rows'])
    source_kinds = {row['kind'] for row in plan['rows'] if row['mode'] == 'same-voice'}
    rehearsal_kinds = cohort_sizes.keys() - source_kinds
    examples = []
    for row in plan['rows']:
        target = targets[row['id']]
        path = Path(target['file'])
        if digest(path) != target['sha256'] or row['source_sha256'] != target['source_sha256']:
            raise ValueError(f'Actual native fitting feature changed: {row["id"]}')
        data = load_file(path, device='cpu')
        mel, desired = data['approved'].float(), data['source-concordant-300'].float()
        count = plan['model']['corrected_channels']
        if (mel.shape != desired.shape or mel.shape[:2] != (1, plan['model']['channels'])
                or not torch.isfinite(mel).all() or not torch.isfinite(desired).all()
                or not torch.equal(mel[:, count:], desired[:, count:])):
            raise ValueError('Authentic target altered native mel geometry or protected channels')
        delta = (desired[:, :count] - mel[:, :count]).squeeze(0)
        if row['mode'] != 'same-voice' and torch.count_nonzero(delta):
            raise ValueError('Exact original native rehearsal target changed')
        frames = mel.shape[-1]
        spans = list(window_spans(frames, plan['geometry']))
        coverage = torch.zeros(frames)
        for start, stop in spans:
            coverage[start:stop] += 1
        if not torch.all(coverage > 0):
            raise ValueError('Native decoder window spans lost speech frames')
        kinds = source_kinds if row['mode'] == 'same-voice' else rehearsal_kinds
        weight = .5 / (len(kinds) * cohort_sizes[row['kind']])
        examples.append({'id': row['id'], 'kind': row['kind'], 'mode': row['mode'], 'mel': mel.squeeze(0),
                         'delta': delta, 'spans': spans, 'frame_weights': 1. / (frames * coverage), 'weight': weight})
    return examples


def collate(examples, count):
    inputs, deltas, weights = [], [], []
    lengths = [stop - start for item in examples for start, stop in item['spans']]
    longest = max(lengths)
    for item in examples:
        for start, stop in item['spans']:
            pad = longest - (stop - start)
            inputs.append(F.pad(item['mel'][:, start:stop], (0, pad)))
            deltas.append(F.pad(item['delta'][:, start:stop], (0, pad)))
            weights.append(F.pad(item['frame_weights'][start:stop], (0, pad)) * item['weight'] * count)
    return torch.stack(inputs), torch.stack(deltas), torch.stack(weights)


@torch.no_grad()
def evaluate(model, examples):
    model.eval()
    rows = []
    for item in examples:
        x, target, frame_weights = collate([item], 1)
        # Undo the group weight to report a per-utterance result on the native
        # repeated windows with each distinct original frame weighted once.
        frame_weights /= item['weight']
        delta = model(x)
        baseline = float((target.square().mean(dim=1) * frame_weights).sum())
        loss = float(((delta - target).square().mean(dim=1) * frame_weights).sum())
        rehearsal = float((delta.square().mean(dim=1) * frame_weights).sum())
        rows.append({'id': item['id'], 'kind': item['kind'], 'mode': item['mode'],
                     'baseline_target_mse': baseline, 'predicted_target_mse': loss, 'correction_mse': rehearsal,
                     'max_abs_correction': float(delta.abs().max())})
    groups = defaultdict(list)
    for row in rows:
        groups[row['kind']].append(row)
    summary = {kind: {'cases': len(group), 'target_mse_before': sum(row['baseline_target_mse'] for row in group) / len(group),
                      'target_mse_after': sum(row['predicted_target_mse'] for row in group) / len(group),
                      'correction_mse': sum(row['correction_mse'] for row in group) / len(group)} for kind, group in groups.items()}
    return rows, summary


def fit(args):
    plan = read_pinned(args.out / 'registration.json', args.plan_sha256)
    read_pinned(Path(plan['source_roster']), plan['source_roster_sha256'])
    torch.manual_seed(plan['seed'])
    torch.set_num_threads(args.threads)
    generator = random.Random(plan['seed'])
    examples = read_examples(plan)
    model = NativeHiFTContextCorrection(**plan['model'])
    # Normalize only on original fitting mel features, before any optimizer
    # updates. All proposed future playback and held cases remain excluded.
    count = sum(item['mel'].shape[-1] for item in examples)
    total = torch.stack([item['mel'].double().sum(-1) for item in examples]).sum(0)
    square = torch.stack([item['mel'].double().square().sum(-1) for item in examples]).sum(0)
    with torch.no_grad():
        model.mean.copy_((total / count).float()[None, :, None])
        model.scale.copy_((square / count - (total / count).square()).clamp_min(1e-6).sqrt().float()[None, :, None])
    x, target, weight = collate(examples[:1], 1)
    with torch.no_grad():
        if not torch.equal(model.corrected(x, 1.), x):
            raise ValueError('Zero-start causal native acoustic residual is not exact')
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan['learning_rate'], weight_decay=.0001)
    history = []
    update = 0
    for epoch in range(plan['epochs']):
        order = list(range(len(examples)));generator.shuffle(order)
        model.train()
        losses = []
        for start in range(0, len(order), plan['batch_size']):
            batch = [examples[index] for index in order[start:start + plan['batch_size']]]
            x, target, weight = collate(batch, len(examples))
            output = model(x)
            error = ((output - target).square().mean(dim=1) * weight).sum() / len(batch)
            transition = ((torch.diff(output, dim=-1) - torch.diff(target, dim=-1)).square().mean(dim=1)
                          * weight[:, 1:] * (weight[:, :-1] > 0)).sum() / len(batch)
            loss = error + .25 * transition
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if update == 0 and not float(norm) > 0:
                raise ValueError('Actual source correction produced no learned gradient')
            optimizer.step();update += 1;losses.append(float(loss.detach()))
        history.append({'epoch': epoch + 1, 'updates': update, 'mean_loss': sum(losses) / len(losses)})
        print(f'epoch {epoch+1}/{plan["epochs"]} updates={update} loss={history[-1]["mean_loss"]:.8f}', flush=True)
    rows, summary = evaluate(model, examples)
    checkpoint = args.out / 'context-correction.safetensors'
    save_file({name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()}, str(checkpoint))
    write_json(args.out / 'fit.json', {'scope': plan['scope'], 'registration_sha256': args.plan_sha256,
        'checkpoint_sha256': digest(checkpoint), 'training_cases': len(examples), 'optimizer_updates': update,
        'model': plan['model'], 'strengths': plan['strengths'], 'geometry': plan['geometry'],
        'history': history, 'summary': summary, 'rows': rows})
    print(summary, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'fit'))
    for name in ('capture', 'roster', 'out'):
        cli.add_argument('--' + name, type=Path, required=name == 'out')
    cli.add_argument('--epochs', type=int, default=24)
    cli.add_argument('--threads', type=int, default=2)
    cli.add_argument('--plan-sha256')
    args = cli.parse_args()
    (register if args.mode == 'register' else fit)(args)
