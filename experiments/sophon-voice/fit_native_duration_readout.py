"""Fit a shared conditional Talker duration readout to admitted native trajectories."""

from argparse import ArgumentParser
from collections import Counter
import importlib
import json
from pathlib import Path
from random import Random
import sys

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.training.sophon_voice.advance import expected_advance
from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.duration_readout import DurationReadout, clock_features, duration_distribution
from training_suite.training.sophon_voice.talker import refine_from_zero, teacher_forced_frames


def admitted_rows(capture, cursor):
    summary = read_pinned(capture/'summary.json', cursor['capture_sha256'])
    rows = {row['id']: row for row in summary['rows']}
    targets = []
    for item in cursor['rows']:
        if not item['reachable'] or not item['matched_acoustic_admission'] or item['route'] != 'native-refined':
            continue
        row = rows[item['id']]
        take = row['grades'][item['grade']]
        if row['partition'] != 'fit' or take['status'] != 'captured':
            raise ValueError('Shared duration fit received a non-fitting or uncaptured example')
        feature = capture/take['frame_file']
        if digest(feature) != take['frame_sha256'] or take['frame_sha256'] != item['feature_sha256']:
            raise ValueError('Admitted native duration teacher changed')
        targets.append((row, item, feature))
    return targets


def decode_teacher(model, spec, frames, memory, clock, cursors, condition, device):
    teacher = torch.cat((frames, frames[-1:]))
    with torch.no_grad():
        return teacher_forced_frames(
            model, memory[None], torch.zeros((1, len(memory)), dtype=torch.bool, device=device),
            torch.tensor([clock['text_context_length']], device=device), teacher[None],
            torch.ones((1, len(teacher)), dtype=torch.bool, device=device), cursors[None],
            torch.tensor([clock['register']], device=device), spec.sinus(len(teacher), model.bos.numel(), device),
            lookahead=spec.LA,
            condition=condition.to(device).float()[None] if condition is not None else None,
        )


def encode(model, spec, entry, styles, device, *, include_frames=False):
    row, item, feature = entry
    source = Path(row['native_latent'])
    if digest(source) != row['native_latent_sha256']:
        raise ValueError('Native source latent changed after capture')
    meta = read_pinned(source.with_suffix('.json'), row['native_meta_sha256'])
    memory_file = load_file(source)
    fitted = load_file(feature)
    frames = fitted['frames'].to(device, dtype=torch.float32)
    memory = memory_file['text_memory'].to(device, dtype=torch.float32)
    clock = meta['text_alignment']
    tokens = len(clock['token_ids'])
    cursors = torch.cat((fitted['target_cursors'], torch.tensor([tokens-1]))).to(device)
    if len(frames)+1 != len(cursors) or len(cursors) != len(item['progress']):
        raise ValueError('Native cursor and frame geometry changed')
    progress = torch.tensor(item['progress'], device=device, dtype=torch.float32)
    stalls = [0]
    for previous, current in zip(cursors[:-1], cursors[1:], strict=True):
        stalls.append(stalls[-1]+1 if previous == current else 0)
    state = clock_features(progress, cursors, torch.tensor(stalls, device=device), torch.tensor(tokens, device=device), 20)
    control = torch.zeros(len(cursors), len(styles), device=device)
    grade = item['grade'].split('-', 1)[0]
    control[:, styles.index(row['style'])] = {'light': .5, 'strong': 1.}[grade]
    decoded = decode_teacher(model, spec, frames, memory, clock, cursors, memory_file.get('text_condition'), device)
    advance, stop = decoded.advance_logits[0], decoded.stop_logits[0]
    desired = torch.tensor(item['advance'], device=device, dtype=torch.float32)
    terminal_steps = torch.nonzero(cursors == tokens-1, as_tuple=True)[0]
    if not len(terminal_steps) or len(terminal_steps) > 2:
        raise ValueError('Admitted trajectory violates the original native terminal tail')
    # The engine sets tend on the preceding step when it first reaches the
    # terminal cursor. On the second terminal step, tail=2 forces stopping.
    tail_forced = torch.zeros_like(cursors, dtype=torch.bool)
    tail_forced[terminal_steps[1:]] = True
    target_distribution = duration_distribution(advance[:-1], desired)
    sample = {'id': item['id'], 'style': row['style'], 'grade': grade, 'hidden': decoded.hidden[0].float().detach(),
            'state': state, 'control': control, 'advance': advance.detach(), 'stop': stop.detach(),
            'target_advance': desired, 'target_distribution': target_distribution,
            'target_progress': progress[1:], 'cursors': cursors, 'tokens': tokens, 'tail_forced': tail_forced}
    if include_frames:
        with torch.no_grad():
            native = refine_from_zero(model.fm, decoded.hidden[0, :-1], decoded.base_frames[0, :-1], steps=spec.FNSTEP)
        sample.update(native_frames=native, target_frames=frames, target_codes=fitted['target_codes'].to(device),
                      target_residual=fitted['target_residual'].to(device))
    return sample


def objective(readout, sample):
    advance, stop = readout(sample['hidden'], sample['state'], sample['control'], sample['advance'], sample['stop'])
    predicted = expected_advance(advance[:-1])
    progress = predicted.cumsum(0)
    probability = F.kl_div(advance[:-1].log_softmax(-1), sample['target_distribution'], reduction='batchmean', log_target=True)
    step_loss = F.smooth_l1_loss(predicted, sample['target_advance'])
    clock_loss = F.smooth_l1_loss(progress, sample['target_progress'])
    terminal = sample['cursors'] == sample['tokens']-1
    end = torch.zeros_like(stop)
    end[-1] = 1.
    learned_stop = terminal & ~sample['tail_forced']
    stop_loss = F.binary_cross_entropy_with_logits(stop[learned_stop], end[learned_stop])
    native_stop = terminal & ((stop > 0) | sample['tail_forced'])
    loss = probability + .5*step_loss + .5*clock_loss + .25*stop_loss
    return loss, {'loss': loss, 'distribution_kl': probability, 'advance_mae': (predicted-sample['target_advance']).abs().mean(),
                  'progress_mae': (progress-sample['target_progress']).abs().mean(),
                  'teacher_cursor_agreement': (progress.long().clamp_max(sample['tokens']-1) == sample['cursors'][1:]).float().mean(),
                  'native_terminal_correct': (native_stop == end.bool()).all().float(),
                  'learned_terminal_loss': stop_loss}


@torch.no_grad()
def evaluate(readout, samples):
    results = []
    for sample in samples:
        _, terms = objective(readout, sample)
        neutral = torch.zeros_like(sample['control'])
        a, s = readout(sample['hidden'], sample['state'], neutral, sample['advance'], sample['stop'])
        results.append({'id': sample['id'], 'style': sample['style'], 'grade': sample['grade'],
                        'frames': len(sample['target_advance']),
                        'neutral_logits_exact': torch.equal(a, sample['advance']) and torch.equal(s, sample['stop']),
                        **{name: float(value) for name, value in terms.items()}})
    return results


def load_talker(args, cursor):
    audit = read_pinned(args.audit, args.audit_sha256)
    source = args.upstream/'sophon_expressive'
    if (_verified_sources(args.upstream, audit['source_revision']) != audit['upstream_sources']
            or digest(source/'talker220_engine.py') != cursor['engine_sha256']):
        raise ValueError('Native duration readout requires its audited engine')
    model_path = args.model/'talker220/model.safetensors'
    if digest(model_path) != audit['assets']['talker220/model.safetensors']['sha256']:
        raise ValueError('Native duration readout requires the audited Talker weights')
    # The original compiled text memory is captured already. This controlled
    # component fit needs no new token embedding table or acoustic renderer.
    sys.path.insert(0, str(source))
    spec = importlib.import_module('talker220_model')
    if Path(spec.__file__).resolve().parent != source.resolve():
        raise ValueError('Imported Talker is outside the audited source')
    model = spec.S220(torch.empty(0, spec.D_TXT, dtype=torch.bfloat16))
    incompatible = model.load_state_dict(load_file(model_path), strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError(f'Unexpected native Talker weight inventory: {incompatible}')
    model.eval().requires_grad_(False)
    return model, spec, audit


def fit(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    cursor = read_pinned(args.cursor, args.cursor_sha256)
    profile = read_pinned(args.profile, args.profile_sha256)
    styles = sorted(profile['commands'])
    entries = admitted_rows(args.capture, cursor)
    if not entries:
        raise ValueError('No acoustically admitted native duration trajectories')
    model, spec, audit = load_talker(args, cursor)
    device = torch.device('cpu')
    samples = []
    for index, entry in enumerate(entries, 1):
        samples.append(encode(model, spec, entry, styles, device))
        print(f'encode {index}/{len(entries)} {entry[1]["id"]} {entry[1]["grade"]}', flush=True)
    del model
    readout = DurationReadout(spec.d, len(styles), args.rank, spec.NADV)
    before = evaluate(readout, samples)
    optimizer = torch.optim.AdamW(readout.parameters(), lr=args.rate, weight_decay=.01)
    random = Random(args.seed)
    exposures = Counter()
    for step in range(args.updates):
        if step % len(samples) == 0:
            random.shuffle(samples)
        sample = samples[step % len(samples)]
        optimizer.zero_grad()
        loss, _ = objective(readout, sample)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(readout.parameters(), 1.)
        optimizer.step()
        exposures[(sample['id'], sample['grade'])] += 1
        if step == 0 or (step + 1) % 20 == 0:
            print(f'update {step+1}/{args.updates} loss={float(loss):.6f}', flush=True)
    after = evaluate(readout, samples)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    checkpoint = args.out/'readout.safetensors'
    save_file(readout.state_dict(), str(checkpoint))
    coverage = Counter((sample['style'], sample['grade']) for sample in samples)
    summary = {'scope': 'Internal fitting-only CPU float32 teacher-forced native Talker readout. Original audited frozen weights and actual reconstructed target frames, source text memory, continuous cursor and matched acoustic gates. No inference from held scripts or target-free generation.',
               'audit_sha256': args.audit_sha256, 'cursor_sha256': args.cursor_sha256, 'profile_sha256': args.profile_sha256,
               'device': 'cpu', 'precision': 'float32', 'styles': styles, 'rank': args.rank, 'updates': args.updates,
               'coverage': [{'style': style, 'grade': grade, 'cases': count} for (style, grade), count in sorted(coverage.items())],
               'exposures': [{'id': key, 'grade': grade, 'updates': count} for (key, grade), count in sorted(exposures.items())],
               'before': before, 'after': after, 'checkpoint_sha256': digest(checkpoint)}
    write_json(args.out/'fit.json', summary)
    print(json.dumps({'cases': len(samples), 'styles': len(coverage),
                      'mean_progress_before': sum(row['progress_mae'] for row in before)/len(before),
                      'mean_progress_after': sum(row['progress_mae'] for row in after)/len(after),
                      'neutral_exact': sum(row['neutral_logits_exact'] for row in after)}), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('capture', 'cursor', 'profile', 'audit', 'model', 'upstream', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    for name in ('cursor-sha256', 'profile-sha256', 'audit-sha256'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--rank', type=int, default=24)
    parser.add_argument('--updates', type=int, default=160)
    parser.add_argument('--rate', type=float, default=.003)
    parser.add_argument('--seed', type=int, default=20261217)
    parser.add_argument('--threads', type=int, default=2)
    fit(parser.parse_args())
