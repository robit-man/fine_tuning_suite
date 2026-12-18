"""Fit joint native latent and duration readouts with actual codec supervision."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from audit_opening_breath import digest, read_pinned, write_json
from audit_native_training_clock import fractional_clock
from fit_native_duration_readout import objective as duration_objective
from fit_talker_code_targets import code_margins, emit, warp_frames
from training_suite.training.sophon_voice.decoder_alignment import _load_adapter
from training_suite.training.sophon_voice.duration_readout import clock_features
from training_suite.training.sophon_voice.joint_duration_readout import JointDurationReadout


def load_samples(feedback_path, capture_root, feedback, adapter, center):
    capture = read_pinned(capture_root/'summary.json', feedback['capture_sha256'])
    originals = {row['id']: row for row in capture['rows']}
    samples = []
    for row in feedback['rows']:
        source = originals[row['id']]
        if source['partition'] != 'fit':
            raise ValueError('Joint native readout requires original fitting membership')
        feature = feedback_path.parent/row['feature']
        if digest(feature) != row['feature_sha256']:
            raise ValueError('Actual acoustic teacher feedback changed')
        sample = load_file(feature, device='cuda')
        sample.update(id=row['id'], style=row['style'], grade=row['grade'],
                      tokens=int(sample['cursors'][-1])+1, center=center)
        latent = Path(source['native_latent'])
        meta = read_pinned(latent.with_suffix('.json'), source['native_meta_sha256'])
        if digest(latent) != row['source_latent_sha256']:
            raise ValueError('Original native source frame history changed')
        clock = meta['text_alignment']
        frames = sample['source_emitted_frames']
        if len(frames) != len(clock['pre_step_cursors']) or len(frames) != len(sample['source_predicted_frames']):
            raise ValueError('Original native replay frame geometry changed')
        before = torch.tensor(fractional_clock(meta)[:-1], dtype=torch.float32, device='cuda')
        cursors = torch.tensor(clock['pre_step_cursors'], device='cuda')
        stalls = torch.tensor([item[3] for item in meta['advance_dynamics'][:len(frames)]], device='cuda')
        sample['source_state'] = clock_features(before, cursors, stalls, torch.tensor(len(clock['token_ids']), device='cuda'), 20)
        sample['source_control'] = sample['control'][:1].expand(len(frames), -1)
        plan = source['grades'][row['grade']]['plan']
        sample['aligned_hidden'] = torch.cat((warp_frames(sample['source_history_hidden'][:-1], plan['frame_map'], len(sample['target_frames'])),
                                               sample['source_history_hidden'][-1:]))

        with torch.no_grad():
            logits, source_mel, detail = emit(adapter, frames, len(sample['source_codes']))
            sample['source_gpu_code_agreement'] = int((logits.argmax(-1) == sample['source_codes']).sum())
            sample['source_codes_gpu'] = logits.argmax(-1)
            sample['source_detail'] = detail.detach()
            sample['source_mel'] = source_mel.detach()
            stock_logits, _, _ = emit(adapter, sample['source_predicted_frames'], len(sample['source_codes_gpu']))
            sample['source_stock_logprobs'] = stock_logits.log_softmax(-1).detach()
            sample['source_protected_codes'] = stock_logits.argmax(-1) == sample['source_codes_gpu']
            sample['source_required_margin'] = code_margins(stock_logits, sample['source_codes_gpu']).clamp(0., .5)
            target_logits, target_mel, _ = emit(adapter, sample['target_frames'], len(sample['target_codes']))
            sample['target_mel'] = target_mel.detach()
            sample['target_gpu_code_ceiling'] = int((target_logits.argmax(-1) == sample['target_codes']).sum())
        samples.append(sample)
    return samples


def acoustic_loss(adapter, predicted, target, codes, residual, scale, *, protected=None, mel=None, speaker_probe=None):
    logits, condition, detail = emit(adapter, predicted, len(codes))
    latent = F.smooth_l1_loss(predicted/scale, target/scale)
    lexical = F.cross_entropy(logits, codes)
    texture = F.smooth_l1_loss(detail, residual)
    loss = latent + .15*lexical + .15*texture
    terms = {'latent_loss': latent, 'codec_loss': lexical, 'residual_loss': texture,
             'code_exact': (logits.argmax(-1) == codes).sum(), 'code_total': logits.new_tensor(len(codes))}
    if mel is not None:
        level = mel.float().square().mean().sqrt().clamp_min(.1)
        acoustic = F.smooth_l1_loss(condition.float()/level, mel.float()/level)
        loss += .5*acoustic
        terms['conditioning_loss'] = acoustic
        if speaker_probe is not None:
            from fit_e2_speaker_probe import predict

            with torch.no_grad():
                expected = predict(mel.T[None].float(), speaker_probe)
            observed = predict(condition.T[None].float(), speaker_probe)
            identity = 1.-F.cosine_similarity(expected, observed).mean()
            loss += .25*identity
            terms['speaker_proxy_loss'] = identity
    if protected is not None:
        mask = protected['source_protected_codes']
        margins = code_margins(logits, codes)
        floor = protected['source_required_margin']
        margin_loss = ((floor - margins).clamp_min(0.).square() * mask).sum() / mask.sum().clamp_min(1)
        anchor = F.smooth_l1_loss(predicted/scale, protected['source_predicted_frames']/scale)
        retention = F.kl_div(logits.log_softmax(-1), protected['source_stock_logprobs'], reduction='batchmean', log_target=True)
        loss = .2*loss + anchor + .25*retention + margin_loss
        terms.update(protected_lost=((logits.argmax(-1) != codes) & mask).sum(),
                     protected_total=mask.sum(), margin_loss=margin_loss, stock_anchor_loss=anchor, stock_kl=retention)
    return loss, terms


def objective(module, adapter, sample, protect_rehearsal=False, rehearsal_weight=.5):
    duration, timing = duration_objective(module.duration, sample)
    predicted = module.frames(sample['hidden'][:-1], sample['state'][:-1], sample['control'][:-1],
                              sample['native_frames'], sample['scale'], sample['center'])
    changed, directed = acoustic_loss(adapter, predicted, sample['target_frames'], sample['target_codes'],
                                      sample['target_residual'], sample['scale'])
    original = module.frames(sample['source_history_hidden'][:-1], sample['source_state'], sample['source_control'],
                             sample['source_predicted_frames'], sample['scale'], sample['center'])
    rehearsal, retention = acoustic_loss(adapter, original, sample['source_emitted_frames'], sample['source_codes_gpu'],
                                         sample['source_detail'], sample['scale'], protected=sample if protect_rehearsal else None)
    loss = duration + changed + rehearsal_weight*rehearsal
    terms = {**{f'timing_{key}': value for key, value in timing.items()},
             **{f'directed_{key}': value for key, value in directed.items()},
             **{f'rehearsal_{key}': value for key, value in retention.items()}, 'loss': loss}
    return loss, terms


@torch.no_grad()
def evaluate(module, adapter, samples, args):
    output = []
    for sample in samples:
        _, terms = objective(module, adapter, sample, args.protect_rehearsal, args.rehearsal_weight)
        neutral = torch.zeros_like(sample['control'])
        predicted = module.frames(sample['hidden'][:-1], sample['state'][:-1], neutral[:-1],
                                  sample['native_frames'], sample['scale'], sample['center'])
        a, s = module.duration(sample['hidden'], sample['state'], neutral, sample['advance'], sample['stop'])
        exact = torch.equal(predicted, sample['native_frames']) and torch.equal(a, sample['advance']) and torch.equal(s, sample['stop'])
        output.append({'id': sample['id'], 'style': sample['style'], 'grade': sample['grade'],
                       'neutral_native_exact': exact, 'source_gpu_code_agreement': sample['source_gpu_code_agreement'],
                       'target_gpu_code_ceiling': sample['target_gpu_code_ceiling'],
                       **{key: float(value) for key, value in terms.items()}})
    return output


def fit(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError('Joint native fit requires its exact scoped GPU')
    torch.cuda.set_per_process_memory_fraction(args.memory_mib*1024**2/torch.cuda.get_device_properties(0).total_memory)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    panels = [(path, capture, read_pinned(path, pin)) for path, capture, pin in
              zip(args.feedback, args.capture, args.feedback_sha256, strict=True)]
    feedback = panels[0][2]
    profile = read_pinned(args.profile, feedback['profile_sha256'])
    audit = read_pinned(args.audit, feedback['audit_sha256'])
    if any(not panel['rows'] or panel['registered'] != len(panel['rows'])
           or panel['profile_sha256'] != feedback['profile_sha256']
           or panel['audit_sha256'] != feedback['audit_sha256'] for _, _, panel in panels):
        raise ValueError('All admitted teacher feedback must share the same original audited model and profile')
    styles = sorted(profile['commands'])
    adapter = _load_adapter(args.upstream, args.model/'e2/config.json', args.model/'e2/model.safetensors', audit, torch.device('cuda'))
    talker = args.model/'talker220/model.safetensors'
    if digest(talker) != audit['assets']['talker220/model.safetensors']['sha256']:
        raise ValueError('Native Talker normalization weights changed')
    with safe_open(talker, framework='pt', device='cpu') as weights:
        center = weights.get_tensor('mu').float().cuda()
    samples = [sample for path,capture,panel in panels for sample in load_samples(path,capture,panel,adapter,center)]
    if len({(sample['id'],sample['grade']) for sample in samples}) != len(samples):
        raise ValueError('Joint training would duplicate an original admitted grade')
    representation = audit['representation']
    module = JointDurationReadout(representation['talker_hidden_width'], representation['native_latent_width'],
                                  len(styles), args.rank, frame_context=args.frame_context).cuda()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_json(args.out/'ready.json', {'gpu': args.gpu, 'memory_mib': args.memory_mib, 'cases': len(samples)})
    before = evaluate(module, adapter, samples, args)
    optimizer = torch.optim.AdamW(module.parameters(), lr=args.rate, weight_decay=.01)
    random = Random(args.seed)
    exposures = Counter()
    for step in range(args.updates):
        if step % len(samples) == 0:
            random.shuffle(samples)
        sample = samples[step % len(samples)]
        optimizer.zero_grad()
        loss, _ = objective(module, adapter, sample, args.protect_rehearsal, args.rehearsal_weight)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite native joint objective')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.)
        optimizer.step()
        exposures[(sample['id'], sample['grade'])] += 1
        if step == 0 or (step+1) % 5 == 0:
            print(f'update {step+1}/{args.updates} {sample["id"]} {sample["grade"]} loss={float(loss.detach()):.6f}', flush=True)
    after = evaluate(module, adapter, samples, args)
    checkpoint = args.out/'joint-readout.safetensors'
    save_file({name: tensor.detach().cpu().contiguous() for name,tensor in module.state_dict().items()}, str(checkpoint))
    coverage = Counter((sample['style'], sample['grade']) for sample in samples)
    report = {'scope': 'Fitting-only joint shared duration and native latent frame residual using actual pinned CPU FP32 teacher feedback and original frozen E2 adapter on scoped CUDA. Original native history replay with active styles, neutral exact, actual target codec and mel residual supervision. Free generation and held validation separate.',
              'feedback_sha256': args.feedback_sha256[0] if len(args.feedback_sha256)==1 else args.feedback_sha256,
              'feedback_sources': [{'feedback':str(path),'capture':str(capture),'sha256':pin} for path,capture,pin in zip(args.feedback,args.capture,args.feedback_sha256,strict=True)], 'audit_sha256': feedback['audit_sha256'], 'profile_sha256': feedback['profile_sha256'],
              'gpu': args.gpu, 'memory_mib': args.memory_mib, 'styles': styles, 'rank': args.rank, 'updates': args.updates,
              'frame_context':args.frame_context, 'protect_rehearsal': args.protect_rehearsal, 'rehearsal_weight': args.rehearsal_weight,
              'coverage': [{'style': style, 'grade': grade, 'cases': count} for (style,grade), count in sorted(coverage.items())],
              'exposures': [{'id': key, 'grade': grade, 'updates': count} for (key,grade), count in sorted(exposures.items())],
              'before': before, 'after': after, 'checkpoint_sha256': digest(checkpoint)}
    write_json(args.out/'fit.json', report)
    print(json.dumps({label: {'directed_codes': sum(row['directed_code_exact'] for row in rows),
                              'directed_total': sum(row['directed_code_total'] for row in rows),
                              'rehearsal_codes': sum(row['rehearsal_code_exact'] for row in rows),
                              'rehearsal_total': sum(row['rehearsal_code_total'] for row in rows),
                              'neutral_exact': sum(row['neutral_native_exact'] for row in rows),
                              'protected_lost': sum(row.get('rehearsal_protected_lost',0) for row in rows)}
                      for label, rows in (('before',before),('after',after))}), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('profile','audit','model','upstream','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    for name in ('feedback','capture'):
        parser.add_argument('--'+name,type=Path,action='append',required=True)
    parser.add_argument('--feedback-sha256',action='append',required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--memory-mib', type=int, required=True)
    parser.add_argument('--rank', type=int, default=32)
    parser.add_argument('--rate', type=float, default=.001)
    parser.add_argument('--updates', type=int, required=True)
    parser.add_argument('--seed', type=int, default=20261217)
    parser.add_argument('--protect-rehearsal', action='store_true')
    parser.add_argument('--frame-context',action='store_true')
    parser.add_argument('--rehearsal-weight', type=float, default=.5)
    fit(parser.parse_args())
