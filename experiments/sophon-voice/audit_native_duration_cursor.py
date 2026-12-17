"""Audit whether retimed native teacher cursors admit a bounded Talker trajectory."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors import safe_open

from audit_native_training_clock import fractional_clock
from audit_opening_breath import digest, read_pinned, write_json


def trajectory(cursors, tokens, preferred, *, stall_steps=20, terminal_tail=2, advance_classes=4):
    """Find a feasible continuous clock for an integer frame trace, without forced jumps.

    The emitted sequence excludes the final stop step. Bounds leave a small
    numerical margin on the softmax expected advance and on cursor intervals.
    Feasibility is necessary for, but does not establish, free model generation.
    """
    expected = np.r_[np.asarray(cursors, dtype=np.int64), tokens - 1]
    preferred = np.asarray(preferred, dtype=np.float64)
    if (tokens < 2 or len(expected) < 2 or expected[0] != 0 or
            len(preferred) != len(expected) or not np.isfinite(preferred).all() or
            np.any(expected < 0) or np.any(expected >= tokens) or
            np.any(np.diff(expected) < 0)):
        return {'reachable': False, 'reason': 'invalid or unsupported cursor geometry'}

    spans = np.split(expected, np.flatnonzero(np.diff(expected)) + 1)
    if any(len(span) > stall_steps for span in spans[:-1]):
        return {'reachable': False, 'reason': 'would exceed native nonterminal stall limit',
                'longest_nonterminal_run': max(map(len, spans[:-1]))}
    if len(spans[-1]) > terminal_tail:
        return {'reachable': False, 'reason': 'would exceed native terminal tail',
                'terminal_emitted_frames': len(spans[-1]) - 1}

    margin = .001
    low, high = expected.astype(np.float64) + margin, expected.astype(np.float64) + 1 - margin
    low[0] = high[0] = 0.
    min_advance, max_advance = margin, advance_classes - 1 - margin
    for i in range(len(expected) - 2, -1, -1):
        low[i] = max(low[i], low[i+1] - max_advance)
        high[i] = min(high[i], high[i+1] - min_advance)
        if low[i] > high[i]:
            return {'reachable': False, 'reason': 'cursor advance intervals do not intersect', 'position': i}

    clock = np.zeros(len(expected))
    for i in range(1, len(expected)):
        lower = max(low[i], clock[i-1] + min_advance)
        upper = min(high[i], clock[i-1] + max_advance)
        if lower > upper + 1e-9:
            return {'reachable': False, 'reason': 'no bounded forward advance', 'position': i}
        clock[i] = np.clip(preferred[i], lower, max(lower, upper))

    # Verify the actual float32 accumulation, cursor clamp and stall rule.
    advance = np.diff(clock).astype(np.float32)
    current = np.float32(0.)
    stall = 0
    for i, delta in enumerate(advance):
        current = np.float32(current + delta)
        next_cursor = min(tokens - 1, int(current))
        stall = stall + 1 if next_cursor == expected[i] else 0
        if next_cursor != expected[i+1] or (next_cursor < tokens - 1 and stall >= stall_steps):
            return {'reachable': False, 'reason': 'float32 native transition mismatch', 'position': i}
    return {'reachable': True, 'progress': clock.tolist(), 'advance': advance.tolist(),
            'min_advance': float(advance.min()), 'max_advance': float(advance.max()),
            'preferred_clock_mae': float(np.abs(clock - preferred).mean())}


def audit(args):
    summary = read_pinned(args.capture/'summary.json', args.capture_sha256)
    if digest(args.engine) != args.engine_sha256:
        raise ValueError('Native engine source changed')
    matched = {}
    if args.matched:
        reference = read_pinned(args.matched, args.matched_sha256)
        if reference['diagnostic_sha256'] != digest(args.capture/'duration-target-decision.json'):
            raise ValueError('Identity qualification refers to another actual capture')
        matched = {(row['id'], row['grade'], row['route']): row['eligible_native_fitting_target']
                   for row in reference['rows']}
    rows = []
    for row in summary['rows']:
        source = Path(row['native_latent'])
        meta = read_pinned(source.with_suffix('.json'), row['native_meta_sha256'])
        original = fractional_clock(meta)
        source_cursors = np.asarray(meta['text_alignment']['pre_step_cursors'])
        tokens = len(meta['text_alignment']['token_ids'])
        for grade, take in row['grades'].items():
            route = take.get('route', 'native-refined')
            if route == 'direct-conditioning-diagnostic':
                continue
            item = {'id': row['id'], 'style': row['style'], 'grade': grade, 'route': route,
                    'status': take['status'],
                    'matched_acoustic_admission': matched.get((row['id'], grade.split('-', 1)[0], route), False)}
            if take['status'] == 'captured':
                feature = args.capture/take['frame_file']
                if digest(feature) != take['frame_sha256']:
                    raise ValueError('Native duration teacher feature changed')
                with safe_open(feature, framework='numpy') as saved:
                    cursors = saved.get_tensor('target_cursors')
                mapping = np.asarray(take['plan']['frame_map'])
                if (mapping.ndim != 1 or len(mapping) != len(cursors) or
                        np.any(mapping < 0) or np.any(mapping > len(source_cursors)-1) or
                        not np.array_equal(cursors, source_cursors[np.rint(mapping).astype(int)])):
                    raise ValueError('Retimed cursor mapping changed')
                preferred = np.r_[np.interp(mapping, np.arange(len(source_cursors)), original[:-1]), original[-1]]
                item.update(trajectory(cursors, tokens, preferred),
                            frames=len(cursors), feature_sha256=take['frame_sha256'],
                            source_meta_sha256=row['native_meta_sha256'])
            else:
                item.update(reachable=False, reason='no actual native target capture')
            rows.append(item)
    totals = {}
    for route in sorted({row['route'] for row in rows}):
        group = [row for row in rows if row['route'] == route]
        totals[route] = {'registered': len(group), 'reachable': sum(row['reachable'] for row in group),
                         'acoustically_admitted': sum(row['matched_acoustic_admission'] for row in group),
                         'both': sum(row['reachable'] and row['matched_acoustic_admission'] for row in group),
                         'misses': dict(Counter(row['reason'] for row in group if not row['reachable']))}
    result = {'scope': 'Fitting-only necessary condition: actual retimed latent cursors admit a bounded unforced native float32 advance schedule, including terminal stop and stall limit. This is mathematical feasibility; no learned outputs or independent held performance measured.',
              'capture_sha256': args.capture_sha256, 'engine_sha256': args.engine_sha256,
              'matched_sha256': args.matched_sha256, 'engine_contract': {'advance_classes': 4, 'stall_steps': 20, 'terminal_tail': 2},
              'totals': totals, 'rows': rows}
    write_json(args.out, result)
    print(totals, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('capture', 'engine', 'out', 'matched'):
        parser.add_argument('--'+name, type=Path, required=name != 'matched')
    for name in ('capture-sha256', 'engine-sha256', 'matched-sha256'):
        parser.add_argument('--'+name, required=name != 'matched-sha256')
    audit(parser.parse_args())
