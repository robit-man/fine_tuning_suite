"""Compare original-level held native speech with a learned duration readout active."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean

from audit_opening_breath import digest, read_pinned, words, write_json
from compare_broad_affect_decoder import load, model_pins, summarize
from compare_native_expression import verified_word_clocks, word_catalog
from score_native_duration_code_targets import duration


def compare(args):
    if model_pins(args.reference) != model_pins(args.candidate):
        raise ValueError('Matched duration comparison must preserve all deployed voice assets')
    fit = read_pinned(args.fit, args.fit_sha256)
    training = read_pinned(args.training, args.training_sha256)
    provider = read_pinned(args.provider, args.provider_sha256)
    active = {row['style'] for row in fit['coverage']}
    base_panel, base, base_pin = load(args.reference)
    candidate_panel, candidate, candidate_pin = load(args.candidate)
    if base_panel != candidate_panel:
        raise ValueError('The complete held direct affect registration changed')
    used_texts = {tuple(words(row['text'])) for row in training['rows']}
    if any(tuple(words(clip['text'])) in used_texts for clip in base_panel['clips']):
        raise ValueError('The held duration readout panel overlaps its actual fitting scripts')

    rows = []
    for clip in base_panel['clips']:
        key = clip['id']
        before, after = base[key], candidate[key]
        enabled = clip['cue'] is not None and clip['cue'][0] in active
        changed = before['captured'] and after['captured'] and before['sha256'] != after['sha256']
        gates = {'both_captured': before['captured'] and after['captured']}
        if gates['both_captured']:
            a, b = before['acoustic'], after['acoustic']
            gates.update(ctc_retained=after['ctc_edits'] <= before['ctc_edits'],
                         whisper_retained=after['whisper_edits'] <= before['whisper_edits'],
                         supported_final_retained=not a['final_word_supported'] or b['final_word_supported'],
                         no_peak_breach=b['full_scale_samples'] == 0 and b['oversampled_peak_dbfs'] <= 0)
            if not enabled:
                gates['inactive_pcm_exact'] = not changed
        rows.append({**clip, 'stock': before, 'approved': after, 'active_style': enabled, 'changed': changed,
                     'gates': gates, 'passed': all(gates.values())})

    # Compare both word clock deltas with the independently measured original
    # provider targets, using only scripts actually unseen by this readout.
    if provider['native_registration_sha256'] != digest(args.reference/'registration.json'):
        raise ValueError('Provider comparison targets refer to another held panel')
    base_clocks = verified_word_clocks(args.reference, word_catalog(args.reference))
    candidate_clocks = verified_word_clocks(args.candidate, word_catalog(args.candidate))
    timing = []
    for group in provider['rows']:
        if group['style'] not in active:
            continue
        arms = group['native_arms']
        for word in group['word_targets']:
            word_index = word['word_index']
            for grade in ('light', 'strong'):
                for clock in ('ctc', 'whisper'):
                    target = word['axes'][clock+'_duration_ms']['target'][grade]
                    observed = {}
                    for label, clocks in (('reference', base_clocks), ('candidate', candidate_clocks)):
                        if arms['neutral'] not in clocks or arms[grade] not in clocks:
                            observed[label] = None
                            continue
                        base_spans, cue_spans = clocks[arms['neutral']][1], clocks[arms[grade]][1]
                        observed[label] = (duration(cue_spans[word_index], clock) - duration(base_spans[word_index], clock)
                                           if word_index in base_spans and word_index in cue_spans else None)
                    timing.append({'group': group['native_group'], 'style': group['style'], 'grade': grade, 'clock': clock,
                                   'word_index': word_index, 'target_ms': target, 'observed_ms': observed})

    timing_summary = {}
    for clock in ('ctc', 'whisper'):
        registered = [row for row in timing if row['clock'] == clock and row['target_ms'] is not None]
        comparable = [row for row in registered if all(value is not None for value in row['observed_ms'].values())]
        timing_summary[clock] = {'registered': len(registered), 'comparable': len(comparable),
                                 **{label+'_mae_ms': mean(abs(row['target_ms']-row['observed_ms'][label]) for row in comparable)
                                    if comparable else None for label in ('reference', 'candidate')}}
    timing_passed = all(row['comparable'] > 0 and row['comparable'] == row['registered']
                        and row['candidate_mae_ms'] < row['reference_mae_ms'] for row in timing_summary.values())
    speaker_scores = []
    if args.speaker:
        summary = read_pinned(args.speaker/'summary.json', args.speaker_summary_sha256)
        if (summary['reference_capture_sha256'] != digest(args.reference/'summary.json') or
                summary['candidate_capture_sha256'] != digest(args.candidate/'summary.json')):
            raise ValueError('Paired speaker evidence refers to a different original PCM panel')
        changed = {row['id'] for row in rows if row['changed']}
        if {row['id'] for row in summary['rows']} != changed:
            raise ValueError('Paired speaker admission must include every changed captured take')
        if changed:
            speaker = read_pinned(args.speaker/'speaker.json', args.speaker_sha256)
            if speaker['catalog_sha256'] != digest(args.speaker/'whisper-input.json'):
                raise ValueError('Speaker scorer used a different native PCM catalog')
            speaker_scores = speaker['rows']
            if {row['id'] for row in speaker_scores} != changed or len(speaker_scores) != len(changed):
                raise ValueError('Independent speaker evidence has missing changed pairs')
    totals = summarize(rows)
    gates = {'all_registered_retained': all(row['passed'] for row in rows),
             'supported_provider_timing_improved_both': timing_passed}
    if args.speaker:
        gates['changed_same_voice_identity'] = all(row['cam'] >= .98 and row['ecapa'] >= .98 for row in speaker_scores)
    result = {'scope': 'Complete held native direct affect PCM panel with experimental shared ' + args.component + ' weights; original renderer, voice, E2, and Talker fixed. Both independent word and original-level peak checks. Provider-matched timing limited to available independent same-script word targets. Independent changed-pair identity measured when supplied; listening and deployment require separate qualification.',
              'fit_sha256': args.fit_sha256, 'training_sha256': args.training_sha256, 'provider_sha256': args.provider_sha256,
              'reference_evidence_sha256': base_pin, 'candidate_evidence_sha256': candidate_pin, 'summary': totals,
              'active_styles': sorted(active), 'active_clips': sum(row['active_style'] for row in rows),
              'changed_active': sum(row['active_style'] and row['changed'] for row in rows),
              'changed_inactive': sum(not row['active_style'] and row['changed'] for row in rows),
              'gate_misses': dict(Counter(key for row in rows for key, passed in row['gates'].items() if not passed)),
              'provider_timing': timing_summary, 'speaker_scores': speaker_scores, 'gates': gates, 'passed': all(gates.values()), 'rows': rows, 'timing_rows': timing}
    write_json(args.out, result)
    print({key: result[key] for key in ('summary','active_clips','changed_active','changed_inactive','gate_misses','provider_timing','gates','passed')}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('reference','candidate','fit','training','provider','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    for name in ('fit','training','provider'):
        parser.add_argument('--'+name+'-sha256', required=True)
    parser.add_argument('--speaker', type=Path)
    parser.add_argument('--speaker-summary-sha256')
    parser.add_argument('--speaker-sha256')
    parser.add_argument('--component', choices=('duration','joint-acoustic-duration'), default='duration')
    compare(parser.parse_args())
