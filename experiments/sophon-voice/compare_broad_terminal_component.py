"""Qualify an optional terminal model on the complete current held affect panel."""
from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from compare_broad_affect_decoder import load, model_pins, summarize


def compare(args):
    if model_pins(args.reference) != model_pins(args.candidate):
        raise ValueError('Matched terminal comparison must preserve every approved model and voice asset')
    punctuation = read_pinned(args.punctuation, args.punctuation_sha256)
    base_panel, base, base_pin = load(args.reference)
    candidate_panel, candidate, candidate_pin = load(args.candidate)
    if base_panel != candidate_panel:
        raise ValueError('The complete held direct affect registration changed')
    rows = []
    for clip in base_panel['clips']:
        key = clip['id']
        before, after = base[key], candidate[key]
        changed = before['captured'] and after['captured'] and before['sha256'] != after['sha256']
        gates = {'both_captured': before['captured'] and after['captured']}
        if gates['both_captured']:
            a, b = before['acoustic'], after['acoustic']
            gates.update(ctc_retained=after['ctc_edits'] <= before['ctc_edits'],
                         whisper_retained=after['whisper_edits'] <= before['whisper_edits'],
                         supported_final_retained=not a['final_word_supported'] or b['final_word_supported'],
                         no_peak_breach=b['full_scale_samples'] == 0 and b['oversampled_peak_dbfs'] <= 0)
        tail = None
        if changed and before['acoustic']['final_word_supported'] and after['acoustic']['final_word_supported']:
            a, b = before['acoustic']['after_final_word_s'], after['acoustic']['after_final_word_s']
            if a is not None and b is not None:
                tail = b-a
        rows.append({**clip, 'stock': before, 'approved': after, 'changed': changed, 'gates': gates,
                     'final_tail_change_s': tail, 'passed': all(gates.values())})
    totals = summarize(rows)
    changed = [row for row in rows if row['changed']]
    gates = {'all_registered_retained': all(row['passed'] for row in rows),
             'measured_terminal_improvement': any(row['final_tail_change_s'] is not None and row['final_tail_change_s'] <= -.04
                                                  and row['approved']['samples'] < row['stock']['samples'] for row in changed)}
    result = {'scope': 'Full 133-case separate-context direct affect panel. Identical approved E2, Talker, voice and learned affect profile; only the published optional punctuation readout is active. Both independent word clocks and original PCM level checks. Reference/candidate are labeled stock/approved in the paired summary for compatibility with existing reports.',
              'reference_evidence_sha256': base_pin, 'candidate_evidence_sha256': candidate_pin,
              'punctuation_sha256': args.punctuation_sha256, 'published_component_schema': punctuation['schema'],
              'summary': totals, 'changed': len(changed), 'failed': [row['id'] for row in rows if not row['passed']],
              'gates': gates, 'passed': all(gates.values()), 'rows': rows}
    write_json(args.out, result)
    print({key: result[key] for key in ('summary','changed','failed','gates','passed')}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('reference','candidate','punctuation','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--punctuation-sha256', required=True)
    compare(parser.parse_args())
