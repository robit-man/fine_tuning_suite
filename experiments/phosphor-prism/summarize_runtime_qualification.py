"""Summarize every frozen request, with independent semantic review and effects."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

from run_runtime_qualification import atomic_json


def quantiles(values):
    if not values:
        return {}
    ordered = sorted(values)
    return {'count': len(ordered), 'median_s': round(statistics.median(ordered), 3),
            'p90_s': round(ordered[max(0, (9*len(ordered)+9)//10-1)], 3), 'maximum_s': round(ordered[-1], 3)}


def decode_metrics(receipt, rows):
    """Match server timing traces to the actual client commit clock."""
    trace = receipt / 'model.log'
    if not trace.exists():
        return {}
    commits, rounds = [], defaultdict(list)
    for line in trace.read_text(errors='replace').splitlines():
        if 'trace.turn.' not in line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        identity = (event.get('session'), event.get('generation'))
        if event.get('type') == 'trace.turn.timing' and event.get('phase') == 'committed':
            commits.append((event['monotonic_ns']/1e9, identity))
        elif event.get('type') == 'trace.turn.decode':
            rounds[identity].append(event)
    measured = []
    for row in rows:
        path = receipt / 'results' / (row['id'] + '.json')
        if not path.exists():
            continue
        raw = json.loads(path.read_text())
        matched = []
        for event in raw.get('events', []):
            if event.get('type') != 'input.committed':
                continue
            candidates = [(abs(stamp-event['time']), identity) for stamp, identity in commits
                          if identity[1] == event.get('generation') and abs(stamp-event['time']) < 1.0]
            if candidates:
                matched.extend(rounds[min(candidates)[1]])
        if matched:
            row['decode_rounds'] = len(matched)
        for item in matched:
            start, first, end = (item.get(field) for field in ('prefill_started_ns', 'first_token_ns', 'decode_finished_ns'))
            tokens = item.get('generated_tokens', 0)
            if start and first and end and end > first and tokens > 1 and item.get('stop_reason') != 'cancelled':
                measured.append({'id': row['id'], 'prefill_s': (first-start)/1e9,
                                 'decode_tps': tokens/((end-first)/1e9), 'tokens': tokens,
                                 'reused_prefix_tokens': item.get('reused_prefix_tokens', 0)})
    if not measured:
        return {}
    return {'completed_decode_rounds': len(measured), 'median_decode_tps': round(statistics.median(r['decode_tps'] for r in measured), 3),
            'prefill': quantiles([r['prefill_s'] for r in measured]),
            'prefix_reuse_rounds': sum(bool(r['reused_prefix_tokens']) for r in measured), 'rounds': measured}


def summarize(receipt):
    panel = json.loads((receipt / 'panel.json').read_text())
    reviews_path = receipt / 'reviews.jsonl'
    reviews = {row['id']: row for line in reviews_path.read_text().splitlines() if line.strip()
               for row in [json.loads(line)]} if reviews_path.exists() else {}
    rows = []
    for group in panel['sessions']:
        for case in group['turns']:
            path = receipt / 'results' / (case['id'] + '.json')
            row = json.loads(path.read_text()) if path.exists() else {}
            calls = [event for event in row.get('events', ()) if event['type'] == 'response.tool.call']
            checks = row.get('artifact_checks', {})
            review = reviews.get(case['id'], {})
            status = 'pending' if not row else 'unreviewed'
            if row and (row.get('error') or (any(value is not True for value in checks.values()) and review.get('artifact_verified') is not True)):
                status = 'failed'
            elif row and review.get('status') in {'passed', 'failed', 'uncertain'}:
                status = review['status']
            audio_file = receipt / 'audio-audit' / (case['id'] + '.json')
            audio = json.loads(audio_file.read_text()) if audio_file.exists() else {}
            rows.append({'id': case['id'], 'session': group['session'], 'category': group['category'], 'request': case['text'],
                         'rubric': case['rubric'], 'reply': ' '.join(row.get('reply', [])), 'status': status,
                         'review': review.get('reason'), 'error': row.get('error'), 'artifact_checks': checks,
                         'independent_artifact_adjudication': review.get('artifact_verified'),
                         'model_tool_calls': [event.get('name') for event in calls],
                         'commit_to_first_pcm_s': row.get('commit_to_first_pcm_s'),
                         'initial_commit_to_final_pcm_s': row.get('initial_commit_to_final_pcm_s'),
                         'commit_to_drain_s': row.get('commit_to_drain_s'),
                         'committed_generations': row.get('committed_generations'),
                         'input_audio': audio.get('input_comparison'), 'output_audio': audio.get('output_comparison'),
                         'input_transcript': (audio.get('input') or {}).get('text'),
                         'output_transcript': (audio.get('output') or {}).get('text'),
                         'output_signal': audio.get('output_signal')})
    completed = [row for row in rows if row['status'] != 'pending']
    groups = defaultdict(Counter)
    for row in rows:
        groups[row['category']][row['status']] += 1
    counts = Counter(row['status'] for row in rows)
    audio_rows = [row for row in completed if row['output_audio'] is not None]
    input_rows = [row for row in completed if row['input_audio'] is not None]
    signal_rows = [row for row in completed if row['output_signal'] is not None]
    summary = {'seed': panel['seed'], 'logical_requests': len(rows), 'conversations': len(panel['sessions']),
               'turn_distribution': dict(Counter(len(g['turns']) for g in panel['sessions'])),
               'counts': dict(counts), 'completed': len(completed), 'category_counts': {key: dict(value) for key, value in groups.items()},
               'first_pcm': quantiles([row['commit_to_first_pcm_s'] for row in completed if row['commit_to_first_pcm_s'] is not None]),
               'first_pcm_no_tools': quantiles([row['commit_to_first_pcm_s'] for row in completed if not row['model_tool_calls'] and row['commit_to_first_pcm_s'] is not None]),
               'first_pcm_with_tools': quantiles([row['commit_to_first_pcm_s'] for row in completed if row['model_tool_calls'] and row['commit_to_first_pcm_s'] is not None]),
               'initial_commit_to_final_pcm': quantiles([row['initial_commit_to_final_pcm_s'] for row in completed if row['initial_commit_to_final_pcm_s'] is not None]),
               'full_pcm_drain': quantiles([row['commit_to_drain_s'] for row in completed if row['commit_to_drain_s'] is not None]),
               'multiple_generations': sum((row['committed_generations'] or 0) > 1 for row in completed),
               'input_audio_recognized': len(input_rows), 'audio_recognized': len(audio_rows),
               'first_words_exact_asr': sum(row['output_audio']['first_words_match'] for row in audio_rows),
               'median_input_word_edit_rate': statistics.median(row['input_audio']['word_edit_rate'] for row in input_rows) if input_rows else None,
               'median_output_word_edit_rate': statistics.median(row['output_audio']['word_edit_rate'] for row in audio_rows) if audio_rows else None,
               'output_word_edit_rate_over_half': sum(row['output_audio']['word_edit_rate'] > .5 for row in audio_rows),
               'output_signal_available': len(signal_rows),
               'output_signal_clipped': sum(row['output_signal']['clipped_sample_fraction'] > 0 for row in signal_rows),
               'rows': rows}
    summary['decode_metrics'] = decode_metrics(receipt, rows)
    atomic_json(receipt / 'summary.json', summary)
    def display(value):
        return f'{value:.2f}' if isinstance(value, (float, int)) else '—'
    lines = ['# Native Phosphor Prism runtime qualification', '',
             f"{len(rows)} frozen requests across {len(panel['sessions'])} conversations, seed {panel['seed']}.",
             'Recorded original Sophon Talker input through the deployed native acoustic service and client protocol, isolated PCM output.',
             'Physical microphone and headset qualification is separate.', '', '## Recorded outcomes', '',
             f"- Completed {len(completed)}/{len(rows)}. Passed {counts['passed']}, failed {counts['failed']}, uncertain {counts['uncertain']}, unreviewed {counts['unreviewed']}.",
             f"- First PCM median {display(summary['first_pcm'].get('median_s'))} s, p90 {display(summary['first_pcm'].get('p90_s'))} s, among {summary['first_pcm'].get('count', 0)} replies.",
             f"- Independent PCM recognition found exact first three normalized words in {summary['first_words_exact_asr']}/{len(audio_rows)} available comparisons. Review numeric and proper-name mismatches individually.",
             f"- Median input and returned word edit rates {display(summary['median_input_word_edit_rate'])} and {display(summary['median_output_word_edit_rate'])}. {summary['output_word_edit_rate_over_half']}/{len(audio_rows)} returned PCM comparisons exceed 0.5. Exact wording, numeric formatting, and recognition uncertainty affect these diagnostic scores.",
             f"- PCM clipped in {summary['output_signal_clipped']}/{len(signal_rows)} available signal measurements.",
             '', '## All requests', '', '| ID | Category | Assessment | First PCM (s) | Tools | Request and reply |', '|---|---|---|---:|---|---|']
    def safe(value):
        return str(value or '').replace('|', '\\|').replace('\n', ' ')
    for row in rows:
        passage = safe(row['request']) + '<br>' + safe(row['reply'] or row['error']) + '<br>' + safe(row['review'])
        lines.append(f"| {row['id']} | {row['category']} | {row['status']} | {display(row['commit_to_first_pcm_s'])} | {safe(', '.join(row['model_tool_calls']))} | {passage} |")
    if audio_rows:
        high_error = sorted(audio_rows, key=lambda row: row['output_audio']['word_edit_rate'], reverse=True)[:10]
        lines.extend(['', '## Largest independent recognition differences', '',
                      '| ID | Word edit rate | Native speech text | Independent PCM transcript |',
                      '|---|---:|---|---|'])
        for row in high_error:
            lines.append(f"| {row['id']} | {display(row['output_audio']['word_edit_rate'])} | {safe(row['reply'])} | {safe(row['output_transcript'])} |")
    (receipt / 'report.md').write_text('\n'.join(lines)+'\n')
    return {key: value for key, value in summary.items() if key != 'rows'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('receipt', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.receipt), indent=2))
