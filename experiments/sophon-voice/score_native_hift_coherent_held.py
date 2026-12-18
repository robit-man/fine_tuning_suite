"""Measure the fitted coherent residual on the complete held native waveform panel."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from audit_chunk_seams import envelope, pcm16
from audit_opening_breath import digest, read_pinned, write_json
from compare_provider_packet_phase import BANDS, HOP, components, vector_summary
from score_e2_word_progress import verify_manifest


def load(path):
    return read_pinned(path, digest(path))


def residual(generated, source):
    cos = generated['cos_db'] - source['cos_db']
    sin = generated['sin_db'] - source['sin_db']
    return {'cos_db': cos, 'sin_db': sin, 'amplitude_db': float(2 * np.hypot(cos, sin))}


def phase(pcm, limits):
    level = envelope(pcm, limits)[HOP // 2::HOP]
    return components(level, np.ones(len(level), dtype=bool))


def run(root):
    verify_manifest(root / 'render-evidence.sha256')
    contract = load(root / 'qualification-contract.json')
    registration = read_pinned(root / 'registration.json', contract['evaluation_registration_sha256'])
    approved = read_pinned(root / contract['approved_arm'] / 'summary.json', contract['approved_sha256'])
    candidate = load(root / contract['arm'] / 'summary.json')
    old = {row['id']: row for row in approved['rows']}
    new = {row['id']: row for row in candidate['rows']}
    expected = {row['id'] for row in registration['rows']}
    if set(old) != expected or set(new) != expected or len(old) != len(approved['rows']) or len(new) != len(candidate['rows']):
        raise ValueError('Incomplete original frozen waveform cohort')
    results, groups = [], defaultdict(list)
    for row in registration['rows']:
        name = row['id']
        base, changed = old[name], new[name]
        if not changed['approved_mel_and_codes_exact'] or changed['approved_pcm_sha256'] != base['sha256']:
            raise ValueError('HiFT-only native original PCM correspondence was not verified')
        source = pcm16(Path(row['source']), row['source_sha256'])
        before, after = (pcm16(Path(item['file']), item['sha256']) for item in (base, changed))
        if len(before) != len(after) or len(before) != base['samples'] or len(after) != changed['samples']:
            raise ValueError('Candidate changed approved native PCM sample count')
        difference = after - before
        bands = {}
        for band, limits in BANDS.items():
            original, earlier, later = (phase(pcm, limits) for pcm in (source, before, after))
            bands[band] = {'source': original, 'approved': earlier, 'candidate': later}
            if all(item is not None for item in (original, earlier, later)):
                bands[band].update(approved_residual=residual(earlier, original), candidate_residual=residual(later, original))
        pcm_power = np.mean(before**2)
        delta_power = np.mean(difference**2)
        record = {'id': name, 'group': row['group'], 'partition': row['partition'], 'source_sha256': row['source_sha256'],
                  'approved_sha256': base['sha256'], 'candidate_sha256': changed['sha256'], 'bands': bands,
                  'original_pcm_equal': base['sha256'] == changed['sha256'],
                  'difference_relative_rms_db': float(10 * np.log10(max(delta_power, 1e-20) / max(pcm_power, 1e-20))),
                  'max_difference_pcm_counts': int(np.round(np.max(np.abs(difference)) * 32768))}
        results.append(record)
        groups[row['partition'] + '/' + row['group']].append(record)
        print(f'physical {len(results)}/{len(registration["rows"])} {name}', flush=True)
    summary = {}
    for key, rows in groups.items():
        metrics = {'rows': len(rows), 'median_difference_relative_rms_db': median(row['difference_relative_rms_db'] for row in rows),
                   'max_difference_pcm_counts': max(row['max_difference_pcm_counts'] for row in rows), 'bands': {}}
        for band in BANDS:
            comparable = [row['bands'][band] for row in rows if 'candidate_residual' in row['bands'][band]]
            metrics['bands'][band] = {'comparable': len(comparable),
                'improved_individual_amplitude': sum(row['candidate']['amplitude_db'] < row['approved']['amplitude_db'] for row in comparable),
                **{arm: vector_summary([row[arm] for row in comparable]) for arm in ('source', 'approved', 'candidate', 'approved_residual', 'candidate_residual')}}
        summary[key] = metrics
    write_json(root / 'coherent-held-physical.json', {'scope': 'Actual original-level full native PCM coherent 320 ms residual versus original matched reference, partitioned by original cohort. Native default reference is original native stock; provider default reference has different speaker. Word-window, speaker and independent word qualification separate.',
        'render_evidence_sha256': digest(root / 'render-evidence.sha256'), 'summary': summary, 'rows': results})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, required=True)
    run(cli.parse_args().root)
