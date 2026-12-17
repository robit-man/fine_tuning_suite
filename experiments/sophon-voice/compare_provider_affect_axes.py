"""Compare independent provider-relative native affect measurements on fixed original words."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from audit_opening_breath import read_pinned, write_json


def summarize(cells):
    supported = [row for row in cells if row['target'] is not None]
    paired = [row for row in supported if row['reference'] is not None and row['candidate'] is not None]
    output = {'registered': len(cells), 'provider_supported': len(supported), 'comparable': len(paired),
              'reference_supported': sum(row['reference'] is not None for row in supported),
              'candidate_supported': sum(row['candidate'] is not None for row in supported),
              'lost_supported': sum(row['reference'] is not None and row['candidate'] is None for row in supported)}
    for arm in ('reference','candidate'):
        errors = [abs(row[arm]-row['target']) for row in paired]
        signed = [row for row in paired if row['target'] != 0]
        output[arm] = {'mean_abs_error': mean(errors) if errors else None, 'median_abs_error': median(errors) if errors else None,
                       'signed_direction_correct': sum(row[arm]*row['target'] > 0 for row in signed),
                       'signed_direction_cases': len(signed)}
    return output


def compare(args):
    reference = read_pinned(args.reference,args.reference_sha256)
    candidate = read_pinned(args.candidate,args.candidate_sha256)
    fit = read_pinned(args.fit,args.fit_sha256)
    if (reference['native_registration_sha256'] != candidate['native_registration_sha256'] or
            reference['provider_registration_sha256'] != candidate['provider_registration_sha256']):
        raise ValueError('Provider-relative evaluation changed its original registered sources')
    registered = {row['native_group']: row for row in reference['rows']}
    observed = {row['native_group']: row for row in candidate['rows']}
    if set(registered) != set(observed) or len(registered) != reference['matched_provider_groups']:
        raise ValueError('Provider-relative evaluation lost matched original scripts')
    active = {row['style'] for row in fit['coverage']}
    cells = []
    for key, before in registered.items():
        after = observed[key]
        if any(before[k] != after[k] for k in ('style','text','provider_script','provider_split','native_arms')):
            raise ValueError('Original provider target script or cue changed')
        old_words = {row['word_index']:row for row in before['word_targets']}
        new_words = {row['word_index']:row for row in after['word_targets']}
        if old_words.keys() != new_words.keys():
            raise ValueError('Registered provider word target grid changed')
        context = {'group': key,'style':before['style'],'provider_split':before['provider_split'],
                   'active':before['style'] in active}
        for index, old in old_words.items():
            new = new_words[index]
            if old['word'] != new['word'] or old['axes'].keys() != new['axes'].keys():
                raise ValueError('Original provider word target changed')
            for axis, a in old['axes'].items():
                b = new['axes'][axis]
                if a['target'] != b['target']:
                    raise ValueError('Measured provider word target changed')
                for grade in ('light','strong'):
                    cells.append({**context,'level':'word','word_index':index,'axis':axis,'grade':grade,
                                  'target':a['target'][grade],'reference':a['observed'][grade],'candidate':b['observed'][grade]})
        if before['utterance_comparison'].keys() != after['utterance_comparison'].keys():
            raise ValueError('Registered provider utterance target grid changed')
        for axis, a in before['utterance_comparison'].items():
            b = after['utterance_comparison'][axis]
            for grade in ('light','strong'):
                if a[grade]['provider'] != b[grade]['provider']:
                    raise ValueError('Measured provider utterance target changed')
                cells.append({**context,'level':'utterance','word_index':None,'axis':axis,'grade':grade,
                              'target':a[grade]['provider'],'reference':a[grade]['native'],'candidate':b[grade]['native']})
    cohorts = defaultdict(list)
    for row in cells:
        scope = 'active' if row['active'] else 'inactive'
        cohorts[(scope,row['level'],row['axis'],row['grade'])].append(row)
    measures = [{'scope':scope,'level':level,'axis':axis,'grade':grade,**summarize(group)}
                for (scope,level,axis,grade),group in sorted(cohorts.items())]
    by_style = defaultdict(list)
    for row in cells:
        by_style[(row['provider_split'],row['style'],row['level'],row['axis'],row['grade'])].append(row)
    details = [{'split':split,'style':style,'level':level,'axis':axis,'grade':grade,**summarize(group)}
               for (split,style,level,axis,grade),group in sorted(by_style.items())]
    result = {'scope':'Paired independently measured provider grade deltas on the original fixed native panel. Comparable original supported words and utterance axes only, preserve all missing support and provider splits. No inference of human naturalness or physical playback.',
              'reference_sha256':args.reference_sha256,'candidate_sha256':args.candidate_sha256,'fit_sha256':args.fit_sha256,
              'matched_groups':len(registered),'active_styles':sorted(active),'measures':measures,
              'by_style':details,'rows':cells}
    write_json(args.out,result)
    print({'matched_groups':len(registered),'active_axis_grades':len([row for row in measures if row['scope']=='active']),
           'active_lost_supported':sum(row['lost_supported'] for row in measures if row['scope']=='active')},flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('reference','candidate','fit','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('reference-sha256','candidate-sha256','fit-sha256'):
        parser.add_argument('--'+name,required=True)
    compare(parser.parse_args())
