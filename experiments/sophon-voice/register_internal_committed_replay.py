"""Freeze actual internal inverse frames for the unchanged committed-code evaluation."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json


def register(root, out):
    path = root/'capture/summary.json'
    pin = digest(path)
    capture = read_pinned(path, pin)
    rows = []
    for case in capture['rows']:
        if case['partition'] != 'internal-calibration':
            raise ValueError('This representation screen is reserved for internal endpoints')
        take = case['takes']['code-residual-fit']
        rows.append({**{key:case[key] for key in ('id','family','partition','text')},'group':'inverse',
                     'frames':take['frame_file'],'frames_sha256':take['frame_sha256'],'source':take['file'],'source_sha256':take['sha256'],
                     'language':'en','adapter_plans':take['adapter_plans'],'decoder_batches':take['decoder_batches'],
                     'identity':str(Path(case['native_source']).parent/'source.json'),
                     'teacher':case['target_file'],'teacher_sha256':case['target_sha256'],'teacher_features':case['target_features'],
                     'teacher_features_sha256':case['target_features_sha256']})
    write_json(out/'registration.json',{'scope':'All independently registered internal inverse endpoints, committed-code representation comparison only. Same fixed four control routes as the fitting diagnostic. Never enter shared model training. No oracle codes substituted.',
               'inverse_capture_sha256':pin,'rows':rows})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--root',required=True,type=Path)
    cli.add_argument('--out',required=True,type=Path)
    args=cli.parse_args()
    register(args.root,args.out)
