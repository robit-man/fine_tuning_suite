"""Register individually qualified internal provider-native teacher endpoints for representability only."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import verified_word_clocks, word_catalog
from fit_provider_codec_native_frames import align_frames, load


def register(teacher, out):
    decision = load(teacher/'grade-decision.json')
    capture = read_pinned(teacher/'capture/summary.json', decision['capture_sha256'])
    original = {row['id']:row for row in capture['rows']}
    plan = load(teacher/'lexical/plan.json')
    clocks = {}
    for name, archive in plan['archives'].items():
        root = Path(archive['root'])
        if digest(root/'clock-evidence.sha256') != archive['pin']:
            raise ValueError('Original independent word evidence changed')
        clocks[name] = verified_word_clocks(root, word_catalog(root))
    if plan['new_unique_wavs']:
        root = teacher/'lexical'
        clocks['new'] = verified_word_clocks(root, word_catalog(root))
    lexical = {row['id']:row for row in plan['members']}
    rows, rejected = [], []
    for candidate in decision['teachers']:
        if candidate['partition'] != 'internal-calibration':
            continue
        name = candidate['id']
        if not candidate['qualified']:
            rejected.append({'id':name,'reason':'Individual absolute word, peak or native-speaker teacher gate failed'})
            continue
        row = original[name]
        member = lexical[name]
        source, target = member['source'], member['target']
        source_clock = clocks[source['archive']][source['name']][1]
        target_clock = clocks[target['archive']][target['name']][1]
        native_path = Path(row['native_source'])
        stock = load(native_path.with_suffix('.json'))
        tensor = native_path.with_suffix('.safetensors')
        if digest(tensor) != stock['latent_sha256'] or stock['waveform_sha256'] != row['native_sha256']:
            raise ValueError('Original internal native frame anchor changed')
        aligned = align_frames(stock, source_clock, target_clock, row['pcm_samples']/24000., row['codec_frames'])
        if aligned is None:
            rejected.append({'id':name,'reason':'Independent native/teacher word alignment coverage failed'})
            continue
        rows.append({'id':name,'partition':row['partition'],'family':row['family'],'style':row['requested_style'],
                     'strength':row['requested_strength'],'text':row['text'],'native_source':row['native_source'],
                     'native_sha256':row['native_sha256'],'native_frames':stock['latent_shape'][0],
                     'native_latent_file':str(tensor),'native_latent_sha256':stock['latent_sha256'],
                     'target_file':row['file'],'target_sha256':row['pcm_sha256'],'target_features':row['feature_file'],
                     'target_features_sha256':row['feature_sha256'],'text_alignment':{**stock['text_alignment'],
                         'training_target_cursors':aligned['word_aligned_cursors']},**aligned})
    write_json(out/'registration.json',{'scope':'Individually qualified internal native-code teacher endpoints, including every rejected endpoint. No paired relative-grade authority because both original internal neutral takes failed independent recognition. Per-utterance representational diagnostics only; never enter shared model training or tuning.',
               'teacher_decision_sha256':digest(teacher/'grade-decision.json'),'fit':0,'internal_calibration':len(rows),'rows':rows,'rejected':rejected})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--teacher',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    register(args.teacher,args.out)
