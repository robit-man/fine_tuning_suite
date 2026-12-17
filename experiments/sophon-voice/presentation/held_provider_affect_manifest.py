"""Presentation manifest for the full prospectively held provider/native grade comparison."""
from argparse import ArgumentParser
from pathlib import Path
import json
from hashlib import file_digest


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def run(args):
    native, provider, root = args.native, args.provider, args.root
    comparison = load(native / 'provider-word-target-comparison.json')
    pplan = load(provider / 'request-plan.json')
    pattempts = load(provider / 'attempts.json')
    naudio = {row['id']: row for row in load(native / 'summary.json')['rows']}
    paudio = {row['id']: row for row in load(provider / 'audibility.json')['rows']}
    nwords = {row['id']: row for row in load(native / 'audibility.json')['rows']}
    groups = {(row['style'], row['text']): row for row in load(native / 'registration.json')['groups']}
    cases = {}
    for row in pplan['rows']:
        cases.setdefault(row['script_family'], {})[row['requested_strength']] = row
    metrics = {'provider': [], 'native': []}
    examples = []
    for family, grades in cases.items():
        if set(grades) != {'neutral', 'light', 'strong'}:
            raise ValueError('Every registered provider script must have both strengths and neutral')
        text, style = grades['light']['text'], grades['light']['requested_style']
        group = groups[style, text]
        tracks = []
        for grade in ('neutral', 'light', 'strong'):
            provider_id = grades[grade]['id']; native_id = group['arms'][grade]
            for label, take, measurement, directory in (
                ('ElevenLabs', pattempts.get(provider_id, {}), paudio.get(provider_id), provider),
                ('Phosphor', naudio[native_id], nwords.get(native_id), native),
            ):
                metric_key = 'provider' if label == 'ElevenLabs' else 'native'
                metrics[metric_key].append(measurement)
                if take.get('status') != 'captured':
                    continue
                file = directory / take['file']
                if digest(file) != take['sha256'] or measurement['sha256'] != take['sha256']:
                    raise ValueError('Audio or independent word receipt changed')
                transcript = f"Whisper: {measurement['whisper']} | CTC: {measurement['ctc']}"
                tracks.append({'label': f'{label} · {grade}', 'path': str(file.relative_to(root)), 'sha256': take['sha256'],
                               'transcript': transcript, 'transcript_source': 'Independent automatic transcripts'})
        examples.append({'id': family, 'reference': text, 'direction': f'{style.replace("_", " ")} · neutral, light, strong', 'tracks': tracks})
    summary = {}
    for arm, records in metrics.items():
        present = [row for row in records if row]
        summary[arm] = {'registered': len(records), 'captured': len(present), 'exact': sum(row['both_transcripts_exact'] for row in present),
                        'finals': sum(row['final_word_supported'] for row in present), 'peak_breaches': sum(row['oversampled_peak_dbfs']>0 for row in present),
                        'ctc_edits': sum(row['word_edits'][0] for row in present), 'whisper_edits': sum(row['word_edits'][1] for row in present)}
    pins = {}
    for line in (native / 'model-evidence.sha256').read_text().splitlines():
        checksum, path = line.split(maxsplit=1)
        for filename in ('e2/model.safetensors', 'affect-controls.json'):
            if path.endswith('/model/' + filename):
                pins[filename] = checksum
    if set(pins) != {'e2/model.safetensors', 'affect-controls.json'}:
        raise ValueError('Native comparison lacks exact model and learned-profile pins')
    data = {'scope': 'Prospectively registered matched direct provider/native grade comparison; archived held grade cohort reported separately.',
            'summary': summary, 'grade_comparison': comparison['summaries'], 'native_model_pins': pins}
    args.out.mkdir(mode=0o700, exist_ok=True)
    data_path = args.out / 'report-data.json'
    data_path.write_text(json.dumps(data, indent=2)+'\n')
    def ref(pointer):
        return {'source':'results','pointer':pointer}
    def value(pointer, denominator=None):
        item = {'value':ref(pointer)}
        if denominator:
            item['denominator']=ref(denominator)
        return item
    rows = []
    for key,label,detail,unit,ratio in (
        ('captured','Captured PCM','All registered actual takes.','',True),
        ('exact','Both recognizers word-exact','Whole-utterance CTC and Whisper agreement with registered text.','',True),
        ('finals','Both-clock final word support','Final expected word supported by the independent timing anchors.','',True),
        ('ctc_edits','CTC word edits','Entire matched prospective provider cohort.','edits',False),
        ('whisper_edits','Whisper word edits','Entire matched prospective provider cohort.','edits',False),
        ('peak_breaches','Oversampled peak breaches','Unmodified original-level PCM.','clips',False),
    ):
        row = {'group':'Prospective same-text direct grade speech','name':label,'detail':detail,'unit':unit}
        for arm,source in (('baseline','provider'),('candidate','native')):
            row[arm]=value(f'/summary/{source}/{key}',f'/summary/{source}/registered' if ratio else None)
        if key in ('captured','exact','finals'):
            row['gate']={'operator':'=','target':1,'display':'All registered clips'}
        if key=='peak_breaches':
            row['gate']={'operator':'=','target':0,'display':'Zero breaches'}
        rows.append(row)
    for axis,label,unit in (('duration_s','Duration','s'),('median_pitch_st','Median pitch','st'),('median_hnr_db','Harmonicity','dB'),('speech_frame_p75_dbfs','Speech level','dB')):
        base=f'/grade_comparison/separate-validation/utterance_axes/{axis}'
        entry=comparison['summaries']['separate-validation']['utterance_axes'][axis]
        for grade in ('light','strong'):
            if entry[grade]['supported']:
                rows.append({'group':'Prospective grade deltas from matching neutral speech','name':f'{label}, {grade}',
                             'detail':f'Median matched measured delta on {entry[grade]["supported"]} scripts; voice-specific neutral reference.', 'unit':unit,
                             'baseline':value(base+f'/{grade}/provider_median_delta'),'candidate':value(base+f'/{grade}/native_median_delta')})
        rows.append({'group':'Prospective grade ordering','name':label,'detail':'Strong versus light moves in the same direction as measured provider delivery.',
                     'candidate':value(base+'/ordering/matches_provider_order',base+'/ordering/registered')})
    for cohort in ('separate-validation','dev'):
        for axis,label in (('pitch_st','Pitch'),('harmonicity_db','Harmonicity'),('ctc_duration_ms','CTC word duration'),('whisper_duration_ms','Whisper word duration')):
            base=f'/grade_comparison/{cohort}/axes/{axis}/ordering'
            rows.append({'group':'Prospective word-level grade ordering' if cohort=='separate-validation' else 'Archived grade-held word ordering', 'name':label,
                         'detail':'Registered target word positions include unsupported comparisons; held archive is a separate cohort.',
                         'candidate':value(base+'/matches_provider_order',base+'/registered')})
    files = {'results':data_path, 'provider-clock':provider/'audibility.json', 'native-clock':native/'audibility.json',
             'paired-grade':native/'provider-word-target-comparison.json'}
    captured = load(provider / 'capture-subscription-after.json')
    date = captured['read_at'].split('T', 1)[0]
    duration = comparison['summaries']['separate-validation']['utterance_axes']['duration_s']['strong']
    held = comparison['summaries'].get('dev', {}).get('scripts', 0)
    baseline, candidate = summary['provider'], summary['native']
    manifest={'schema':1,'title':'Phosphor expressive voice · held provider comparison','date':date,
              'scope':f'Original-level direct 24 kHz PCM, prospectively held same-text provider and native controls. {len(cases)} new scripts, {baseline["registered"]} registered clips per route. {held} archived held provider directions separately scored on the native route.',
              'summary':f'Full prospective playback is available. Original provider and native word-exact counts are {baseline["exact"]}/{baseline["registered"]} and {candidate["exact"]}/{candidate["registered"]}. Measured strong delivery median duration deltas from matching neutral are {duration["provider_median_delta"]:+.3f} s for provider and {duration["native_median_delta"]:+.3f} s for native. Direct control and naturalness decisions remain scoped to these measurements.',
              'arms':{'baseline':'ElevenLabs v4','candidate':'Phosphor native'},
              'setup':[{'label':'Phosphor E2 SHA-256','value':pins['e2/model.safetensors']},
                       {'label':'Learned profile SHA-256','value':pins['affect-controls.json']},
                       {'label':'Provider reference','value':'ElevenLabs Sarah, same voice and text within each grade triplet; direct synthesis.'},
                       {'label':'Cohort','value':f'{baseline["registered"]} registered clips per matched prospective route; {len(naudio)} native overall.'}],
              'sources':{key:{'label':key.replace('-',' '),'path':str(path.relative_to(root)),'sha256':digest(path)} for key,path in files.items()},
              'metrics':rows,'audio':{'selection':f'Complete {len(cases)} prospective same-text triplets with different reference voices. All captured original-level native and provider tracks are retained.','examples':examples},
              'method':['Pre-registered new provider scripts excluded from all identified ancestral acoustic, affect and contextual source registrations.','CTC and Whisper independently align original PCM; unsupported words remain in denominators.',
                        'Praat pitch and HNR, measured original-level speech level, independently supported timing and sample duration. Grade differences measured against matching neutral within the same voice.'],
              'qualifications':[{'name':'Naturalness and expressiveness','detail':'Independent audible grade and naturalness judgments remain pending.'},{'name':'Contextual control selection','detail':'Native direct controls bypass conversational selection; separate fitting and deployed speech tests are underway.'},
                                {'name':'Physical microphone and speaker','detail':'This report uses direct synthesis PCM, separate from deployed-device qualification.'}]}
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('native','provider','root','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())
