"""Run frozen recorded-audio requests through the resident native voice service.

Use a separate PulseAudio null output for the large panel. Real device changes
come only from model-native tool calls. Keep original returned PCM and full
receipts, and validate requested files independently after each turn.
"""
import argparse
import asyncio
import csv
import hashlib
import inspect
import json
from pathlib import Path
import time
from zipfile import BadZipFile, ZipFile


ROOT = Path('/eval/fine-tuning-suite/phosphor-harness-runtime')


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def all_cases(panel):
    return [turn for group in panel['sessions'] for turn in group['turns']]


def fixtures(panel, receipt):
    import numpy as np
    from scipy.signal import resample_poly
    from training_suite.sophon_speech import SophonSpeech, SAMPLE_RATE
    from sophon_harness.voice_sources import VoiceSources

    voice = VoiceSources(ROOT / 'state').selected()
    talker = SophonSpeech('ws://127.0.0.1:19694/tts', voice=voice)
    folder = receipt / 'input'
    folder.mkdir(exist_ok=True)
    catalog = []
    for case in all_cases(panel):
        target = folder / (case['id'] + '.pcm')
        if not target.exists():
            original = b''.join(talker.frames(case['text'], 'en'))
            samples = np.frombuffer(original, dtype='<i2').astype(np.float64)
            pcm = np.clip(np.round(resample_poly(samples, 16000, SAMPLE_RATE)), -32768, 32767).astype('<i2')
            target.write_bytes(pcm.tobytes())
        payload = target.read_bytes()
        if not payload or len(payload) % 2:
            raise ValueError(f'invalid recorded input {case["id"]}')
        catalog.append({'id': case['id'], 'sha256': hashlib.sha256(payload).hexdigest(), 'seconds': len(payload) / 32000, 'voice': voice})
        atomic_json(receipt / 'fixtures.json', catalog)
        print('FIXTURE', len(catalog), '/', panel['turn_count'], case['id'], flush=True)


def boundary_audit(panel, receipt):
    from training_suite.sophon_vad import SileroSpeechProbability, SophonVoiceBoundaries
    from training_suite.sophon_live_client import INPUT_FRAME_BYTES
    from sophon_harness.preferences import read_preferences

    settings = json.loads((ROOT / 'selection.json').read_text())['prism']
    silence = read_preferences(ROOT).get('silence_ms', settings['silence_ms'])
    model = SileroSpeechProbability(ROOT / 'sources-3c2fa71b8b565ba8/sophon_realtime/e2e/config/silero_vad.onnx')
    rows = []
    for case in all_cases(panel):
        pcm = bytes(12800) + (receipt / 'input' / (case['id'] + '.pcm')).read_bytes() + bytes(64000)
        detector = SophonVoiceBoundaries(model.fork(), commit_silence_ms=silence, draft_silence_ms=min(192, silence-32))
        events = []
        for index, start in enumerate(range(0, len(pcm), INPUT_FRAME_BYTES)):
            for event in detector.feed(index, pcm[start:start + INPUT_FRAME_BYTES].ljust(INPUT_FRAME_BYTES, b'\0')):
                events.append({'kind': event.kind, 'time_s': event.detected_at_seq * INPUT_FRAME_BYTES / 32000 - .4,
                               'through_seq': event.through_seq})
        rows.append({'id': case['id'], 'commits': [e for e in events if e['kind'] == 'commit'], 'events': events})
    atomic_json(receipt / 'input-vad-audit.json', rows)
    print('VAD boundary audit single commits', sum(len(row['commits']) == 1 for row in rows), '/', len(rows))


def seed_workspace(panel, workspace):
    for group in panel['sessions']:
        if group['setup']:
            folder = workspace / group['session']
            folder.mkdir(parents=True, exist_ok=False)
            for filename, text in group['setup'].items():
                (folder / filename).write_text(text)


def check_artifact(case, workspace):
    checks = {}
    try:
        if 'file' in case:
            path = workspace / case['file']
            checks['content'] = path.is_file() and path.read_text().rstrip('\n') == case['content'].rstrip('\n')
        if 'exists' in case:
            checks['exists'] = (workspace / case['exists']).is_file()
        if 'absent' in case:
            checks['absent'] = not (workspace / case['absent']).exists()
        if 'csv' in case:
            with (workspace / case['csv']).open(newline='') as handle:
                checks['csv'] = list(csv.reader(handle)) == case['rows']
        if 'archive' in case or 'archive_any' in case:
            files = [workspace / case['archive']] if 'archive' in case else list((workspace / case['archive_any']).glob('*.zip'))
            checks['archive'] = False
            for path in files:
                if not path.is_file():
                    continue
                with ZipFile(path) as archive:
                    actual = {Path(name).name: archive.read(name).decode() for name in archive.namelist() if not name.endswith('/')}
                    checks['archive'] |= (archive.testzip() is None and len([name for name in archive.namelist() if not name.endswith('/')]) == len(case['members'])
                                          and actual == case['members'])
    except (OSError, ValueError, UnicodeError, RuntimeError, BadZipFile) as error:
        checks['error'] = str(error)
    return checks


async def qualify(panel, receipt, workspace, sink, timeout):
    from training_suite.sophon_speech import SAMPLE_RATE
    from training_suite.sophon_live_client import run_live, INPUT_FRAME_BYTES
    from training_suite.sophon_acoustic_websocket import read_acoustic_token
    from training_suite.sophon_vad import SileroSpeechProbability, SophonVoiceBoundaries
    from sophon_harness.reasoning import read_reasoning
    from sophon_harness.preferences import read_preferences
    from websockets.exceptions import WebSocketException

    selection = json.loads((ROOT / 'selection.json').read_text())['prism']
    preferences = read_preferences(ROOT)
    token = read_acoustic_token(Path(selection['token_file']))
    vad_path = ROOT / 'sources-3c2fa71b8b565ba8/sophon_realtime/e2e/config/silero_vad.onnx'
    silence = preferences.get('silence_ms', selection.get('silence_ms', 512))
    prebuffer = preferences.get('buffer_ms', selection.get('prebuffer_ms', 0))
    out = receipt / 'results'
    out.mkdir(exist_ok=True)
    total = panel['turn_count']
    started = time.monotonic()
    completed = 0

    async def conversation(group, turns, resumed):
        rows = []
        active = None
        done = asyncio.Event()
        raw_by_generation = {}
        output_generation = None
        capture = None
        failure = None

        class Writer:
            def __init__(self, stream, data):
                self.stream = stream
                self.data = data

            def write(self, value):
                self.data.extend(value)
                self.stream.write(value)

            async def drain(self):
                await self.stream.drain()

            def close(self):
                self.stream.close()

        class Player:
            def __init__(self, process, data):
                self.process = process
                self.stdin = Writer(process.stdin, data)

            @property
            def returncode(self):
                return self.process.returncode

            def kill(self):
                self.process.kill()

            def terminate(self):
                self.process.terminate()

            async def wait(self):
                return await self.process.wait()

        async def open_player():
            process = await asyncio.create_subprocess_exec('pacat', '--playback', '--raw', f'--rate={SAMPLE_RATE}',
                '--format=s16le', '--channels=1', '--latency-msec=160', '--client-name=Phosphor qualification',
                f'--device={sink}', stdin=asyncio.subprocess.PIPE)
            return Player(process, raw_by_generation.setdefault(output_generation, bytearray()))

        def report(text):
            if active is not None:
                active['replies_by_generation'].setdefault(str(active.get('latest_generation')), []).append(text)

        def log(event):
            nonlocal output_generation
            if active is None:
                return
            kind = event.get('type')
            generation = event.get('generation')
            if kind in {'input.committed', 'response.tool.call', 'tool.result', 'response.text.final',
                        'client.first_pcm_received', 'client.playback_opened', 'client.playback_drained',
                        'client.speech_detected', 'response.done', 'response.cancel', 'error',
                        'input.rejected', 'client.playback_aborted'}:
                active['events'].append({**event, 'time': time.monotonic()})
            if kind == 'input.committed':
                active['latest_generation'] = generation
                done.clear()
            elif kind in {'client.speech_detected', 'response.cancel'}:
                # A pause within one input can cause native re-commit. Keep
                # sending the complete original PCM and retain the cancel event.
                done.clear()
            elif kind == 'client.first_pcm_received':
                output_generation = generation
            elif generation == active.get('latest_generation') and (
                    kind == 'client.playback_drained' or
                    (kind == 'response.done' and (event.get('status') not in {'ok', 'cancelled'}
                     or event.get('reason') == 'conversation_ignored'))):
                done.set()

        def finish(case, error):
            nonlocal completed, active
            if active is None:
                return
            generation = active.get('latest_generation')
            def clock(kind, *, final=True):
                return next((event['time'] for event in active['events'] if event['type'] == kind and
                             (not final or event.get('generation') == generation)), None)
            commit, first, drain = (clock(kind) for kind in ('input.committed', 'client.first_pcm_received', 'client.playback_drained'))
            initial_commit = clock('input.committed', final=False)
            raw = raw_by_generation.get(generation, bytearray())
            active['reply'] = active['replies_by_generation'].get(str(generation), [])
            ignored = any(event['type'] == 'response.done' and event.get('generation') == generation
                          and event.get('reason') == 'conversation_ignored' for event in active['events'])
            active.update(error=error, disposition='ignored' if ignored else None, generated_pcm_seconds=len(raw) / (2 * SAMPLE_RATE),
                          commit_to_first_pcm_s=first-commit if first and commit else None,
                          initial_commit_to_final_pcm_s=first-initial_commit if first and initial_commit else None,
                          commit_to_drain_s=drain-commit if drain and commit else None,
                          committed_generations=sum(event['type'] == 'input.committed' for event in active['events']),
                          elapsed_s=time.monotonic()-active['started'], artifact_checks=check_artifact(case, workspace))
            (out / (case['id'] + '.pcm')).write_bytes(raw)
            for prior_generation, prior_pcm in raw_by_generation.items():
                if prior_generation != generation:
                    (out / f"{case['id']}-generation-{prior_generation}.pcm").write_bytes(prior_pcm)
            atomic_json(out / (case['id'] + '.json'), active)
            completed += 1
            rows.append(active)
            print('RESULT', completed, '/', total, case['id'], 'first_pcm=', active['commit_to_first_pcm_s'],
                  'error=', error, 'reply=', ' '.join(active['reply'])[:180], 'checks=', active['artifact_checks'], flush=True)
            atomic_json(receipt / 'progress.json', {'completed': completed, 'total': total,
                'elapsed_s': time.monotonic()-started, 'eta_s': (time.monotonic()-started)/completed*(total-completed),
                'last_id': case['id'], 'last_error': error})
            active = None

        async def frames():
            nonlocal active, raw_by_generation, output_generation, capture, failure
            for case in turns:
                done.clear()
                raw_by_generation = {}
                output_generation = None
                stimulus = (receipt / 'input' / (case['id'] + '.pcm')).read_bytes()
                active = {'id': case['id'], 'session': group['session'], 'category': group['category'],
                          'text': case['text'], 'started': time.monotonic(), 'reply': [], 'events': [],
                          'replies_by_generation': {}, 'stimulus_sha256': hashlib.sha256(stimulus).hexdigest(),
                          'session_reconnected': resumed, 'sink': sink}
                capture = case
                payload = bytes(12800) + stimulus + bytes(64000)
                offset = 0
                deadline = time.monotonic()
                while (offset < len(payload) or not done.is_set()) and time.monotonic()-active['started'] < (timeout + 60 if group['category'] in {'files', 'code', 'web'} else timeout):
                    yield payload[offset:offset+INPUT_FRAME_BYTES].ljust(INPUT_FRAME_BYTES, b'\0')
                    offset += INPUT_FRAME_BYTES
                    deadline += INPUT_FRAME_BYTES / 32000
                    await asyncio.sleep(max(0, deadline-time.monotonic()))
                latest = active.get('latest_generation')
                ignored = any(event['type'] == 'response.done' and event.get('generation') == latest
                              and event.get('reason') == 'conversation_ignored' for event in active['events'])
                drained = any(event['type'] == 'client.playback_drained' and event.get('generation') == latest
                              for event in active['events'])
                expected_ignore = case.get('expected_disposition') == 'ignored'
                if ignored:
                    allowable = expected_ignore or case.get('expected_disposition') == 'either'
                    had_effects = any(raw_by_generation.values()) or any(
                        event['type'] in {'response.tool.call', 'tool.result'} for event in active['events'])
                    error = None if allowable and not had_effects else 'unexpected_conversation_ignore'
                elif drained:
                    error = 'expected_conversation_ignore' if expected_ignore else None
                else:
                    error = 'turn_timeout_or_failed_playback'
                finish(case, error)
                if error:
                    failure = error
                    return
                # Let the native client send its playback completion fence before the next utterance.
                for _ in range(20):
                    yield bytes(INPUT_FRAME_BYTES)
                    await asyncio.sleep(INPUT_FRAME_BYTES / 32000)

        try:
            bounds = SophonVoiceBoundaries(SileroSpeechProbability(vad_path), draft_silence_ms=min(192, silence-32), commit_silence_ms=silence)
            kwargs = {'reasoning': lambda: read_reasoning(ROOT)} if 'reasoning' in inspect.signature(run_live).parameters else {}
            await run_live(selection['url'], frames(), bounds, open_player, report, log, token=token,
                           prebuffer_ms=prebuffer, trace_tools=True, trace_final_text=True, **kwargs)
        except (RuntimeError, OSError, ValueError, TimeoutError, WebSocketException) as error:
            failure = f'{type(error).__name__}: {error}'
            if active is not None:
                finish(capture, failure)
            else:
                print('CONNECTION FAILURE', group['session'], failure, flush=True)
        return len(rows), failure

    for group in panel['sessions']:
        turns = group['turns']
        # Existing result files are immutable. A resumed evaluation starts a
        # new acoustic connection, recording loss of the earlier turn context.
        remaining = [case for case in turns if not (out / (case['id'] + '.json')).exists()]
        completed += len(turns)-len(remaining)
        resumed = len(remaining) != len(turns)
        while remaining:
            consumed, failure = await conversation(group, remaining, resumed)
            if consumed == 0:
                # Admission errors have not consumed a request. Record the
                # attempt and allow the last connection to drain before retry.
                with (receipt / 'admission.jsonl').open('a') as handle:
                    handle.write(json.dumps({'session': group['session'], 'failure': failure, 'time': time.time()})+'\n')
                await asyncio.sleep(8)
                consumed, failure = await conversation(group, remaining, resumed)
                if consumed == 0:
                    case = remaining[0]
                    atomic_json(out / (case['id']+'.json'), {'id': case['id'], 'session': group['session'], 'text': case['text'],
                        'reply': [], 'events': [], 'error': failure or 'admission_failure', 'session_reconnected': resumed})
                    consumed = 1
                    completed += 1
            remaining = remaining[consumed:]
            resumed = True
            if failure and remaining:
                await asyncio.sleep(5)
        await asyncio.sleep(0.7)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('receipt', type=Path)
    parser.add_argument('mode', choices=['fixtures', 'seed', 'run', 'audit-boundaries'])
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--sink')
    parser.add_argument('--timeout', type=int, default=120)
    args = parser.parse_args()
    panel = json.loads((args.receipt / 'panel.json').read_text())
    if args.mode == 'fixtures':
        fixtures(panel, args.receipt)
    elif args.mode == 'audit-boundaries':
        boundary_audit(panel, args.receipt)
    elif args.mode == 'seed':
        seed_workspace(panel, args.workspace)
    else:
        asyncio.run(qualify(panel, args.receipt, args.workspace, args.sink, args.timeout))
