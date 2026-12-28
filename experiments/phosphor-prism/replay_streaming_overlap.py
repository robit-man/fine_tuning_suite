"""Qualify real native inference overlap using a scoped production service and paced PCM."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import shutil
import socket
import subprocess
from threading import Condition, Thread
import time

from replay_egg_duplex_barge import SpeakerMonitor, AUDIBLE_PEAK
from native_paired_replay import recording, play_pair, overlap_evidence
from training_suite.sophon_vad import SileroSpeechProbability


class Service:
    def __init__(self, process, log):
        self.process = process
        self.log = log
        self.events = []
        self.changed = Condition()
        self.reader = Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        for line in self.process.stdout:
            self.log.write(line)
            self.log.flush()
            if not line.startswith('{'):
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if 'event' in row:
                with self.changed:
                    self.events.append({**row, 'observed_ns': time.monotonic_ns()})
                    self.changed.notify_all()

    def wait(self, predicate, seconds):
        end = time.monotonic() + seconds
        with self.changed:
            while True:
                result = predicate(self.events)
                if result is not None:
                    return result
                if self.process.poll() is not None:
                    raise RuntimeError(f'production service exited with code {self.process.returncode}; see service.log')
                if time.monotonic() >= end:
                    raise TimeoutError('production service missed a required milestone')
                self.changed.wait(min(.2, max(0., end - time.monotonic())))


def event(rows, name):
    return next((row for row in rows if row['event'] == name), None)


def settled_turn(rows, now_ns):
    """Wait for every draft and continuation of one paced input to settle."""
    active = set()
    last_terminal = None
    latest_activity = 0
    for row in rows:
        kind = row['event']
        generation = row.get('generation')
        if kind == 'microphone_reconnecting':
            active.clear()
            last_terminal = None
            continue
        if kind == 'listening' and any(e['event'] == 'microphone_reconnecting' for e in rows):
            last_terminal = row
        elif kind in ('draft_started', 'turn_committed'):
            active.add(generation)
        elif kind in ('draft_revised', 'barge_in', 'turn_complete', 'turn_failed', 'turn_ignored'):
            active.discard(generation)
            if kind in ('turn_complete', 'turn_failed', 'turn_ignored'):
                last_terminal = row
        elif kind not in ('speech_detected', 'interruption_pending', 'interruption_captured', 'interruption_disposition'):
            continue
        latest_activity = row['observed_ns']
    if not active and last_terminal is not None and now_ns - latest_activity >= 1_000_000_000:
        return last_terminal
    return None


def send_recording(endpoint, pcm, vad, *, paired=False):
    # Preserve the original waveform and pace each frame against the capture clock.
    # The validation capture loop supplies silence between packets. For a
    # paired replay the next utterance must start at the monitor trigger.
    data = pcm if paired else bytes(8000) + pcm + bytes(96000)
    speech = []
    stream = vad.fork()
    packets = []
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
        sender.settimeout(3)
        start = time.monotonic_ns()
        for index, offset in enumerate(range(0, len(data), 640)):
            frame = data[offset:offset + 640].ljust(640, b'\0')
            sender.sendto(frame, endpoint)
            now = time.monotonic_ns()
            packets.append(now)
            probabilities = stream(frame)
            if probabilities and max(probabilities) >= .5:
                speech.append(now)
            time.sleep(max(0., (start + (index + 1) * 20_000_000 - time.monotonic_ns()) / 1e9))
    return {'first_packet_ns': packets[0], 'last_packet_ns': packets[-1],
            'speech_start_ns': speech[0] if speech else None,
            'speech_end_ns': speech[-1] if speech else None,
            'voiced_packet_ns': speech, 'packet_count': len(packets), 'packets_ns': packets,
            'input_sha256': hashlib.sha256(pcm).hexdigest(), 'input_frames': (len(pcm) + 639) // 640}


def score(rows, capture, monitor):
    started = [r for r in rows if r['event'] == 'voice_model_started']
    finished = {r.get('request_id'): r for r in rows if r['event'] == 'voice_model_timing'}
    commits = {r['generation']: r['observed_ns'] for r in rows if r['event'] == 'turn_committed'}
    requests = []
    for row in started:
        began = row['observed_ns']
        end = finished.get(row.get('request_id'), {}).get('observed_ns')
        first_content = finished.get(row.get('request_id'), {}).get('first_content_ns')
        commit = commits.get(row.get('generation'))
        requests.append({**row, 'end_ns': end, 'before_commit': commit is not None and began < commit,
                         'first_content_ns': first_content,
                         'first_content_before_end': first_content < capture['speech_end_ns']
                         if first_content is not None and capture['speech_end_ns'] is not None else None,
                         'before_last_voiced_frame': capture['speech_end_ns'] is not None and began < capture['speech_end_ns'],
                         'voiced_frames_during_request': sum(began <= t <= (end or began) for t in capture['voiced_packet_ns'])})
    first = event(rows, 'first_non_silent_pcm')
    rendered = event(rows, 'first_generated_pcm')
    generated = event(rows, 'speculative_speech_pcm')
    generation_commit = commits.get(generated.get('generation')) if generated else None
    terminal = [r for r in rows if r['event'] in ('turn_complete', 'turn_failed', 'turn_ignored')]
    audible = next((b for b in monitor.blocks if b['peak'] >= AUDIBLE_PEAK and
                    b['read_ns'] >= capture['first_packet_ns']), None)
    return {'requests': requests, 'commits': commits, 'capture': capture,
            'preview': [r for r in rows if r['event'] in ('preview_started', 'preview_prefix',
                                                          'preview_pcm', 'preview_matched')],
            'first_pcm_after_commit_s': first.get('after_turn_commit_s') if first else None,
            'first_generated_pcm_after_commit_s': rendered.get('after_turn_commit_s') if rendered else None,
            'first_held_pcm_after_commit_s': (generated['observed_ns'] - generation_commit) / 1e9
            if generated and generation_commit is not None else None,
            'first_speaker_after_speech_s': (audible['read_ns'] - capture['speech_end_ns']) / 1e9
            if audible and capture['speech_end_ns'] is not None else None,
            'speaker_audible': audible is not None, 'terminal': terminal,
            'playback_buffers': [r for r in rows if r['event'] == 'voice_playback_buffer'],
            'playback_refills': [r for r in rows if r['event'] == 'voice_playback_refill_requested'],
            'replies': [r.get('text') for r in rows if r['event'] == 'voice_reply_prepared'],
            'progress': [r.get('text') for r in rows if r['event'] == 'voice_progress_prepared'],
            'floor_decisions': [r for r in rows if r['event'] == 'duplex_turn_assessed'],
            'tool_calls': [r for r in rows if r['event'] in ('tool_dispatch', 'tool_dispatch_end')],
            'precommit_tool_calls': [r for r in rows if r['event'] == 'tool_dispatch' and
                                     r['observed_ns'] < commits.get(r.get('generation'), float('inf'))],
            'scope': 'paced PCM into deployed production capture loop; private PipeWire speaker monitor; event receipt clock'}


def instrument_released_parent(source, root):
    """Observe first streamed content in an isolated copy of the released 9B service."""
    original = source / "sophon_harness/ornith.py"
    if hashlib.sha256(original.read_bytes()).hexdigest() != "9119e6c04bfbd3d67c5c222ec81d3f4bdce23521e00421e572786034baf34a28":
        raise ValueError("unregistered parent version")
    destination = root / "parent"
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    module = destination / "sophon_harness/ornith.py"
    text = module.read_text()
    patches = [
        ("                    stream = ProgressChatStream(progress)",
         "                    first_content_ns = None\n                    stream = ProgressChatStream(progress)"),
        ("                            stream.feed(json.loads(line[6:]))",
         "                            stream.feed(json.loads(line[6:]))\n"
         "                            if first_content_ns is None and any(stream.parts):\n"
         "                                first_content_ns = time.monotonic_ns()"),
        ("                    return httpx.Response(response.status_code, json=stream.response(), request=request)",
         "                    return httpx.Response(response.status_code, json=stream.response(), request=request,\n"
         "                                          extensions={'first_content_ns': first_content_ns})"),
        ("                                body = response.json()\n                                usage = body.get",
         "                                if response.extensions.get('first_content_ns'):\n"
         "                                    fields['first_content_ns'] = response.extensions['first_content_ns']\n"
         "                                body = response.json()\n                                usage = body.get"),
    ]
    for before, after in patches:
        if text.count(before) != 1:
            raise ValueError("ambiguous released parent timing probe")
        text = text.replace(before, after)
    compile(text, str(module), "exec")
    module.write_text(text)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--start-case', help='First registered case in a new session after a failed capture')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--context', type=int, default=8192)
    parser.add_argument('--talker-memory-mib', type=int, required=True)
    parser.add_argument('--candidate-projector', type=Path)
    parser.add_argument('--candidate-attention', type=Path)
    parser.add_argument('--candidate-turn', type=Path)
    parser.add_argument('--model-floor', action='store_true', help='Use the active 9B backplane for both native questions and replies')
    parser.add_argument('--candidate-turn-device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--response-version', choices=('1', '2', '3', 'native'), default='1')
    admission = parser.add_mutually_exclusive_group()
    admission.add_argument('--direct-response', action='store_true')
    admission.add_argument('--stream-response', action='store_true')
    admission.add_argument('--stream-evidence', action='store_true')
    admission.add_argument('--stream-admission', action='store_true')
    admission.add_argument('--stream-incremental', action='store_true')
    admission.add_argument('--stream-private', action='store_true')
    admission.add_argument('--stream-private-direct', action='store_true')
    admission.add_argument('--stream-private-evidence', action='store_true')
    parser.add_argument('--playback-prebuffer-ms', type=int, choices=range(0, 2001), metavar='0..2000')
    parser.add_argument('--released-parent', action='store_true')
    parser.add_argument('--harness-source', type=Path)
    parser.add_argument('--suite-source', type=Path)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != args.gpu:
        raise ValueError('Phosphor replay requires the exact broker GPU scope')
    if args.released_parent and (args.candidate_turn or args.candidate_projector or args.model_floor):
        parser.error('the released parent uses installed weights and its original service configuration')
    if args.candidate_attention and not args.model_floor:
        parser.error('native attention requires the corresponding model and projector')
    if args.model_floor:
        if args.candidate_turn or not (args.suite_source and args.harness_source and args.candidate_projector):
            parser.error('native model floor requires a pinned native model and no second detector')
        if args.response_version != 'native' or not args.stream_private_direct:
            parser.error('native model floor requires private direct speech')
        os.environ.update(PHOSPHOR_TEST_MODEL_FLOOR='phosphor', PHOSPHOR_NATIVE_DUPLEX_TIMING='1',
                          PHOSPHOR_TEST_THINKER_SLOTS='2')
    args.out.mkdir(parents=True, exist_ok=True)
    provenance = {'panel_sha256': hashlib.sha256(args.panel.read_bytes()).hexdigest(),
                  'gpu': args.gpu, 'context': args.context, 'talker_memory_mib': args.talker_memory_mib,
                  'cpu_affinity_count': len(os.sched_getaffinity(0)), 'cpu_count': os.cpu_count(),
                  'omp_num_threads': os.environ.get('OMP_NUM_THREADS'), 'arguments': vars(args)}
    if args.candidate_attention:
        from qualify_native_acoustic_checkpoint import digest
        provenance['attention_sha256'] = digest(args.candidate_attention)
        provenance['projector_sha256'] = digest(args.candidate_projector)
    for name, source in (('harness', args.harness_source), ('suite', args.suite_source)):
        if source is not None:
            provenance[name + '_commit'] = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    (args.out / 'replay-provenance.json').write_text(json.dumps(provenance, default=str, indent=2) + '\n')
    # The installed runtime uses three fixed loopback ports. Serialize local
    # private replays, including their temporary audio routes, across GPU scopes.
    lock_dir = Path(os.environ.get('XDG_RUNTIME_DIR') or f'/run/user/{os.getuid()}')
    replay_lock = (lock_dir / 'phosphor-overlap-replay.lock').open('a')
    try:
        fcntl.flock(replay_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError('another private Phosphor production replay is active') from error
    for port in (18213, 18214, 18215):
        with socket.socket() as probe:
            try:
                probe.bind(('127.0.0.1', port))
            except OSError as error:
                raise RuntimeError(f'Phosphor production replay requires free loopback port {port}') from error
    root = args.out / 'runtime'
    root.mkdir(mode=0o700)
    state = root / 'state'
    state.mkdir(mode=0o700)
    source_name, sink_name = 'phosphor_overlap_input', 'phosphor_overlap_output'
    modules = []
    process = None
    service = None
    log = None
    try:
        for name in (source_name, sink_name):
            modules.append(subprocess.check_output(['pactl', 'load-module', 'module-null-sink',
                                                    'sink_name=' + name, 'rate=48000'], text=True).strip())
        profile = json.loads((args.runtime / 'current/ornith-profile.example.json').read_text())
        profile.update(live_validation_audio=True, log_voice_diagnostics=True)
        if args.playback_prebuffer_ms is not None:
            profile['playback_prebuffer_ms'] = args.playback_prebuffer_ms
        (root / 'profile.json').write_text(json.dumps(profile) + '\n')
        original = (args.runtime / 'service.env').read_text().splitlines()
        talker_python = next(shlex.split(line.partition('=')[2])[0] for line in original
                             if line.startswith('talker_python='))
        # Use the released Talker's own memory budget flag on a shared GPU.
        # The stock launcher otherwise sizes its warmup against total card VRAM.
        wrapper = root / 'talker-python'
        wrapper.write_text('#!/bin/sh\nexec ' + shlex.quote(talker_python) +
                           ' "$@" --memory-mib ' + str(args.talker_memory_mib) + '\n')
        wrapper.chmod(0o700)
        changes = {'state': str(state), 'profile': str(root / 'profile.json'), 'microphone': source_name + '.monitor',
                   'speaker': sink_name, 'gpu': args.gpu, 'context': str(args.context), 'performance_profile': 'auto',
                   'talker_python': str(wrapper)}
        original_values = {line.partition('=')[0]: shlex.split(line.partition('=')[2]) for line in original
                           if line.partition('=')[0] in ('sources', 'weights', 'code')}
        if args.released_parent:
            parent = Path(original_values["code"][0]).resolve(strict=True)
            if parent != (args.runtime / "current").resolve(strict=True):
                raise ValueError("released service and current package differ")
            changes["code"] = str(instrument_released_parent(parent, root))
            provenance["released_parent"] = str(parent)
            provenance["parent_probe_sha256"] = hashlib.sha256(
                (Path(changes["code"]) / "sophon_harness/ornith.py").read_bytes()).hexdigest()
            (args.out / "replay-provenance.json").write_text(json.dumps(provenance, default=str, indent=2) + "\n")
        if args.candidate_projector or args.candidate_turn:
            if not args.harness_source or not args.suite_source:
                raise ValueError('candidate qualification requires exact harness and suite source paths')
            weights = root / 'weights'
            weights.mkdir()
            original_weights = Path(original_values['weights'][0])
            for item in original_weights.iterdir():
                if item.name != 'backplane' and not (args.candidate_turn and item.name == 'voice-components'):
                    (weights / item.name).symlink_to(item)
            (weights / 'backplane').mkdir()
            (weights / 'backplane/model-q4_k_m.gguf').symlink_to(original_weights / 'backplane/model-q4_k_m.gguf')
            projector = args.candidate_projector or original_weights / 'backplane/mmproj-bf16.gguf'
            (weights / 'backplane/mmproj-bf16.gguf').symlink_to(projector.resolve())
            if args.candidate_attention:
                (weights / 'backplane/attention.gguf').symlink_to(args.candidate_attention.resolve(strict=True))
            if args.candidate_turn:
                os.environ['PHOSPHOR_DUPLEX_TEST_DEVICE'] = args.candidate_turn_device
                component_root = original_weights / 'voice-components'
                candidate_root = weights / 'voice-components'
                candidate_root.mkdir()
                for variant in component_root.iterdir():
                    if variant.name != 'Phosphor':
                        (candidate_root / variant.name).symlink_to(variant)
                        continue
                    destination = candidate_root / variant.name
                    destination.mkdir()
                    for entry in variant.iterdir():
                        if entry.name != 'speech':
                            (destination / entry.name).symlink_to(entry)
                    (destination / 'speech').mkdir()
                    for entry in (variant / 'speech').iterdir():
                        if entry.name != 'duplex-turn':
                            (destination / 'speech' / entry.name).symlink_to(entry)
                    (destination / 'speech/duplex-turn').symlink_to(args.candidate_turn.resolve())
            sources = root / 'sources'
            sources.mkdir()
            for item in Path(original_values['sources'][0]).iterdir():
                (sources / item.name).symlink_to(args.suite_source.resolve() if item.name == 'fine_tuning_suite' else item)
            changes.update(weights=str(weights), sources=str(sources), code=str(args.harness_source.resolve()))
            if args.candidate_projector:
                os.environ['PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE'] = args.response_version
                if args.direct_response:
                    os.environ['PHOSPHOR_SPECULATIVE_REPLY_ADMISSION'] = 'direct'
                elif args.stream_response:
                    os.environ['PHOSPHOR_SPECULATIVE_REPLY_ADMISSION'] = 'stream'
                elif args.stream_evidence:
                    os.environ['PHOSPHOR_SPECULATIVE_REPLY_ADMISSION'] = 'stream-evidence'
                elif args.stream_admission:
                    os.environ['PHOSPHOR_SPECULATIVE_REPLY_ADMISSION'] = 'stream-admission'
                    os.environ['PHOSPHOR_TEST_THINKER_SLOTS'] = '2'
                elif args.stream_incremental:
                    os.environ['PHOSPHOR_SPECULATIVE_REPLY_ADMISSION'] = 'stream-incremental'
                    os.environ['PHOSPHOR_TEST_THINKER_SLOTS'] = '2'
                elif args.stream_private:
                    os.environ['PHOSPHOR_SPECULATIVE_REPLY_ADMISSION'] = 'stream-private'
                    os.environ['PHOSPHOR_TEST_THINKER_SLOTS'] = '2'
                elif args.stream_private_direct:
                    os.environ['PHOSPHOR_SPECULATIVE_REPLY_ADMISSION'] = 'stream-private-direct'
                elif args.stream_private_evidence:
                    os.environ['PHOSPHOR_SPECULATIVE_REPLY_ADMISSION'] = 'stream-private-evidence'
        (root / 'service.env').write_text('\n'.join(
            line.partition('=')[0] + '=' + shlex.quote(changes[line.partition('=')[0]])
            if line.partition('=')[0] in changes else line for line in original) + '\n')
        os.chmod(root / 'service.env', 0o600)
        vad = SileroSpeechProbability(args.runtime / 'sources/sophon_realtime/e2e/config/silero_vad.onnx')
        log = (args.out / 'service.log').open('w', buffering=1)
        service_code = Path(changes.get('code', original_values['code'][0]))
        process = subprocess.Popen(['bash', str(service_code / 'scripts/run_service.sh'),
                                    str(root / 'service.env'), '--scoped'], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        service = Service(process, log)
        ready = service.wait(lambda rows: event(rows, 'voice_validation_ready'), 300)
        service.wait(lambda rows: event(rows, 'listening'), 60)
        if args.model_floor:
            policy = event(service.events, 'duplex_turn_policy_ready')
            if not policy or policy.get('decision_model') != 'phosphor':
                raise RuntimeError('Requested native turn policy did not start')
        (args.out / 'ready').write_text(str(process.pid) + '\n')
        panel = json.loads(args.panel.read_text())
        if args.start_case:
            panel = panel[next(index for index, row in enumerate(panel) if row["id"] == args.start_case):]
        for index, case in enumerate(panel):
            pcm = recording(args.panel.parent, case.get('initial', case))
            pair = None
            directory = args.out / case['id']
            directory.mkdir()
            start = len(service.events)
            with SpeakerMonitor(sink_name, directory / 'speaker.wav', sample_rate=24000) as monitor:
                time.sleep(.2)
                capture = send_recording(ready['socket'], pcm, vad, paired='followup' in case)
                fault = None
                if 'followup' in case:
                    try:
                        pair = play_pair(case, args.panel.parent, service, start, monitor,
                                         lambda audio: send_recording(ready['socket'], audio, vad, paired=True), prism=False)
                    except TimeoutError as exc:
                        fault = str(exc)
                try:
                    service.wait(lambda rows: settled_turn(rows[start:], time.monotonic_ns()), 240)
                    settled_case = True
                except TimeoutError as exc:
                    settled_case = False
                    fault = str(exc)
                time.sleep(.3)
            rows = service.events[start:]
            if any(row["event"] == "microphone_reconnecting" for row in rows):
                fault = "capture route reset during the trial"
            result = score(rows, capture, monitor)
            if 'followup' in case:
                result['overlap'] = overlap_evidence(pair, rows, monitor.blocks, prism=False)
            (directory / 'speaker-blocks.json').write_text(json.dumps(monitor.blocks) + '\n')
            result.update(case=case, error=fault, independent_processors=len(os.sched_getaffinity(0)))
            (directory / 'events.json').write_text(json.dumps(rows, indent=2) + '\n')
            (directory / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps({'done': index + 1, 'total': len(panel), 'case': case['id'], 'error': fault,
                              'requests': len(result['requests']), 'first_pcm_s': result['first_pcm_after_commit_s'],
                              'requests_before_last_voice': sum(r['before_last_voiced_frame'] for r in result['requests'])}),
                  flush=True)
            if not settled_case:
                for skipped in panel[index + 1:]:
                    remaining = args.out / skipped["id"]
                    remaining.mkdir()
                    (remaining / "summary.json").write_text(json.dumps(
                        {"case": skipped, "error": "unattempted after preceding replay timeout"}) + "\n")
                break
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=25)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if service is not None:
            service.reader.join(timeout=5)
        if log is not None:
            log.close()
        for module in reversed(modules):
            subprocess.run(['pactl', 'unload-module', module], check=False)
        replay_lock.close()


def stop_requested(_signum, _frame):
    raise KeyboardInterrupt('Qualification stop requested')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, stop_requested)
    main()
