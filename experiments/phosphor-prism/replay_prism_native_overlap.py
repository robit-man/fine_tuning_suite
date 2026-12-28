"""Private native Prism production-client replay with pinned model weights and virtual audio routes."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time
import wave

from plan_prism_native_scope import plan
from replay_egg_duplex_barge import SpeakerMonitor, AUDIBLE_PEAK
from replay_streaming_overlap import Service
from native_paired_replay import recording, play_pair, overlap_evidence
from training_suite.sophon_vad import SileroSpeechProbability


def free_ports(count):
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(count)]
        for probe in sockets:
            probe.bind(('127.0.0.1', 0))
        return [probe.getsockname()[1] for probe in sockets]


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def launch(stack, command, log, *, env=None):
    stream = stack.enter_context(log.open('w', buffering=1))
    process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
    stack.callback(stop, process)
    return process


def wait_for(check, process, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return
        if process.poll() is not None:
            raise RuntimeError(f'native Prism service exited {process.returncode}')
        time.sleep(.5)
    raise TimeoutError('native Prism service did not become ready')


def listening(port):
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=.3):
            return True
    except OSError:
        return False


def settled(rows):
    active, pcm = set(), set()
    last = None
    committed = False
    for row in rows:
        kind, generation = row['event'], row.get('generation')
        if kind == 'microphone_reconnecting':
            active.clear()
            last = None
            continue
        if kind == 'listening' and any(e["event"] == "microphone_reconnecting" for e in rows):
            last = row
            committed = True
        elif kind == 'input.committed':
            # A new speech onset drops private drafts without a response.cancel
            # event. Only committed generations require playback or cancellation.
            active.add(generation)
            committed = True
        elif kind == 'client.first_pcm_received':
            pcm.add(generation)
        elif kind in ('response.cancel', 'client.playback_drained', 'client.playback_aborted', 'playback.acknowledged'):
            active.discard(generation)
            last = row
        elif kind == 'response.done' and (row.get('status') != 'ok' or generation not in pcm):
            active.discard(generation)
            last = row
        else:
            continue
        latest = row['observed_ns']
    if committed and last is not None and not active and time.monotonic_ns() - latest >= 1_000_000_000:
        return last
    return None


def last_voiced(path, monitor, vad):
    detector = vad.fork()
    spoken = []
    with wave.open(str(path)) as stream:
        for block in monitor.blocks:
            pcm = stream.readframes(block['pcm_bytes'] // 2)
            if len(pcm) != 640:
                continue
            probabilities = detector(pcm)
            if probabilities and max(probabilities) >= .5:
                spoken.append(block['read_ns'])
    return spoken


def native_turn_trace(path, rows, voiced, *, offset=0):
    """Join the backend's native clock to the actual recorded input frames."""
    generations = {r['generation'] for r in rows if r['event'] in ('input.staged', 'input.previewed')}
    phases, decodes = [], []
    with path.open("rb") as stream:
        stream.seek(offset)
        records = stream.read().decode(errors="replace").splitlines()
    for line in records:
        if not line.startswith('{'):
            continue
        event = json.loads(line)
        if event.get('generation') not in generations:
            continue
        if event.get('type') == 'trace.turn.timing' or event.get('activity_event'):
            phases.append(event)
        elif event.get('type') == 'trace.turn.decode':
            start, end = event['prefill_started_ns'], event['decode_finished_ns']
            decodes.append({**event, 'before_last_voiced_frame': bool(voiced and start < voiced[-1]),
                            'voiced_frames_during_request': sum(start <= t <= end for t in voiced)})
    return phases, decodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('runtime', 'profile', 'panel', 'out', 'harness-source', 'suite-source'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--scope-mib', type=int, required=True)
    parser.add_argument('--portable', action='store_true')
    parser.add_argument('--resident-experts', action='store_true',
                        help='Use resident expert banks with the minimum group-128 int8 storage needed to fit')
    floor = parser.add_mutually_exclusive_group()
    floor.add_argument('--candidate-turn', type=Path)
    floor.add_argument('--model-floor', action='store_true', help='Use the resident Prism backplane for both turn questions and replies')
    parser.add_argument('--incremental-speech', action='store_true')
    parser.add_argument('--native-direct-stream', action='store_true')
    parser.add_argument('--stable-native-prefix', action='store_true')
    parser.add_argument('--reference-recurrent-kernels', action='store_true')
    parser.add_argument('--start-case', help='First registered input in a new capture session')
    parser.add_argument('--case', action='append', default=[], help='Retry an individual registered input')
    parser.add_argument('--host-expert-cpu-threads', type=int, default=0)
    parser.add_argument('--host-expert-cpu-prefill', action='store_true')
    parser.add_argument('--fused-bf16-experts', action='store_true')
    parser.add_argument('--decoder-kernel-path', action='append', type=Path, default=[])
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != args.gpu:
        raise ValueError('native Prism replay requires the exact broker GPU scope')
    if args.resident_experts and not args.model_floor:
        parser.error("resident experts require the same native model for floor and speech")
    args.out.mkdir(parents=True, exist_ok=True)
    root = args.out / 'runtime'
    root.mkdir(mode=0o700)
    state = root / 'state'
    state.mkdir(mode=0o700)
    workspace = state / 'workspace'
    workspace.mkdir(mode=0o700)
    profile = json.loads(args.profile.read_text())
    if args.portable:
        base = args.profile.resolve().parent
        for key in ("model", "connector", "donor_config"):
            profile[key] = str((base / profile[key]).resolve(strict=True))
        for values, key in ((profile["qwen4"]["adapter"], "path"), (profile["prism_video"], "processor")):
            values[key] = str((base / values[key]).resolve(strict=True))
    if args.model_floor:
        profile["qwen4"].update(native_direct_stream=True, incremental_speech=True, stable_native_prefix=True)
        # Replan native placement for the selected model and its Talker.
        profile["qwen4"]["host_expert_layers"] = 0
    if args.incremental_speech or args.native_direct_stream or args.stable_native_prefix:
        profile['qwen4']['incremental_speech'] = True
    if args.native_direct_stream or args.stable_native_prefix:
        profile['qwen4']['native_direct_stream'] = True
    if args.stable_native_prefix:
        profile['qwen4']['stable_native_prefix'] = True
    if args.reference_recurrent_kernels:
        profile['qwen4']['reference_recurrent_kernels'] = True
    if args.host_expert_cpu_threads:
        profile['qwen4']['host_expert_cpu_threads'] = args.host_expert_cpu_threads
        profile['qwen4']['host_expert_cache_mib'] = 0
    if args.host_expert_cpu_prefill:
        profile['qwen4']['host_expert_cpu_prefill'] = True
    if args.fused_bf16_experts:
        profile['qwen4'].update(fused_bf16_decode=True, fused_bf16_prefill=True)
    # Leave the resident Talker its own CUDA budget within the scope.
    decoder_mib = args.scope_mib - 9000
    size_plan = plan(profile, decoder_mib, 6500, resident_only=args.resident_experts)
    portal_port, decoder_port, speech_port = free_ports(3)
    token = state / 'portal.token'
    profile['phosphor_harness'] = {'url': f'http://127.0.0.1:{portal_port}', 'token_file': str(token)}
    profile['speech_worker_url'] = f'ws://127.0.0.1:{speech_port}/tts'
    (root / 'profile.json').write_text(json.dumps(profile, indent=2) + '\n')
    (args.out / 'scope-plan.json').write_text(json.dumps(size_plan, indent=2) + '\n')
    provenance = {'suite': subprocess.check_output(
        ['git', '-C', str(args.suite_source), 'rev-parse', 'HEAD'], text=True).strip()}
    if args.harness_source.resolve() == (args.runtime / "current").resolve():
        if args.model_floor:
            raise ValueError("the released Prism service does not provide the private native turn policy")
        provenance["harness"] = str(args.harness_source.resolve())
        provenance["backend_sha256"] = hashlib.sha256(
            (args.harness_source / "scripts/run_prism_backend.py").read_bytes()).hexdigest()
    else:
        provenance["harness"] = subprocess.check_output(
            ["git", "-C", str(args.harness_source), "rev-parse", "HEAD"], text=True).strip()
    provenance['panel_sha256'] = hashlib.sha256(args.panel.read_bytes()).hexdigest()
    provenance['profile_sha256'] = hashlib.sha256(args.profile.read_bytes()).hexdigest()
    if args.model_floor:
        from qualify_native_acoustic_checkpoint import digest
        connector = Path(profile['connector'])
        provenance['connector_sha256'] = digest(connector / 'bridge.safetensors')
        provenance['attention_sha256'] = profile['qwen4']['adapter']['sha256']
    (args.out / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    (root / 'selection.json').write_text(json.dumps({'model': 'prism', 'prism': {
        'url': f'ws://127.0.0.1:{decoder_port}/acoustic', 'token_file': str(token),
        'silence_ms': 512, 'prebuffer_ms': 0}}) + '\n')
    (root / 'preferences.json').write_text(json.dumps({'echo_cancel': False}) + '\n')
    fields = {line.partition('=')[0]: shlex.split(line.partition('=')[2])[0]
              for line in (args.runtime / 'service.env').read_text().splitlines()
              if line.partition('=')[0] in ('tools_python', 'voice_python', 'sources')}
    sources = Path(fields['sources'])
    env = {**os.environ, 'PYTHONPATH': f'{args.harness_source}:{args.suite_source}:' + os.environ.get('PYTHONPATH', ''),
           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
           'PHOSPHOR_TRAINING_TRACE_DIR': str(root / 'training-trace'), 'PHOSPHOR_PERSONALITY_ROOT': str(root),
           'S220_SLOTS': '1', 'S220_KVC_WARM': '0', 'S220_AD_GRAPH': '0', 'S220_HIFT_GRAPH': '0', 'S220_PREP_WARM': '0'}
    if args.model_floor:
        env.update(PHOSPHOR_TEST_MODEL_FLOOR='prism', PHOSPHOR_NATIVE_DUPLEX_TIMING='1')
    model_env = {**env, 'OMP_NUM_THREADS': '4'}
    decoder_paths = ':'.join(str(path.resolve(strict=True)) for path in args.decoder_kernel_path)
    source, sink = 'prism_overlap_input', 'prism_overlap_output'
    with ExitStack() as stack:
        for name in (source, sink):
            module = subprocess.check_output(['pactl', 'load-module', 'module-null-sink', 'sink_name=' + name,
                                              'rate=48000'], text=True).strip()
            stack.callback(subprocess.run, ['pactl', 'unload-module', module], check=False)
        portal = launch(stack, [fields['tools_python'], '-m', 'sophon_harness.portal_server', '--adapters',
                                str(sources / 'qwen_omni_adapters'), '--state', str(state), '--workspace', str(workspace),
                                '--port', str(portal_port)], args.out / 'portal.log', env={**env, 'CUDA_VISIBLE_DEVICES': ''})
        wait_for(lambda: token.is_file() and listening(portal_port), portal, 90)
        # The parent also validates the live catalog using the selected
        # harness. The child environment alone cannot select its imports.
        sys.path.insert(0, str(args.harness_source.resolve(strict=True)))
        from sophon_harness.tools import PortalTools
        with PortalTools(profile['phosphor_harness']['url'], token) as tools:
            if not tools.definitions:
                raise RuntimeError('native Prism tool catalog is empty')
        worker = '/work/fine_tuning_suite/runs/sophon-omni-native/intake/sophon/sophon_expressive/talker220_server.py'
        if hashlib.sha256(Path(worker).read_bytes()).hexdigest() != '5773ee9fb78709e34bd3b9b5574fa1f49010445c1a7f3cc3012c908f83336f93':
            raise ValueError('unexpected original Talker source')
        speech = launch(stack, ['/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python', '-m',
                                'sophon_harness.talker', '--source', str(Path(worker).parent.parent), '--speech-weights',
                                str(args.runtime / 'weights/voice-components/Phosphor-Prism/speech'), '--port', str(speech_port),
                                '--memory-mib', '8000', '--voice-state', str(state)], args.out / 'speech.log', env=model_env)
        managed = args.runtime / 'prism-managed-backend/env.sh'
        # The managed environment replaces PYTHONPATH, so apply isolated
        # decoder dependencies after sourcing it. Check the actual worker
        # import environment before loading the CUDA checkpoint.
        kernel_probe = ('import causal_conv1d, fla, sys; from pathlib import Path; '
                        'from fla.ops.gated_delta_rule import chunk_gated_delta_rule; '
                        'roots = [Path(p).resolve() for p in sys.argv[1].split(":")]; '
                        'paths = [Path(m.__file__).resolve() for m in (causal_conv1d, fla)]; '
                        'assert all(any(p.is_relative_to(root) for root in roots) for p in paths), paths; '
                        'print("native decoder kernels:", *paths, flush=True)')
        native = ['bash', '-c', 'source "$1"; export PYTHONPATH="$2:$3:${4:+$4:}$PYTHONPATH"; '
                  'if [[ -n "$4" ]]; then "$server" -c "$5" "$4" || exit $?; fi; '
                  'shift 5; exec "$server" "$@"', 'prism',
                  str(managed), str(args.harness_source), str(args.suite_source), decoder_paths, kernel_probe,
                  '-u', str(args.harness_source / 'scripts/run_prism_backend.py'),
                  '--performance-profile', 'balanced', '--speech-language-guidance', '--profile', str(root / 'profile.json'),
                  '--trace-input-digests', '--trace-turn-timing', '--trace-input-pcm-dir', str(root / 'committed-pcm'),
                  '--transcript-dir', str(root / 'transcript'), '--cache-system-prefix', '--progressive-speech',
                  '--port', str(decoder_port), '--cuda-memory-limit-mib', str(decoder_mib)]
        model_log = args.out / 'model.log'
        model = launch(stack, native, model_log, env=model_env)
        wait_for(lambda: subprocess.run(['curl', '-fsS', '--max-time', '1', f'http://127.0.0.1:{speech_port}/health'],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0, speech, 180)
        if args.stable_native_prefix:
            wait_for(lambda: any(status in model_log.read_text(errors='replace') for status in
                                 ('"status": "models-resident"', '"status": "ready"')), model, 300)
            # The model and Talker are resident in the reserved scope. Do not
            # feed caller audio until the full warmed backend is listening.
            (args.out / 'ready').write_text(str(model.pid) + '\n')
        wait_for(lambda: '"status": "ready"' in model_log.read_text(errors='replace'), model, 600)
        (args.out / 'ready').write_text(str(model.pid) + '\n')
        client_env = {**env, 'CUDA_VISIBLE_DEVICES': ''}
        if args.candidate_turn:
            client_env.update(PHOSPHOR_DUPLEX_COMPONENT=str(args.candidate_turn.resolve()),
                              PHOSPHOR_DUPLEX_UPSTREAM=str(sources / 'sophon_realtime/finetune'))
        client = subprocess.Popen([fields['voice_python'], '-u', '-m', 'sophon_harness.prism', '--root', str(root),
                                   '--vad', str(sources / 'sophon_realtime/e2e/config/silero_vad.onnx'),
                                   '--ready', str(root / 'ready'), '--source', source + '.monitor', '--sink', sink],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=client_env)
        stack.callback(stop, client)
        service = Service(client, stack.enter_context((args.out / 'client.log').open('w', buffering=1)))
        wait_for(lambda: (root / 'ready').exists(), client, 90)
        if args.model_floor and not any(
                row['event'] == 'duplex_turn_policy_ready' and
                row.get('decision_model') == 'prism' for row in service.events):
            raise RuntimeError('Requested native turn policy did not start on the Prism client')
        vad = SileroSpeechProbability(sources / 'sophon_realtime/e2e/config/silero_vad.onnx')
        panel = json.loads(args.panel.read_text())
        if args.start_case:
            panel = panel[next(index for index, row in enumerate(panel) if row["id"] == args.start_case):]
        if args.case:
            panel = [row for row in panel if row["id"] in args.case]
        for index, case in enumerate(panel, 1):
            pcm = recording(args.panel.parent, case.get('initial', case))
            pair = None
            directory = args.out / case['id']
            directory.mkdir()
            start = len(service.events)
            transcript = root / 'transcript/transcript.jsonl'
            trace_offset = transcript.stat().st_size if transcript.exists() else 0
            model_offset = model_log.stat().st_size
            with SpeakerMonitor(source, directory / 'input.wav', sample_rate=16000) as capture:
                with SpeakerMonitor(sink, directory / 'speaker.wav', sample_rate=24000) as monitor:
                    time.sleep(.2)
                    def play(audio):
                        subprocess.run(['pacat', '--playback', '--raw', '--rate=16000', '--format=s16le', '--channels=1',
                                        '--latency-msec=30', f'--device={source}'],
                                       input=audio if 'followup' in case else bytes(8000) + audio + bytes(96000),
                                       check=True)

                    play(pcm)
                    error = None
                    if 'followup' in case:
                        try:
                            pair = play_pair(case, args.panel.parent, service, start, monitor, play, prism=True)
                        except TimeoutError as exc:
                            error = str(exc)
                    try:
                        service.wait(lambda rows: settled(rows[start:]), 300)
                        settled_case = True
                    except TimeoutError as exc:
                        settled_case = False
                        error = str(exc)
                    time.sleep(.3)
            (directory / 'input-blocks.json').write_text(json.dumps(capture.blocks) + '\n')
            voiced = last_voiced(directory / 'input.wav', capture, vad)
            if pair:
                voiced = [clock for clock in voiced if clock < pair['injected_ns']]
            first_voice, final_voice = (voiced[0], voiced[-1]) if voiced else (None, None)
            first_sound = next((block['read_ns'] for block in monitor.blocks if block['peak'] >= AUDIBLE_PEAK
                                and first_voice is not None and block['read_ns'] >= first_voice), None)
            rows = service.events[start:]
            transcript_rows = []
            if transcript.exists():
                with transcript.open('r', encoding='utf-8') as stream:
                    stream.seek(trace_offset)
                    transcript_rows = [json.loads(line) for line in stream]
            replies = [row['text'] for row in transcript_rows if row['kind'] == 'reply']
            if any(row["event"] == "microphone_reconnecting" for row in rows):
                error = "capture route reset during the trial"
            phases, decodes = native_turn_trace(model_log, rows, voiced, offset=model_offset)
            result = {'case': case, 'scope': 'Production Prism client, virtual PipeWire/PulseAudio microphone and speaker, actual captured PCM and monitor clock',
                      'first_speaker_after_speech_s': (first_sound - final_voice) / 1e9 if first_sound is not None and final_voice is not None else None,
                      'speaker_audible': first_sound is not None, 'error': error, 'replies': replies,
                      'independent_processors': len(os.sched_getaffinity(0)),
                      'first_voice_ns': first_voice, 'last_voice_ns': final_voice, 'first_speaker_ns': first_sound,
                      'native_timing': phases, 'decodes': decodes,
                      'floor_decisions': [r for r in rows if r['event'] == 'duplex_turn_assessed'],
                      'commits': [row for row in rows if row['event'] == 'input.committed'],
                      'tool_events': [row for row in rows if row['event'] in ('response.tool.call', 'tool.result')],
                      'terminal': [row for row in rows if row['event'] in ('response.done', 'response.cancel', 'client.playback_drained')]}
            if 'followup' in case:
                result['overlap'] = overlap_evidence(pair, rows, monitor.blocks, prism=True)
            (directory / 'speaker-blocks.json').write_text(json.dumps(monitor.blocks) + '\n')
            (directory / 'events.json').write_text(json.dumps(rows, indent=2) + '\n')
            (directory / 'transcript.json').write_text(json.dumps(transcript_rows, indent=2) + '\n')
            (directory / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps({'case': case['id'], 'done': index, 'total': len(panel), 'error': error,
                              'speaker_s': result['first_speaker_after_speech_s']}), flush=True)
            if not settled_case:
                for skipped in panel[index:]:
                    directory = args.out / skipped['id']
                    directory.mkdir()
                    (directory / 'summary.json').write_text(json.dumps({'case': skipped, 'error': 'unattempted after preceding replay timeout',
                                                                        'speaker_audible': False}, indent=2) + '\n')
                break


def stop_requested(_signum, _frame):
    # Leave the service and temporary sinks to the existing ExitStack cleanup.
    raise KeyboardInterrupt("Qualification stop requested")


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, stop_requested)
    main()
