"""Measure the original Sophon native realtime endpoint on matched caller PCM."""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import websockets

from replay_egg_duplex_barge import AUDIBLE_PEAK, SpeakerMonitor
from native_paired_replay import recording


async def replay(url, pcm, directory, sink, *, vad=None, followup=None, delay_ms=250):
    data = np.frombuffer(pcm, dtype='<i2').astype('<f4') / 32768
    # The historical replay added a quarter second of leading silence.
    # Matched trials send the registered PCM directly, one 20 ms frame at a time.
    if vad is None:
        data = np.pad(data, (4000, 0))
    events, output = [], bytearray()
    done = asyncio.Event()
    injection = None
    last_event = None
    player = None
    async with websockets.connect(url, max_size=4 * 1024 * 1024) as client:
        await client.send(json.dumps({'type': 'session.update', 'session': {
            'modalities': ['audio', 'text'], 'input_audio_format': 'pcm_f32le', 'output_audio_format': 'pcm16',
            'turn_detection': {'type': 'server_vad'}, 'voice': 'chelsie',
            'extra_body': {'auto_response': True, 'language': 'en'}}}))
        rate = 24000
        for expected in ('session.created', 'session.updated'):
            event = json.loads(await asyncio.wait_for(client.recv(), 15))
            if event['type'] != expected:
                raise RuntimeError(f'unexpected stock realtime setup: {event}')
            rate = event.get('session', {}).get('output_sample_rate_hz', rate)
        player = await asyncio.create_subprocess_exec('pacat', '--raw', '--playback', '--format=s16le',
                                                     f'--rate={rate}', '--channels=1', '--device=' + sink,
                                                     stdin=asyncio.subprocess.PIPE)
        async def receive():
            nonlocal last_event
            async for message in client:
                event = json.loads(message)
                now = time.monotonic_ns()
                # Per-frame listen telemetry never indicates a speaking response.
                if event["type"] != "overlap.decision":
                    last_event = now
                if event['type'] in ('response.audio.delta', 'response.output_audio.delta'):
                    block = base64.b64decode(event['delta'], validate=True)
                    output.extend(block)
                    events.append({'type': event['type'], 'observed_ns': now, 'bytes': len(block),
                                   'response_id': event.get('response_id'), 'pcm_sha256': hashlib.sha256(block).hexdigest(),
                                   'non_silent': bool(np.any(np.abs(np.frombuffer(block, dtype='<i2').astype(np.int32)) > 30))})
                    player.stdin.write(block)
                    await player.stdin.drain()
                else:
                    events.append({**event, 'observed_ns': now})
                    # An early response may finish while the caller is still speaking.
                    # Keep delivering the entire registered caller waveform.
                    if event['type'] == 'error':
                        done.set()
                        return
        reader = asyncio.create_task(receive())
        sent, voiced = [], []
        error = None
        try:
            with SpeakerMonitor(sink, directory / 'speaker.wav', sample_rate=rate) as monitor:
                await asyncio.sleep(.2)
                started = time.monotonic_ns()
                chunk = 320
                follow = np.frombuffer(followup, dtype='<i2').astype('<f4') / 32768 if followup is not None else None
                base = 0
                initial_frames = (data.size + chunk - 1) // chunk
                follow_frames = (follow.size + chunk - 1) // chunk if follow is not None else 0
                for index in range(initial_frames + follow_frames + 50 * 120):
                    if done.is_set():
                        break
                    if follow is not None and injection is None and index * chunk >= data.size:
                        audible = monitor.audible(started, time.monotonic_ns())
                        if audible and time.monotonic_ns() >= audible[0]['read_ns'] + delay_ms * 1_000_000:
                            injection = time.monotonic_ns()
                            base = index
                            data = follow
                        elif not audible and any(event['type'] == 'response.done' for event in events) and (
                                last_event and time.monotonic_ns() - last_event > 1_000_000_000):
                            error = 'initial playback ended before the registered follow-up'
                            break
                    elif (follow is None or injection is not None) and (index - base) * chunk >= data.size:
                        # A completion during the input can be followed by another
                        # response. Wait for a quiet service after the last frame.
                        last_frame = sent[base + (data.size + chunk - 1) // chunk - 1]
                        if last_event and time.monotonic_ns() - max(last_event, last_frame) >= 3_000_000_000:
                            if any(event["type"] == "response.done" for event in events):
                                break
                    offset = (index - base) * chunk
                    part = data[offset:offset + chunk]
                    if part.size < chunk:
                        part = np.pad(part, (0, chunk - part.size))
                    await client.send(json.dumps({'type': 'input_audio_buffer.append',
                                                  'audio': base64.b64encode(part.astype('<f4').tobytes()).decode(),
                                                  'format': 'pcm_f32le', 'sample_rate_hz': 16000}))
                    sent.append(time.monotonic_ns())
                    if vad is not None and offset < data.size:
                        probabilities = vad((part * 32768).astype('<i2').tobytes())
                        if probabilities and max(probabilities) >= .5:
                            voiced.append(sent[-1])
                    await asyncio.sleep(max(0., (started + (index + 1) * 20_000_000 - time.monotonic_ns()) / 1e9))
                player.stdin.close()
                await asyncio.wait_for(player.wait(), 90)
                await asyncio.sleep(.3)
            terminal_error = next((row.get('error') for row in events if row['type'] == 'error'), error)
            if len(sent) < initial_frames and not terminal_error:
                terminal_error = 'caller waveform was truncated'
            if followup is not None and injection is None and not terminal_error:
                terminal_error = 'no audible playback for the registered follow-up'
            if not any(row['type'] == 'response.done' for row in events) and not terminal_error:
                terminal_error = 'no completed response within the capture window'
            voiced_initial = [t for t in voiced if injection is None or t < injection]
            return {'events': events, 'packets_ns': sent, 'started_ns': started, 'pcm_bytes': len(output),
                    'last_voiced_ns': voiced_initial[-1] if voiced_initial else None,
                    'input_frame_samples': chunk, 'input_rate_hz': 16000,
                    'initial_frames': initial_frames, 'initial_input_finished': len(sent) >= initial_frames,
                    'paired_input_finished': followup is None or (injection is not None and len(sent) >= base + follow_frames),
                    'replay_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    'voiced_packet_ns': voiced, 'injection_ns': injection, 'monitor_blocks': monitor.blocks,
                    'speaker_first_ns': next((b['read_ns'] for b in monitor.blocks if b['peak'] >= AUDIBLE_PEAK), None),
                    'sample_rate': rate, 'response_done': any(row['type'] == 'response.done' for row in events),
                    'error': terminal_error}, bytes(output)
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            if player.returncode is None:
                player.terminate()
                await player.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--url', required=True)
    parser.add_argument('--vad', type=Path)
    parser.add_argument('--trace', type=Path)
    args = parser.parse_args()
    if args.vad:
        from training_suite.sophon_vad import SileroSpeechProbability
        detector = SileroSpeechProbability(args.vad)
    else:
        detector = None
    panel = json.loads(args.panel.read_text())
    sink = 'phosphor_stock_sophon_reference'
    module = subprocess.check_output(['pactl', 'load-module', 'module-null-sink', 'sink_name=' + sink,
                                      'rate=48000'], text=True).strip()
    try:
        for index, case in enumerate(panel):
            pcm = recording(args.panel.parent, case.get('initial', case))
            followup = recording(args.panel.parent, case['followup']) if 'followup' in case else None
            target = args.out / case['id']
            target.mkdir(exist_ok=True)
            try:
                result, audio = asyncio.run(replay(args.url, pcm, target, sink, vad=detector.fork() if detector else None,
                                                   followup=followup, delay_ms=case.get('delay_ms', 250)))
                (target / 'received.pcm').write_bytes(audio)
                result['case'] = case
                # Translate the previous pinned VAD frame decision onto this matched input clock.
                if detector is None:
                    matched = args.panel.parent / 'bounded-attempt' / case['id'] / 'summary.json'
                    prior = json.loads(matched.read_text())['capture']
                    offset = prior['speech_end_ns'] - prior['first_packet_ns']
                    result['last_voiced_ns'] = result['started_ns'] + offset
                if args.trace and args.trace.is_file():
                    result['model_events'] = [row for line in args.trace.read_text().splitlines()
                                              if (row := json.loads(line))['monotonic_ns'] >= result['started_ns']]
                first = next((row['observed_ns'] for row in result['events'] if row.get('non_silent')), None)
                end = result['last_voiced_ns']
                result['first_received_after_speech_s'] = (first - end) / 1e9 if first and end else None
                result['first_speaker_after_speech_s'] = (result['speaker_first_ns'] - result['last_voiced_ns']) / 1e9 \
                    if result['speaker_first_ns'] and end else None
            except (OSError, RuntimeError, TimeoutError, websockets.WebSocketException) as error:
                result = {'case': case, 'error': str(error)}
            (target / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps({'done': index + 1, 'total': len(panel), 'case': case['id'],
                              'first_speaker_after_speech_s': result.get('first_speaker_after_speech_s'),
                              'error': result.get('error')}), flush=True)
    finally:
        subprocess.run(['pactl', 'unload-module', module], check=False)


if __name__ == '__main__':
    main()
