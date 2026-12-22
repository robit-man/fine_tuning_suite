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


async def replay(url, pcm, directory, sink):
    data = np.frombuffer(bytes(8000) + pcm, dtype='<i2').astype('<f4') / 32768
    events, output = [], bytearray()
    done = asyncio.Event()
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
            async for message in client:
                event = json.loads(message)
                now = time.monotonic_ns()
                if event['type'] in ('response.audio.delta', 'response.output_audio.delta'):
                    block = base64.b64decode(event['delta'], validate=True)
                    output.extend(block)
                    events.append({'type': event['type'], 'observed_ns': now, 'bytes': len(block),
                                   'non_silent': bool(np.any(np.abs(np.frombuffer(block, dtype='<i2').astype(np.int32)) > 30))})
                    player.stdin.write(block)
                    await player.stdin.drain()
                else:
                    events.append({**event, 'observed_ns': now})
                    if event['type'] in ('response.done', 'error'):
                        done.set()
                        return
        reader = asyncio.create_task(receive())
        sent = []
        try:
            with SpeakerMonitor(sink, directory / 'speaker.wav', sample_rate=rate) as monitor:
                await asyncio.sleep(.2)
                started = time.monotonic_ns()
                chunk = 320
                for index in range((data.size + chunk - 1) // chunk + 50 * 55):
                    if done.is_set():
                        break
                    part = data[index * chunk:(index + 1) * chunk]
                    if part.size < chunk:
                        part = np.pad(part, (0, chunk - part.size))
                    await client.send(json.dumps({'type': 'input_audio_buffer.append',
                                                  'audio': base64.b64encode(part.astype('<f4').tobytes()).decode(),
                                                  'format': 'pcm_f32le', 'sample_rate_hz': 16000}))
                    sent.append(time.monotonic_ns())
                    await asyncio.sleep(max(0., (started + (index + 1) * 20_000_000 - time.monotonic_ns()) / 1e9))
                player.stdin.close()
                await asyncio.wait_for(player.wait(), 90)
                await asyncio.sleep(.3)
            terminal_error = next((row.get('error') for row in events if row['type'] == 'error'), None)
            return {'events': events, 'packets_ns': sent, 'started_ns': started, 'pcm_bytes': len(output),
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
    args = parser.parse_args()
    panel = json.loads(args.panel.read_text())
    sink = 'phosphor_stock_sophon_reference'
    module = subprocess.check_output(['pactl', 'load-module', 'module-null-sink', 'sink_name=' + sink,
                                      'rate=48000'], text=True).strip()
    try:
        for index, case in enumerate(panel):
            pcm = (args.panel.parent / case['pcm']).read_bytes()
            if hashlib.sha256(pcm).hexdigest() != case['sha256']:
                raise ValueError('original frozen waveform changed')
            target = args.out / case['id']
            target.mkdir(exist_ok=True)
            try:
                result, audio = asyncio.run(replay(args.url, pcm, target, sink))
                (target / 'received.pcm').write_bytes(audio)
                result['case'] = case
                # Translate the previous pinned VAD frame decision onto this matched input clock.
                matched = args.panel.parent / 'bounded-attempt' / case['id'] / 'summary.json'
                prior = json.loads(matched.read_text())['capture']
                offset = prior['speech_end_ns'] - prior['first_packet_ns']
                result['last_voiced_ns'] = result['started_ns'] + offset
                first = next((row['observed_ns'] for row in result['events'] if row.get('non_silent')), None)
                result['first_received_after_speech_s'] = (first - result['last_voiced_ns']) / 1e9 if first else None
                result['first_speaker_after_speech_s'] = (result['speaker_first_ns'] - result['last_voiced_ns']) / 1e9 \
                    if result['speaker_first_ns'] else None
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
