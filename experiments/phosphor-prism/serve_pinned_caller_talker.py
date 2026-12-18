"""Serve an already verified original Talker and its pinned caller voice prompts."""

from argparse import ArgumentParser
from pathlib import Path

import torch
from aiohttp import web

from training_suite.sophon_voice_profiles import VoicePrompt, _launch


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--model-source', type=Path, required=True)
    cli.add_argument('--worker', type=Path, required=True)
    cli.add_argument('--memory-mib', type=int, required=True)
    cli.add_argument('--port', type=int, required=True)
    args = cli.parse_args()
    if torch.cuda.device_count() != 1:
        raise ValueError('The caller recorder requires one broker-scoped CUDA device')
    torch.cuda.set_per_process_memory_fraction((args.memory_mib-500)*1024**2/torch.cuda.get_device_properties(0).total_memory, device=0)
    profiles = {file.stem: VoicePrompt.from_baked_payload(file.read_bytes())
                for file in (args.model_source/'presets').glob('*.safetensors')}
    original = web.run_app

    def loopback(*args, **kwargs):
        kwargs['host'] = '127.0.0.1'
        return original(*args, **kwargs)

    web.run_app = loopback
    _launch(args.worker.parent, args.model_source/'model', profiles, args.port)


if __name__ == '__main__':
    main()
