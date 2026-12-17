"""Capture a prospectively registered, budgeted ElevenLabs affect holdout."""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
from urllib.request import build_opener

from audit_opening_breath import digest, read_pinned
from capture_eleven_reference import NoRedirect
from capture_eleven_texture_corpus import capture, register


def run(args):
    prompts = read_pinned(args.prompts, args.prompts_sha256)
    plan = register(prompts, args.prompts_sha256)
    for row in plan['rows']:
        row['split'] = 'separate-validation'
    plan['schema'] = 'phosphor-eleven-held-affect-v1'
    plan['scope'] = 'Frozen independent same-voice neutral/light/strong provider evaluation only. Requested labels are not perceptual judgments.'
    plan['prior_exposure_sha256'] = args.prior_exposure_sha256
    if digest(args.prior_exposure) != args.prior_exposure_sha256:
        raise ValueError('Prior acoustic and grade registration exposure audit changed')
    key = args.api_key_file.read_text().strip()
    if not key:
        raise ValueError('Provider credential file is empty')
    args.out.mkdir(mode=0o700, exist_ok=True)
    with (args.out / '.capture.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        capture(args, build_opener(NoRedirect()), key, plan)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('prompts', 'api-key-file', 'out', 'prior-exposure'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('prompts-sha256', 'prior-exposure-sha256', 'stage', 'workflow'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--budget', type=int, required=True)
    run(parser.parse_args())
