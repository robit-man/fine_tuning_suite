"""Capture new disjoint same-speaker grade triplets with the operator's remaining provider allowance."""
from argparse import ArgumentParser
import fcntl
import json
from pathlib import Path
from urllib.request import build_opener

from audit_opening_breath import digest, read_pinned
from capture_eleven_reference import NoRedirect
from capture_eleven_texture_corpus import capture, register, subscription


def run(args):
    prompts = read_pinned(args.prompts, args.prompts_sha256)
    plan = register(prompts, args.prompts_sha256)
    voices = {prompt['id']: prompt['voice'] for prompt in prompts['prompts']}
    plan['rows'] = [row for row in plan['rows'] if row['speaker'] == voices[row['id'].rsplit('-', 1)[0]]]
    plan['schema'] = 'phosphor-eleven-duration-expansion-v1'
    plan['scope'] = 'Fitting-only matched original provider neutral/light/strong takes; same speaker per independent script. Requested labels await lexical and acoustic screening.'
    plan['prior_exposure_sha256'] = args.prior_exposure_sha256
    if digest(args.prior_exposure) != args.prior_exposure_sha256:
        raise ValueError('The fitting/held text separation audit changed')
    key = args.api_key_file.read_text().strip()
    if not key:
        raise ValueError('Provider credential file is empty')
    client = build_opener(NoRedirect())
    args.out.mkdir(mode=0o700, exist_ok=True)
    with (args.out / '.capture.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # The provider charges actual credits differently from the registered text length.
        # Each successive batch independently rechecks the remaining included allowance.
        batch = 0
        while True:
            journal = args.out / 'attempts.json'
            prior = json.loads(journal.read_text()) if journal.exists() else {}
            pending = [row for row in plan['rows'] if row['id'] not in prior]
            balance = subscription(client, key)
            if not pending or balance['remaining'] < min(row['estimated_characters'] for row in pending):
                break
            args.budget = balance['remaining']
            capture(args, client, key, plan)
            new = json.loads(journal.read_text()) if journal.exists() else {}
            batch += 1
            for filename in ('capture-subscription-before.json', 'capture-subscription-after.json'):
                path = args.out / filename
                if path.exists():
                    (args.out / f'{filename.removesuffix(".json")}.batch-{batch:02d}.json').write_bytes(path.read_bytes())
            if len(new) <= len(prior) or any(row.get('status') != 'captured' for name, row in new.items() if name not in prior):
                break


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('prompts','api-key-file','out','prior-exposure'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('prompts-sha256','prior-exposure-sha256','stage','workflow'):
        parser.add_argument('--'+name,required=True)
    run(parser.parse_args())
