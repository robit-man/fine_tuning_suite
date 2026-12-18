"""Pin a distinct transcript-supervision model and measure the authentic fitting speech."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words, write_json
from score_e2_word_progress import verify_manifest
from training_suite.evals.transcription import word_error_counts


REPO = 'facebook/hubert-large-ls960-ft'
REVISION = 'ece5fabbf034c1073acae96d5401b25be96709d8'
MODEL_SHA256 = '9cf43abec3f0410ad6854afa4d376c69ccb364b48ddddfd25c4c5aa16398eab0'
FILES = ('config.json', 'pytorch_model.bin', 'preprocessor_config.json', 'special_tokens_map.json',
         'tokenizer_config.json', 'vocab.json')


def fetch(root):
    from huggingface_hub import hf_hub_download

    model = root / 'model'
    model.mkdir(mode=0o700, parents=True, exist_ok=True)
    files = []
    for name in FILES:
        path = Path(hf_hub_download(repo_id=REPO, revision=REVISION, filename=name, local_dir=model))
        pin = digest(path)
        if name == 'pytorch_model.bin' and pin != MODEL_SHA256:
            raise ValueError('Training-only HuBERT checkpoint differs from pinned upstream weight')
        files.append({'name': name, 'size': path.stat().st_size, 'sha256': pin})
        print(f'asset {len(files)}/{len(FILES)} {name} {path.stat().st_size}', flush=True)
    write_json(root / 'teacher.json', {
        'scope': 'Frozen independent HuBERT transcript teacher trained on LibriSpeech; only true fitting-source transcripts are used for gradient supervision. Original evaluation CTC and Whisper remain separately held recognizers.',
        'repository': REPO, 'revision': REVISION, 'files': files})


class TranscriptTeacher:
    def __init__(self, root, device):
        import torch
        from transformers import AutoProcessor, HubertForCTC

        receipt = read_pinned(root / 'teacher.json', digest(root / 'teacher.json'))
        for row in receipt['files']:
            path = root / 'model' / row['name']
            if path.stat().st_size != row['size'] or digest(path) != row['sha256']:
                raise ValueError('Pinned training transcript teacher has changed')
        if receipt['repository'] != REPO or receipt['revision'] != REVISION:
            raise ValueError('Unexpected training transcript model revision')
        self.processor = AutoProcessor.from_pretrained(root / 'model', local_files_only=True)
        self.model = HubertForCTC.from_pretrained(root / 'model', local_files_only=True,
            use_safetensors=False, attn_implementation='sdpa').eval().requires_grad_(False).to(device)
        self.device = torch.device(device)
        self.blank = self.model.config.pad_token_id
        self.rate = self.processor.feature_extractor.sampling_rate
        if self.rate != 16000 or not self.processor.feature_extractor.do_normalize:
            raise ValueError('Expected pinned HuBERT normalized 16 kHz frontend')

    def tokens(self, text):
        import torch

        prompt = ' '.join(words(text)).upper()
        ids = self.processor.tokenizer(prompt, add_special_tokens=False).input_ids
        if not ids or any(value in (self.blank, self.processor.tokenizer.unk_token_id) for value in ids):
            raise ValueError(f'True transcript contains unsupported training teacher tokens: {text}')
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    def logits(self, signal, source_rate=24000):
        from torchaudio.functional import resample

        samples = resample(signal.to(self.device), source_rate, self.rate)
        samples = (samples - samples.mean()) / (samples.var(correction=0) + 1e-7).sqrt()
        return self.model(samples[None]).logits[0].float()

    def loss(self, logits, tokens):
        from torch.nn import functional as F

        shortest = tokens.numel() + int((tokens[1:] == tokens[:-1]).sum())
        if shortest > len(logits):
            raise ValueError('True transcript cannot fit the actual emitted speech clock')
        return F.ctc_loss(logits.log_softmax(-1)[:, None], tokens[None], (len(logits),),
            (tokens.numel(),), blank=self.blank, reduction='mean')

    def decoded(self, logits):
        return self.processor.tokenizer.decode(logits.argmax(-1).tolist()).strip()


def measure(args):
    import soundfile as sf
    import torch

    torch.set_num_threads(args.threads)
    teacher = TranscriptTeacher(args.root, args.device)
    fit, foundation, coherent = args.fit, args.foundation, args.coherent_audit
    for path in (fit / 'evidence.sha256', foundation / 'evidence.sha256', coherent / 'evidence.sha256'):
        verify_manifest(path)
    registration = read_pinned(fit / 'registration.json', digest(foundation / 'registration.json'))
    source_audit = read_pinned(coherent / 'audit.json', digest(coherent / 'audit.json'))
    if source_audit['registration_sha256'] != digest(fit / 'registration.json'):
        raise ValueError('Original acoustic source audit differs from the fitting registration')
    verified = {row['id']: row['approved_pcm_sha256'] for row in source_audit['rows']}
    cache, results = {}, []
    for row in registration['rows']:
        if row['partition'] != 'fit':
            raise ValueError('Only original fitting transcripts may enter lexical supervision')
        name, text = row['id'], row['text']
        original = fit / 'before' / f'{name}.wav'
        approved_pin = digest(foundation / 'before' / f'{name}.wav')
        if digest(original) != approved_pin or (row['mode'] == 'same-voice' and verified[name] != approved_pin):
            raise ValueError('Original approved fitting waveform changed')
        tokens = teacher.tokens(text)
        observed = {}
        for arm, path, pin in [('source', Path(row['source']), row['source_sha256']), ('approved', original, approved_pin)]:
            if digest(path) != pin:
                raise ValueError('Original fitting PCM changed')
            key = (pin, text)
            if key not in cache:
                waveform, rate = sf.read(path, dtype='float32')
                if waveform.ndim != 1:
                    raise ValueError('Expected original mono fitting waveform')
                with torch.inference_mode():
                    logits = teacher.logits(torch.from_numpy(waveform), rate)
                    exact_text = teacher.decoded(logits)
                    edits, count = word_error_counts(text, exact_text)
                    loss = teacher.loss(logits, tokens)
                cache[key] = {'sha256': pin, 'decoded': exact_text, 'edits': edits, 'words': count,
                              'ctc_loss': float(loss), 'frames': len(logits)}
            observed[arm] = cache[key]
        results.append({'id': name, 'mode': row['mode'], 'kind': row['kind'], 'text': text,
                        'arms': observed, 'true_source_exact': observed['source']['edits'] == 0})
        print(f'measure {len(results)}/{len(registration["rows"])} {name} source={observed["source"]["edits"]} approved={observed["approved"]["edits"]}', flush=True)
    same_voice = [row for row in results if row['mode'] == 'same-voice']
    admitted = [row for row in same_voice if row['true_source_exact']]
    summary = {'logical_waveforms': 2 * len(results), 'new_teacher_waveform_transcript_pairs': len(cache),
        'same_voice_sources': len(same_voice), 'exact_true_source_admitted': len(admitted),
        'approved_exact_on_admitted': sum(row['arms']['approved']['edits'] == 0 for row in admitted),
        'approved_edits_on_admitted': sum(row['arms']['approved']['edits'] for row in admitted)}
    write_json(args.root / 'measurement.json', {'scope': 'Independent training-only transcript teacher on the actual original fitting source and approved native fitting PCM. Genuine source must be recognized exactly for directed transcript gradient. All other original records retained. Never use frozen evaluation data.',
        'registration_sha256': digest(fit / 'registration.json'), 'teacher_sha256': digest(args.root / 'teacher.json'),
        'device': args.device, 'summary': summary, 'rows': results})
    print(summary, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('fetch', 'measure'))
    for name in ('root', 'fit', 'foundation', 'coherent-audit'):
        cli.add_argument('--' + name, type=Path, required=name == 'root')
    cli.add_argument('--device', default='cpu')
    cli.add_argument('--threads', type=int, default=4)
    args = cli.parse_args()
    fetch(args.root) if args.mode == 'fetch' else measure(args)
