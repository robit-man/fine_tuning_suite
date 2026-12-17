"""Create a reproducible local TorchAudio SQUIM objective model receipt."""

from argparse import ArgumentParser
from pathlib import Path

import torch
import torchaudio

from audit_opening_breath import digest, read_pinned, write_json
from score_native_reference_free_quality import METRICS


DOCUMENTATION = 'https://docs.pytorch.org/audio/stable/tutorials/squim_tutorial.html'


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    manifest = root/'model.json'
    if manifest.exists():
        recorded = read_pinned(manifest,digest(manifest))
        if (recorded['torch'] != torch.__version__ or recorded['torchaudio'] != torchaudio.__version__
                or any(digest(root/row['file']) != row['sha256'] for row in recorded['checkpoint_files'])):
            raise ValueError('Existing model receipt has another runtime or weight identity')
        return recorded
    torch.set_num_threads(2)
    torch.hub.set_dir(str(root/'hub'))
    bundle=torchaudio.pipelines.SQUIM_OBJECTIVE
    bundle.get_model().eval()
    path=root/'hub'/'torchaudio'/'models'/bundle._path
    if not path.is_file():
        raise ValueError('Installed TorchAudio checkpoint was not found in the selected local hub')
    result={'torch':torch.__version__,'torchaudio':torchaudio.__version__,'sample_rate':bundle.sample_rate,
            'checkpoint_files':[{'file':str(path.relative_to(root)),'sha256':digest(path),'bytes':path.stat().st_size}],
            'metrics':list(METRICS),'documentation':DOCUMENTATION}
    write_json(manifest,result)
    return result


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    prepare(cli.parse_args().out)
