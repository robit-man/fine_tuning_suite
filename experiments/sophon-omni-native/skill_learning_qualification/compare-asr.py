"""Compare optional CPU ASR decodes against the exact injected speech fixtures."""
import argparse
from hashlib import sha256
from pathlib import Path
from string import punctuation
from time import monotonic
import json

import numpy as np
from faster_whisper import WhisperModel


parser=argparse.ArgumentParser()
parser.add_argument("--corpus",type=Path,required=True)
parser.add_argument("--weights",type=Path,required=True)
parser.add_argument("--until",nargs="+")
options=parser.parse_args()
model=WhisperModel(str(options.weights.resolve(strict=True)),device="cpu",compute_type="int8",
                   cpu_threads=4,local_files_only=True)
for case in json.loads(options.corpus.read_text()):
    if options.until and case["id"] not in options.until:
        continue
    labels=case["label"]
    if not labels:
        continue
    if isinstance(labels,str):
        labels=[labels]
    key=sha256(case["utterance"].encode()).hexdigest()
    pcm=(options.corpus.parent/"audio-cache"/(key+".pcm"))
    if not pcm.exists():
        continue
    samples=np.frombuffer(pcm.read_bytes(),dtype="<i2").astype(np.float32)/32768
    started=monotonic()
    segments,_=model.transcribe(samples,language="en",beam_size=5,condition_on_previous_text=False)
    text="".join(segment.text for segment in segments).strip()
    normalized=" ".join(word.strip(punctuation) for word in text.casefold().split())
    print(json.dumps({"id":case["id"],"labels":labels,"text":text,
                      "contains_all_labels":all(label.casefold() in normalized for label in labels),
                      "seconds":round(monotonic()-started,3),"seconds_of_audio":len(samples)/16000}),flush=True)
