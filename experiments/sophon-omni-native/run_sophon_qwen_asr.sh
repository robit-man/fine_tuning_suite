#!/usr/bin/env bash
# Usage: run_sophon_qwen_asr.sh cpu /eval/.../receipt
#        run_sophon_qwen_asr.sh gpu /eval/.../receipt /eval/.../cpu-receipt/results
set -euo pipefail
umask 077

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$project"
mode="${1:?choose cpu or gpu}"
out="$(realpath -m -- "${2:?supply a new local receipt path under /eval}")"
if [[ "$out" != /eval/* || "$mode" != cpu && "$mode" != gpu ]]; then
    echo 'expected cpu or gpu mode and an output directory under /eval' >&2
    exit 2
fi
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"

base=/eval/fine-tuning-suite/sophon-omni-native
work=/work/fine_tuning_suite
original="$work/runs/sophon-omni-native"
control="$base/experiments/qwen4b-asr-5000-gpu2.9Sy0jZ"
mapper="$base/experiments/sophon-qwen-affine.J2vmLl4P/artifact"
model="$original/model-cache/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554"
gpu=GPU-fc9d264d-8a20-bf8c-eb72-72a6dcbdaf2a
python="$work/.venv-bridge/bin/python"
probe=experiments/sophon-omni-native/probe_sophon_qwen_asr.py
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$base/dependencies/native-runtime:$project"
export XDG_CACHE_HOME=/eval/speech-to-speech/cache OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
SOPHON_QWEN_ASR_CODE_REVISION="$(git rev-parse HEAD)"
export SOPHON_QWEN_ASR_CODE_REVISION

args=(
    --manifest "$control/manifest.jsonl" --checkpoint-history "$control/fit.json" --connector "$control/connector"
    --model "$model" --sophon-thinker /eval/speech-to-speech/weights/sophon-4b-e2e/thinker
    --sophon-source "$original/intake/sophon" --source-manifest experiments/sophon-omni-native/SOURCE_MANIFEST.json
    --qwen-snapshot /eval/speech-to-speech/weights/qwen3-omni
    --qwen-gguf "$work/runs/qwen-edge-v2-release/legacy-baseline/comprehension_projector.gguf"
    --mapper "$mapper" --out "$out/results"
)
if [[ "$mode" == cpu ]]; then
    export CUDA_VISIBLE_DEVICES=''
    exec nice -n 17 ionice -c3 "$python" "$probe" cpu-preflight "${args[@]}" > "$out/worker.log" 2>&1
fi

preflight="$(realpath -e -- "${3:?supply the completed CPU preflight results directory}")"
[[ "$preflight" == /eval/* ]]
"$python" - "$preflight" "$probe" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

preflight, probe = map(Path, sys.argv[1:])
inputs = json.loads((preflight / "inputs.json").read_text())
summary = json.loads((preflight / "summary.json").read_text())
if not (
    inputs["mode"] == "cpu-preflight"
    and inputs["probe_sha256"] == hashlib.sha256(probe.read_bytes()).hexdigest()
    and summary["count"] == 24
    and summary["all_original_projection_matches"]
    and summary["all_native_audio_token_counts_match"]
):
    raise SystemExit("expected a completed matching 24-waveform CPU preflight")
PY
sha256sum -- "$preflight/inputs.json" "$preflight/summary.json" > "$out/preflight.sha256"
docker gpu discover > "$out/discover-before.json"
jq '.warnings' "$out/discover-before.json"
printf -v readiness 'test -s %q' "$out/results/ready.json"

exec docker gpu run --owner fine-tuning-suite/sophon-qwen-affine-asr-gpu2 \
    --gpu "$gpu" --vram-mib 17000 --expected-duration 1800 \
    --justification 'Three-arm frozen Sophon-to-Qwen native ASR control over 24 matched LibriSpeech waveforms' \
    --ready-command "$readiness" --ready-timeout 600 \
    -- "$python" "$probe" gpu "${args[@]}" > "$out/worker.log" 2>&1
