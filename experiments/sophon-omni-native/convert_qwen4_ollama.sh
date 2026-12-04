#!/usr/bin/env bash
# Convert only the pinned OBLITERATUS snapshot using the stock Ollama toolchain.
# Usage: convert_qwen4_ollama.sh [--vision-only|--prepare-only|--finish] STAGE CACHE BUILD
set -euo pipefail
umask 077

phase=full
case "${1:-}" in
    --vision-only|--prepare-only|--finish) phase="${1#--}"; shift ;;
esac

stage="$(realpath -e -- "${1:?supply the private port stage}")"
cache="$(realpath -e -- "${2:?supply the existing pinned HF cache}")"
out="$(realpath -m -- "${3:?supply a new conversion directory}")"
if [[ "$stage" != /eval/* || "$cache" != /eval/* || "$out" != /eval/* ]]; then
    echo 'The toolchain, cache and conversion directories must be on /eval' >&2
    exit 2
fi
scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
llama="$stage/toolchain/llama-pinned"
ollama="$stage/toolchain/ollama-0.40.21"
archive="$stage/toolchain/ollama-0.40.21.tar.zst"
quantize="$ollama/lib/ollama/llama-quantize"
python=/work/fine_tuning_suite/.venv-bridge/bin/python
if [[ "$(git -C "$llama" rev-parse HEAD)" != 59b716523f1ba73be12a9f0f51eb4c072b7fa523 ]]; then
    echo 'The sparse converter checkout differs from the official Ollama llama.cpp pin' >&2
    exit 2
fi
if [[ "$phase" == full || "$phase" == finish ]]; then
    if [[ ! -x "$quantize" || ! -r "$archive" ]]; then
        echo 'The version-pinned official Ollama binary and quantizer are still staging' >&2
        exit 2
    fi
    printf '%s  %s\n' cd138f8e33433ad7d5c227859e7dc04f6333e69fb1ad1729da5d972602064d7b "$archive" \
        | nice -n 17 ionice -c3 sha256sum -c -
fi

export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 XDG_CACHE_HOME=/eval/speech-to-speech/cache
export LD_LIBRARY_PATH="$ollama/lib/ollama:$ollama/lib" PYTHONPATH="$llama:$llama/gguf-py"
low_priority=(nice -n 17 ionice -c3)
if [[ "$phase" != finish ]]; then
    stage_options=()
    if [[ "$phase" == vision-only ]]; then
        stage_options=(--vision-only)
    fi
    "${low_priority[@]}" "$python" "$scripts/stage_qwen4_ollama.py" --cache "$cache" --out "$out" "${stage_options[@]}"
    mkdir "$out/bundle"
    convert=("${low_priority[@]}" "$python" "$llama/convert_hf_to_gguf.py" "$out/source")
    if [[ "$phase" != vision-only && -r "$stage/vision/artifacts.sha256" &&
          -r "$stage/vision/bundle/mmproj-f32.gguf" ]]; then
        "${low_priority[@]}" sha256sum -c "$stage/vision/artifacts.sha256"
        jq -e '.data_checked and .numerically_lossless and .source_tensors==333 and .target_tensors==334 and
               .source_shard_sha256=="45728fa3524d2878c6c67377551d88ba09f56ba6ca88664dd3f0933a7a708849"' \
            "$stage/vision/vision-mapping.json" > /dev/null
        ln -- "$stage/vision/bundle/mmproj-f32.gguf" "$out/bundle/mmproj-f32.gguf"
        cp -- "$stage/vision/vision-mapping.json" "$out/vision-mapping.json"
    else
        "${convert[@]}" --outtype f32 --mmproj --outfile "$out/bundle/mmproj-f32.gguf" > "$out/convert-projector.log" 2>&1
        "${low_priority[@]}" "$python" "$scripts/audit_qwen4_vision_gguf.py" \
            --source "$out/source" --index "$out/source-index.json" \
            --projector "$out/bundle/mmproj-f32.gguf" --require-lossless --out "$out/vision-mapping.json"
    fi
    if [[ "$phase" == vision-only ]]; then
        "${low_priority[@]}" sha256sum -- "$out/bundle/mmproj-f32.gguf" "$out/vision-mapping.json" > "$out/artifacts.sha256"
        exit 0
    fi
    "${convert[@]}" --outtype bf16 --outfile "$out/text-bf16.gguf" > "$out/convert-text.log" 2>&1
    "${low_priority[@]}" sha256sum -- "$out/source.json" "$out/vision-mapping.json" \
        "$out/bundle/mmproj-f32.gguf" > "$out/prepared.sha256"
    if [[ "$phase" == prepare-only ]]; then
        exit 0
    fi
else
    "${low_priority[@]}" sha256sum -c "$out/prepared.sha256"
    jq -e '.data_checked and .numerically_lossless and .source_tensors==333 and .target_tensors==334' \
        "$out/vision-mapping.json" > /dev/null
fi
"${low_priority[@]}" "$quantize" "$out/text-bf16.gguf" "$out/bundle/qwen4-obliterated-Q4_K_M.gguf" Q4_K_M 4 \
    > "$out/quantize.log" 2>&1

"${low_priority[@]}" "$python" - "$out" <<'PY'
import json
import sys
from pathlib import Path

import gguf

out = Path(sys.argv[1])
paths = [out / "bundle/qwen4-obliterated-Q4_K_M.gguf", out / "bundle/mmproj-f32.gguf"]
expected = [("qwen4exp", "model"), ("clip", "mmproj")]
for file, (architecture, kind) in zip(paths, expected, strict=True):
    reader = gguf.GGUFReader(str(file), "r")
    actual_architecture = reader.get_field("general.architecture").contents()
    actual_kind = reader.get_field("general.type")
    if actual_architecture != architecture or (actual_kind is not None and actual_kind.contents() != kind):
        raise ValueError(f"unexpected GGUF architecture/type in {file.name}")
    if not reader.tensors:
        raise ValueError(f"no tensors in {file.name}")

sampling = json.loads((out / "source/generation_config.json").read_text())
license_text = (out / "LICENSE").read_text()
notice = (out / "NOTICE").read_text()
modelfile = [
    "FROM ./bundle", "RENDERER qwen4", "PARSER qwen4", "REQUIRES 0.40.21",
    *(f"PARAMETER {key} {sampling[key]}" for key in ("temperature", "top_k", "top_p")),
    f'LICENSE """{license_text}\n{notice}"""',
]
(out / "Modelfile").write_text("\n".join(modelfile) + "\n", encoding="utf-8")
PY
"${low_priority[@]}" sha256sum -- "$out"/bundle/*.gguf "$out/Modelfile" "$out/source.json" > "$out/artifacts.sha256"
