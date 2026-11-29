#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${XR_LLAMA_SOURCE:?Set XR_LLAMA_SOURCE to the pinned XR llama.cpp checkout}"
: "${XR_LLAMA_LIB:?Set XR_LLAMA_LIB to the directory containing libllama.so}"
output=${1:?Pass the output path of the standalone library}
c++ -std=c++17 -O3 -shared -fPIC -Wall -Wextra -Werror \
    -I"$XR_LLAMA_SOURCE/include" -I"$XR_LLAMA_SOURCE/ggml/include" \
    "$here/native.cpp" -L"$XR_LLAMA_LIB" -Wl,-rpath,"$XR_LLAMA_LIB" \
    -l:libllama.so -lggml -lggml-base -o "$output"
