#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
destination=${1:?Pass a new checkout destination}
git clone --branch v0.40.19 --depth 1 https://github.com/ollama/ollama.git "$destination"
test "$(git -C "$destination" rev-parse HEAD)" = 8ae8acb81afba9c3c67adf08190964eb7d1207ef
git -C "$destination" apply --check "$here/ollama-xr.patch"
git -C "$destination" apply "$here/ollama-xr.patch"
if [[ "${XR_BUILD_NATIVE:-0}" == 1 ]]; then
    "$destination/scripts/build.sh"
fi
