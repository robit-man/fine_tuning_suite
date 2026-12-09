#!/bin/sh
# Create or update .venv-test with everything the test suite imports, then optionally run pytest with it:
#   scripts/test-env.sh            # prepare only
#   scripts/test-env.sh -q tests   # prepare, then run pytest with these arguments
# tests/conftest.py runs this by itself when a module is missing (FTS_NO_AUTO_INSTALL=1 turns that off).
set -eu
root=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
python=${FTS_TEST_PYTHON:-}
if [ -z "$python" ]; then
    venv=${FTS_TEST_VENV:-$root/.venv-test}
    command -v uv >/dev/null 2>&1 || { echo "scripts/test-env.sh needs uv: https://docs.astral.sh/uv/" >&2; exit 127; }
    # The system interpreter: the MCP tests run Python inside a bwrap sandbox that does not see $HOME.
    [ -x "$venv/bin/python" ] || uv venv --quiet --python-preference only-system --python 3.12 "$venv"
    python=$venv/bin/python
fi
uv pip install --quiet --python "$python" \
    --extra-index-url "${FTS_TORCH_INDEX:-https://download.pytorch.org/whl/cu130}" --index-strategy unsafe-best-match \
    -r "$root/requirements-test.txt" setuptools wheel cmake ninja
# torchaudio's wheels are built for an older torch; build its release against the torch installed here.
if ! "$python" -c "import torchaudio" >/dev/null 2>&1; then
    echo "Building torchaudio ${FTS_TORCHAUDIO_TAG:-v2.11.1} against $("$python" -c 'import torch; print(torch.__version__)')" >&2
    USE_CUDA=0 USE_FFMPEG=0 BUILD_SOX=0 MAX_JOBS=${MAX_JOBS:-16} uv pip install --quiet --python "$python" \
        --no-build-isolation --no-deps --reinstall-package torchaudio \
        "torchaudio @ https://github.com/pytorch/audio/archive/refs/tags/${FTS_TORCHAUDIO_TAG:-v2.11.1}.tar.gz"
    "$python" -c "import torchaudio" || { echo "torchaudio still does not import" >&2; exit 1; }
fi
[ "$#" -eq 0 ] || exec "$python" -m pytest "$@"
