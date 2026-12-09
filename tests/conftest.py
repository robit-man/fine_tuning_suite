"""Before a run, make sure the modules the suite imports are installed.

When something is missing, scripts/test-env.sh brings .venv-test up to date and the run continues there, so the
experiment environments (.venv-bridge, .venv-phonon, ...) are never changed. FTS_NO_AUTO_INSTALL=1 turns this off."""
from __future__ import annotations

import importlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("torch", "torchaudio", "transformers.models.qwen4_moe", "num2words", "referencing", "jsonschema",
            "mcp", "websockets", "onnxruntime", "soundfile", "flask", "waitress", "httpx", "gguf", "scipy", "PIL", "joblib", "pyarrow", "sklearn", "faster_whisper", "aiohttp")


def _missing() -> list[str]:
    missing = []
    for name in REQUIRED:
        try:
            if importlib.util.find_spec(name) is None:
                missing.append(name)
        except (ImportError, ValueError):
            missing.append(name)
    if "torchaudio" not in missing and "torch" not in missing:
        probe = subprocess.run([sys.executable, "-c", "import torchaudio"], capture_output=True)
        if probe.returncode:
            missing.append("torchaudio (built for another torch)")
    return missing


def pytest_configure(config):
    missing = _missing()
    if not missing or os.environ.get("FTS_NO_AUTO_INSTALL") == "1":
        return
    venv = Path(os.environ.get("FTS_TEST_VENV") or ROOT / ".venv-test")
    print(f"Test dependencies missing here ({', '.join(missing)}): preparing {venv}", file=sys.stderr)
    subprocess.run([str(ROOT / "scripts" / "test-env.sh")], check=True)
    python = venv / "bin" / "python"
    if Path(sys.prefix).resolve() == venv.resolve():
        importlib.invalidate_caches()
        still = _missing()
        if still:
            raise RuntimeError(f"test dependencies still missing after installing: {', '.join(still)}")
        return
    print(f"Continuing the run with {python}", file=sys.stderr)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(str(python), [str(python), "-m", "pytest", *config.invocation_params.args])


def _site_with(module: str) -> str | None:
    spec = importlib.util.find_spec(module)
    return str(Path(spec.origin).resolve().parents[1]) if spec and spec.origin else None


# The sandboxed MCP fixtures need a directory holding the mcp package to bind into bubblewrap.
if "SOPHON_TEST_MCP_SITE" not in os.environ and (site := _site_with("mcp")):
    os.environ["SOPHON_TEST_MCP_SITE"] = site

# The live harness guidance tests read the installed phosphor-harness release (npm phosphor-harness).
_HARNESS = Path(os.environ.get("PHOSPHOR_HARNESS_HOME") or Path.home() / ".local/share/phosphor-harness") / "current"
if importlib.util.find_spec("sophon_harness") is None and (_HARNESS / "sophon_harness").is_dir():
    sys.path.append(str(_HARNESS))
