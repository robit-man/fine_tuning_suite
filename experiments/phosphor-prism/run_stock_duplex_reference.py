"""Replay the pinned Sophon E2E controls in one negotiated GPU scope at a time."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import yaml

from qualify_native_acoustic_checkpoint import SUITE, available_port, digest, run_scoped
from stock_duplex_trace import PLUGIN

INDEX = {
    "4b": "47ce29065147b358189bff1795ee293cd2c53b32d52f5e4dd20eea11e96534fb",
    "32b": "b42808bf1a4663a3aecd2f3f46652476f28870a3b1632ff93833b4e19a712084",
}


def inventory(args, model, venv):
    pins = json.loads((Path(__file__).parent / "SOURCE_MANIFEST.json").read_text())
    revision = pins["git_revisions"]["adventists-ai/sophon-realtime"]
    if subprocess.check_output(["git", "-C", args.source, "rev-parse", "HEAD"], text=True).strip() != revision:
        raise ValueError("unregistered Sophon plugin source")
    installed = venv / "lib/python3.12/site-packages/sophon_realtime/duplex.py"
    if digest(installed) != PLUGIN or digest(args.source / "e2e/plugin/sophon_realtime/duplex.py") != PLUGIN:
        raise ValueError("installed plugin differs from source")
    if digest(model / "thinker/model.safetensors.index.json") != INDEX[args.size]:
        raise ValueError("Sophon Thinker index changed")
    hub = pins["hub_revisions"][f"adventists-ai/Sophon-Realtime-{args.size.upper()}-E2E"]
    if args.size == "32b" and model.resolve().name != hub:
        raise ValueError("unregistered Sophon snapshot")
    expected_voice = pins["phosphor"]["default_voice_sha256"]
    if digest(args.voice / "chelsie.safetensors") != expected_voice:
        raise ValueError("unregistered response voice")
    result = {"source": revision, "hub_revision": hub, "installed_plugin": PLUGIN,
              "voice": expected_voice, "model": str(model.resolve()), "thinker_index": INDEX[args.size],
              "panel_sha256": digest(args.panel), "model_files": {}}
    for path in sorted(model.rglob("*")):
        if path.is_file():
            result["model_files"][str(path.relative_to(model))] = {"bytes": path.stat().st_size,
                                                                   "sha256": digest(path)}
    return result


def launch(args):
    root = args.out
    venv = args.speech / "environments" / f"sophon-{args.size}-e2e/.venv"
    model = args.speech / "weights" / f"sophon-{args.size}-e2e"
    source = args.source / "e2e"
    port = available_port()
    config = source / "config" / ("sophon_realtime_e2e_4b.yaml" if args.size == "4b" else
                                  "sophon_realtime_e2e_1gpu.yaml")
    stages = yaml.safe_load(config.read_text())
    stages["duplex_session"]["server_vad_model_path"] = str(source / "config/silero_vad.onnx")
    for stage in stages["stages"]:
        stage.update(max_num_seqs=2, enable_prefix_caching=False)
    thinker = stages["stages"][0]
    thinker.update(max_num_batched_tokens=1024, enforce_eager=True, mm_processor_cache_gb=0.25,
                   kv_cache_memory_bytes=8 * 1024**3)
    (root / "stages.yaml").write_text(yaml.safe_dump(stages, sort_keys=False))
    info = inventory(args, model, venv)
    info.update(config_sha256=digest(root / "stages.yaml"), cuda_devices=os.environ["CUDA_VISIBLE_DEVICES"],
                vad_sha256=digest(source / "config/silero_vad.onnx"), variant=args.size)
    (root / "provenance.json").write_text(json.dumps(info, indent=2) + "\n")
    cuda = Path("/usr/local/cuda-13.0")
    environment = os.environ.copy()
    environment.update(CUDA_HOME=str(cuda), CUDA_PATH=str(cuda), FLASHINFER_NVCC=str(cuda / "bin/nvcc"),
                       PATH=f"{venv}/bin:{cuda}/bin:{environment['PATH']}", SOPHON_MODEL=str(model),
                       SOPHON_E2E_SRC=str(args.source), SOPHON_PORT=str(port), SOPHON_VOICES=str(args.voice),
                       XDG_CACHE_HOME=str(root / "runtime-cache"), FLASHINFER_WORKSPACE_BASE=str(root / "runtime-cache"),
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                       VLLM_DISABLE_COMPILE_CACHE="1", VLLM_USE_FLASHINFER_SAMPLER="0",
                       SOPHON_E2E_SLOTS="2", SOPHON_E2E_DEC_MAXB="2", OMP_NUM_THREADS="4")
    environment.pop("PYTHONPATH", None)
    trace = root / "model-events.jsonl"
    server = [str(venv / "bin/python"), str(Path(__file__).with_name("stock_duplex_trace.py")), str(trace),
              str(venv / "bin/vllm"), "serve", str(model), "--omni", "--host", "127.0.0.1", "--port", str(port),
              "--served-model-name", f"sophon-{args.size}-stock", "--enable-auto-tool-choice", "--tool-call-parser",
              "hermes", "--trust-remote-code", "--init-timeout", "3000", "--stage-init-timeout", "3000",
              "--deploy-config", str(root / "stages.yaml")]
    replay = [sys.executable, "-u", str(Path(__file__).with_name("replay_stock_sophon_overlap.py")),
              "--panel", str(args.panel), "--out", str(root), "--url", f"ws://127.0.0.1:{port}/v1/realtime",
              "--trace", str(trace), "--vad", str(source / "config/silero_vad.onnx")]
    (root / "commands.json").write_text(json.dumps({"server": server, "replay": replay}, indent=2) + "\n")
    with (root / "worker.log").open("x") as log:
        process = subprocess.Popen(server, cwd=source, env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            health = f"http://127.0.0.1:{port}/health"
            client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(600):
                if process.poll() is not None:
                    raise RuntimeError("stock server exited during startup")
                try:
                    with client.open(health, timeout=1) as response:
                        if response.status == 200:
                            (root / "ready").write_text(f"{process.pid}\n")
                            break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("stock server failed to become ready")
            subprocess.run(replay, cwd=SUITE, check=True)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=INDEX, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--gpus", default="1", choices=("1",))
    parser.add_argument("--worker", action="store_true")
    for name in ("out", "source", "speech", "voice", "panel"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.worker:
        launch(args)
        return
    cases = json.loads(args.panel.read_text())
    if not cases:
        raise ValueError("empty replay panel")
    wanted, floor = (34000, 34000) if args.size == "4b" else (76000, 73000)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--worker"]
    ok = run_scoped(args, args.workflow, args.out, command, args.out / "run.log", args.out / "ready",
                    wanted=wanted, floor=floor, total=len(cases), require="case",
                    title=f"Matched original Sophon {args.size.upper()} E2E speaker reference",
                    expected_duration=1200, ready_timeout=780)
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()
