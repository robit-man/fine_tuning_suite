"""Qualify an exact acoustic checkpoint, with scoped component and production replay evidence."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request


SUITE = Path(__file__).resolve().parents[2]
CURRICULUM = "phosphor-harness-capabilities"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def observe(command, *args):
    # The observatory reports the work, and a temporarily unavailable UI must
    # never interrupt the actual experiment.
    subprocess.run([sys.executable, "-m", "training_suite.observatory", command, *args],
                   cwd=SUITE, check=False)


def push(workflow, **fields):
    observe("push", workflow, json.dumps(fields))


def coordinate(message):
    with Path("/work/chat/gpu-use.md").open("a") as chat:
        chat.write(f"\n- {datetime.now().astimezone().isoformat(timespec='seconds')} · {message}\n")


def scope_fit(args, workflow, wanted, floor, output):
    while True:
        discovery = subprocess.run(["docker", "gpu", "discover"], check=True, capture_output=True, text=True)
        state = json.loads(discovery.stdout)
        (output / "broker-discovery.json").write_text(json.dumps(state, indent=2) + "\n")
        print(json.dumps({"warnings": state.get("warnings", []), "owners": [lease["owner"] for lease in state["active_leases"]]}), flush=True)
        fit = subprocess.run([sys.executable, "-m", "training_suite.observatory", "fit", "--want", str(wanted),
                              "--floor", str(floor), "--gpus", args.gpus, "--shell"], cwd=SUITE,
                             capture_output=True, text=True)
        if fit.returncode == 0:
            values = dict(line.split("=", 1) for line in fit.stdout.splitlines() if "=" in line)
            return int(values["FIT_INDEX"]), values["FIT_UUID"], int(values["FIT_MIB"])
        push(workflow, curriculum=CURRICULUM, stage=args.stage, status="waiting", kind=getattr(args, "kind", "eval"),
             log=f"Waiting for broker-compatible {floor} MiB scope. {fit.stderr.strip() or fit.stdout.strip()}")
        time.sleep(30)


def release_completed_scope(owner):
    """Recover our own completed run if CUDA teardown outlasted broker release."""
    for _ in range(12):
        state = json.loads(subprocess.check_output(["docker", "gpu", "status"], text=True))
        lease = next((row for row in state["leases"] if row["owner"] == owner), None)
        if lease is None:
            return True
        tracked = {int(item.split("@", 1)[0]) for item in lease.get("cuda_processes", [])}
        live = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
        cuda = {int(line.strip()) for line in live.splitlines() if line.strip().isdigit()}
        if not tracked & cuda and not any(Path(f"/proc/{pid}").exists() for pid in tracked):
            result = subprocess.run(["docker", "gpu", "release", lease["token"]], capture_output=True, text=True)
            if result.returncode == 0:
                return True
        time.sleep(5)
    return False


@contextmanager
def production_replay_queue(args, workflow):
    """Reserve the replay lane before requesting GPU memory."""
    runtime_dir = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
    with (runtime_dir / "phosphor-overlap-qualification.lock").open("a") as queue:
        while True:
            try:
                fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                push(workflow, curriculum=CURRICULUM, stage=args.stage, status="waiting", kind=getattr(args, "kind", "eval"),
                     log="Waiting for the preceding qualification to release the production replay lane.")
                time.sleep(15)
            else:
                break
        # Directly launched replays also own this lock, including during their
        # startup before their ports are bound and their final audio drain.
        with (runtime_dir / "phosphor-overlap-replay.lock").open("a") as replay:
            while True:
                try:
                    fcntl.flock(replay, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(replay, fcntl.LOCK_UN)
                except BlockingIOError:
                    push(workflow, curriculum=CURRICULUM, stage=args.stage, status="waiting", kind=getattr(args, "kind", "eval"),
                         log="Waiting for the active production replay and its audio routes to close.")
                    time.sleep(15)
                else:
                    break
        yield


def run_scoped(args, workflow, output, command, log, ready, *, wanted, floor, total, require, title,
               expected_duration=900, ready_timeout=240):
    options = dict(wanted=wanted, floor=floor, total=total, require=require, title=title,
                   expected_duration=expected_duration, ready_timeout=ready_timeout)
    if require == "case":
        with production_replay_queue(args, workflow):
            return _run_scoped(args, workflow, output, command, log, ready, **options)
    return _run_scoped(args, workflow, output, command, log, ready, **options)


def _run_scoped(args, workflow, output, command, log, ready, *, wanted, floor, total, require, title,
                expected_duration, ready_timeout):
    output.mkdir(parents=True, exist_ok=True)
    if require == "case":
        while True:
            try:
                for port in (18213, 18214, 18215):
                    with socket.socket() as probe:
                        probe.bind(("127.0.0.1", port))
            except OSError:
                push(workflow, curriculum=CURRICULUM, stage=args.stage, status="waiting", kind=getattr(args, "kind", "eval"),
                     log="Waiting for the preceding native production service to release its loopback ports.")
                time.sleep(15)
            else:
                break
    kind = getattr(args, "kind", "eval")
    index, uuid, memory = scope_fit(args, workflow, wanted, floor, output)
    coordinate(f"{title} GPU{index} {memory} MiB, owner {workflow}, estimated {expected_duration / 60:g} minutes.")
    resources = [f"gpu:{index}", f"lease:{workflow}", f"path:{output}"]
    if kind == "train":
        observe("attach", json.dumps({"id": workflow, "workflow": workflow, "type": "regex",
                                      "path": str(output / "fit/progress.jsonl"),
                                      "pattern": r'"step": (?P<done>\d+), "training_loss": (?P<loss>[\d.]+)',
                                      "total": total, "kind": kind, "curriculum": CURRICULUM,
                                      "stage": args.stage, "resources": resources, "title": title,
                                      "complete_on_total": False}))
        observe("attach", json.dumps({"id": workflow + "-worker", "workflow": workflow + "-worker",
                                      "type": "process", "process": f"{getattr(args, 'worker', 'audio_bridge_training')}.*--out {output}/fit",
                                      "kind": kind, "curriculum": CURRICULUM, "stage": args.stage,
                                      "title": "Native model loading, fitting and validation", "resources": resources}))
    else:
        observe("attach", json.dumps({"id": workflow, "workflow": workflow, "type": "jsonl", "path": str(log),
                                      "require": require, "total": total, "kind": kind, "curriculum": CURRICULUM,
                                      "stage": args.stage, "resources": resources, "title": title}))
    push(workflow, status="running", kind=kind, curriculum=CURRICULUM, stage=args.stage, done=0, total=total,
         resources=resources, log=f"{title} starting.")
    actual = [part.replace("{gpu}", uuid) for part in command]
    provenance = {"command": actual, "gpu_uuid": uuid, "reservation_mib": memory,
                  "suite_commit": subprocess.check_output(["git", "-C", str(SUITE), "rev-parse", "HEAD"], text=True).strip(),
                  "suite_dirty": bool(subprocess.check_output(["git", "-C", str(SUITE), "status", "--porcelain"], text=True))}
    if getattr(args, "harness", None):
        provenance["harness_commit"] = subprocess.check_output(["git", "-C", str(args.harness), "rev-parse", "HEAD"], text=True).strip()
        provenance["harness_dirty"] = bool(subprocess.check_output(["git", "-C", str(args.harness), "status", "--porcelain"], text=True))
    (output / "run-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    with log.open("x", buffering=1) as stream:
        process = subprocess.run(["docker", "gpu", "run", "--owner", workflow, "--justification", title,
                                  "--expected-duration", str(expected_duration), "--gpu", uuid, "--vram-mib", str(memory),
                                  "--ready-command", f"test -f {shlex.quote(str(ready))}", "--ready-timeout", str(ready_timeout),
                                  "--", *actual], stdout=stream, stderr=subprocess.STDOUT)
    released = release_completed_scope(workflow)
    coordinate(f"{workflow} process exit {process.returncode}; broker release {'confirmed' if released else 'pending' }.")
    push(workflow, status="done" if process.returncode == 0 and released else "failed",
         log=f"{title} exited {process.returncode}; GPU release {'confirmed' if released else 'pending'}. Review actual output and gate receipts.")
    return process.returncode == 0 and released


def available_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def component_worker(config_path):
    config = json.loads(config_path.read_text())
    runtime, output = Path(config["runtime"]), config_path.parent
    required = {"llama", "weights", "voice_python"}
    values = {line.partition("=")[0]: shlex.split(line.partition("=")[2])[0]
              for line in (runtime / "service.env").read_text().splitlines()
              if line.partition("=")[0] in required}
    model = Path(values["weights"]) / "backplane/model-q4_k_m.gguf"
    port = str(config["port"])
    address = f"http://127.0.0.1:{port}"
    device = config.get("device", "cuda")
    if device not in {"cpu", "cuda"}:
        raise ValueError("invalid native component device")
    placement = (["--device", "none", "--mmproj-device", "none", "--gpu-layers", "0", "--no-mmproj-offload",
                  "--threads", "4", "--threads-batch", "4"] if device == "cpu" else
                 ["--device", "CUDA0", "--mmproj-device", "CUDA0", "--gpu-layers", "99"])
    command = [values["llama"], "--host", "127.0.0.1", "--port", port, "--model", str(model),
               "--mmproj", config["projector"], *placement,
               "--fit", "off", "--flash-attn", "on", "--ctx-size", "8192", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
               "--parallel", "1", "--batch-size", "1024", "--ubatch-size", "256", "--alias", "phosphor", "--no-webui"]
    if config.get("attention"):
        command.extend(["--lora", config["attention"]])
    with (output / "server.log").open("x") as stream:
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""} if device == "cpu" else None
        server = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=environment)
        try:
            def stop(_signum, _frame):
                raise KeyboardInterrupt

            signal.signal(signal.SIGTERM, stop)
            deadline = time.monotonic() + 200
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"native model server exited {server.returncode}")
                try:
                    with urllib.request.urlopen(address + "/health", timeout=1) as response:
                        if response.status == 200:
                            (output / "ready").write_text(str(server.pid) + "\n")
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("native model server did not become ready")
            env = {**os.environ, "PYTHONPATH": config["harness"] + ":" + str(SUITE)}
            if clock := config.get("native_clock"):
                command = [values["voice_python"], "-u", str(SUITE / "experiments/phosphor-prism/qualify_native_turn_clock.py"),
                           "--native-endpoint", address + "/v1/chat/completions", "--output", str(output / "results"),
                           "--manifest", config["manifest"]]
                for name, value in clock.items():
                    command.extend(["--" + name.replace("_", "-"), str(value)])
            elif floor := config.get("floor_replay"):
                command = [values["voice_python"], "-u", str(SUITE / "experiments/phosphor-prism/replay_learned_duplex_candor.py"),
                           "--native-endpoint", address + "/v1/chat/completions", "--output", str(output / "results")]
                if calibration_manifest := config.get("floor_calibration_manifest"):
                    calibration = output / "calibration"
                    subprocess.run([values["voice_python"], "-u", str(SUITE / "experiments/phosphor-prism/calibrate_native_floor.py"),
                                    "--manifest", calibration_manifest, "--endpoint", address + "/v1/chat/completions",
                                    "--output", str(calibration)], cwd=SUITE, env=env, check=True)
                    command.extend(["--native-schedule", str(calibration / "schedule.json")])
                for name, value in floor.items():
                    command.extend(["--" + name.replace("_", "-"), str(value)])
            else:
                command = [values["voice_python"], "-u", str(SUITE / "experiments/phosphor-prism/score_duplex_response_alignment.py"),
                           "--manifest", config["manifest"], "--output", str(output / "results"), "--partition", config["partition"],
                           "--endpoint", address + "/v1/chat/completions"]
                if config.get("native_live_prompt"):
                    command.append("--native-live-prompt")
            subprocess.run(command, cwd=SUITE, env=env, check=True)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component-worker", type=Path)
    for name in ("checkpoint", "manifest", "panel", "base-projector", "donor-projector", "harness", "runtime", "output"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--partition", choices=("validation", "test"), default="test")
    parser.add_argument("--native-live-prompt", action="store_true")
    parser.add_argument("--live", choices=("none", "reviewed", "direct", "stream", "incremental", "private-direct",
                                           "private-evidence", "private", "both", "all"), default="both")
    parser.add_argument("--candidate-turn", type=Path)
    parser.add_argument("--gpus", default="1")
    parser.add_argument("--workflow-prefix", default="phosphor-native-checkpoint")
    parser.add_argument("--stage", default="duplex-native-turn-fit")
    args = parser.parse_args()
    if args.component_worker:
        component_worker(args.component_worker)
        return
    for name in ("checkpoint", "manifest", "panel", "base_projector", "donor_projector", "harness", "runtime", "output"):
        value = getattr(args, name)
        if value is None:
            parser.error("--" + name.replace("_", "-") + " is required")
        setattr(args, name, value.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    observe("launch")
    from training_suite.models.audio_bridge_projector import build_audio_bridge_projector
    projector = args.output / "mmproj.gguf"
    build_audio_bridge_projector(base_projector_gguf=args.base_projector, omni_projector_gguf=args.donor_projector,
                                 bridge_checkpoint=args.checkpoint, out_gguf=projector, target_name=args.workflow_prefix)
    evidence = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": digest(args.checkpoint / "bridge.safetensors"),
                "native_live_prompt": args.native_live_prompt,
                "projector_sha256": digest(projector), "manifest_sha256": digest(args.manifest), "panel_sha256": digest(args.panel),
                "suite_commit": subprocess.check_output(["git", "-C", str(SUITE), "rev-parse", "HEAD"], text=True).strip(),
                "harness_commit": subprocess.check_output(["git", "-C", str(args.harness), "rev-parse", "HEAD"], text=True).strip(),
                "suite_dirty": bool(subprocess.check_output(["git", "-C", str(SUITE), "status", "--porcelain"], text=True)),
                "harness_dirty": bool(subprocess.check_output(["git", "-C", str(args.harness), "status", "--porcelain"], text=True))}
    (args.output / "provenance.json").write_text(json.dumps(evidence, indent=2) + "\n")
    component = args.output / "component"
    component.mkdir()
    config = component / "worker.json"
    config.write_text(json.dumps({"runtime": str(args.runtime), "harness": str(args.harness), "manifest": str(args.manifest),
                                  "projector": str(projector), "port": available_port(), "partition": args.partition,
                                  "native_live_prompt": args.native_live_prompt}) + "\n")
    total = sum(json.loads(line)["split"] == args.partition for line in args.manifest.read_text().splitlines())
    run_scoped(args, args.workflow_prefix + "-component", component,
               [sys.executable, str(Path(__file__).resolve()), "--component-worker", str(config)],
               component / "run.log", component / "ready", wanted=11000, floor=11000, total=total, require="id",
               title=f"Native acoustic {args.partition} component qualification")
    modes = {"both": ("reviewed", "direct"), "all": ("reviewed", "direct", "stream"), "none": ()}.get(args.live, (args.live,))
    for mode in modes:
        output = args.output / mode
        command = [str(args.runtime / "voice/bin/python"), "-u", str(SUITE / "experiments/phosphor-prism/replay_streaming_overlap.py"),
                   "--runtime", str(args.runtime), "--panel", str(args.panel), "--out", str(output), "--gpu", "{gpu}",
                   "--context", "8192", "--talker-memory-mib", "7600", "--candidate-projector", str(projector),
                   "--response-version", "native", "--harness-source", str(args.harness), "--suite-source", str(SUITE)]
        if args.candidate_turn:
            command.extend(["--candidate-turn", str(args.candidate_turn.resolve())])
        if mode == "direct":
            command.append("--direct-response")
        if mode == "stream":
            command.append("--stream-response")
        if mode == "incremental":
            command.append("--stream-incremental")
        if mode == "private-direct":
            command.append("--stream-private-direct")
        if mode == "private-evidence":
            command.append("--stream-private-evidence")
        if mode == "private":
            command.append("--stream-private")
        parallel = mode in ("incremental", "private")
        run_scoped(args, args.workflow_prefix + "-" + mode, output, command, output / "run.log", output / "ready",
                   wanted=20000 if parallel else 17000, floor=19000 if parallel else 16000,
                   total=len(json.loads(args.panel.read_text())), require="case",
                   title=f"Native production speaker replay ({mode} admission)")


if __name__ == "__main__":
    main()
