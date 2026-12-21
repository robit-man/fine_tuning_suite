"""Local checkpoint auditions. The daemon never holds model weights or a CUDA context."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import subprocess
import sys
import time
import wave

from training_suite.observatory import broker, client, paths

REPO = paths.PACKAGE.parents[1]
EXPERIMENT = REPO / "experiments/sophon-voice"
ID = re.compile(r"[0-9a-f]{24}")
ACTIVE = {"queued", "waiting", "running"}
DEFAULT_RECEIPTS = Path("/eval/fine-tuning-suite/sophon-voice/receipts")
DEFAULT_NATIVE_PYTHON = Path("/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def atomic(path: Path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def sealed(manifest: Path, file: Path) -> bool:
    expected = [digest(file), str(file)]
    return any(line.split("  ", 1) == expected for line in manifest.read_text().splitlines())


def latest_checkpoint(receipts: Path | None = None) -> dict | None:
    """Select the newest sealed compatible HiFT fit or actual in-flight snapshot."""
    receipts = receipts or Path(os.environ.get("FTS_VOICE_RECEIPTS", str(DEFAULT_RECEIPTS)))
    candidates = [*receipts.glob("*/context-correction.safetensors"), *receipts.glob("*/fit/context-correction.safetensors"),
                  *receipts.glob("*/snapshot/context-correction.safetensors")]
    for checkpoint in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True):
        fit = checkpoint.parent
        try:
            registration = fit / "registration.json"
            plan, result = read(registration), read(fit / "fit.json")
            manifest = fit / "evidence.sha256"
            pin = digest(checkpoint)
            if (result["checkpoint_sha256"] != pin or result["registration_sha256"] != digest(registration)
                    or not all(sealed(manifest, p) for p in (checkpoint, registration, fit / "fit.json"))):
                continue
            interim = plan.get("actual_optimizer_registration_sha256")
            if interim:
                # A final fit of the same training run supersedes a snapshot,
                # including a monitor that finished writing after the optimizer.
                originals = [Path(name) for line in manifest.read_text().splitlines()
                             for checksum, name in [line.split("  ", 1)] if checksum == interim]
                superseded = False
                for original in originals:
                    completed = original.parent
                    final = completed / "context-correction.safetensors"
                    final_manifest = completed / "evidence.sha256"
                    if (final.is_file() and final_manifest.is_file()
                            and (completed / "fit.json").is_file()
                            and sealed(final_manifest, final) and sealed(final_manifest, original)
                            and sealed(final_manifest, completed / "fit.json")):
                        superseded = True
                        break
                if superseded:
                    continue
            source_fit = Path(plan["source_fit"])
            audit = source_fit / "model-audit.json"
            audit_pin = digest(audit)
            if (audit_pin != plan["source_model_audit_sha256"]
                    or digest(source_fit / "evidence.sha256") != plan["source_fit_evidence_sha256"]
                    or not sealed(source_fit / "evidence.sha256", source_fit / "inputs.sha256")
                    or not sealed(source_fit / "inputs.sha256", audit)
                    or not sealed(source_fit / "inputs.sha256", source_fit / "model.path")):
                continue
            model = Path((source_fit / "model.path").read_text().strip())
            profile = model / "affect-controls.json"
            status = "Interim candidate · qualification pending" if interim else "Candidate · qualification pending"
            # Only use a decision belonging to this exact checkpoint and sealed receipt.
            for q in receipts.glob("*/qualification/texture-decision.json"):
                try:
                    if read(q.parent / "registration.json")["checkpoint_sha256"] != pin:
                        continue
                    if (not sealed(q.parent / "texture-evidence.sha256", q)
                            or not sealed(q.parent / "render-evidence.sha256", q.parent / "registration.json")):
                        continue
                    prefix = "Interim candidate" if interim else "Candidate"
                    status = f"{prefix} · fitting gates " + ("passed" if read(q).get("selected_candidate") else "missed")
                    break
                except (OSError, ValueError, KeyError, TypeError):
                    continue
            return {"id": pin, "label": fit.parent.name if fit.name in ("fit", "snapshot") else fit.name,
                    "trained_at": checkpoint.stat().st_mtime, "status": status,
                    "updates": result.get("optimizer_updates", result.get("actual_optimizer_groups")),
                    "training_cases": result.get("training_cases") if not interim else None,
                    "strengths": list(dict.fromkeys([0., *plan["strengths"].values()])),
                    "checkpoint": str(checkpoint), "audit": str(audit), "audit_sha256": audit_pin,
                    "model": str(model), "geometry": plan["geometry"], "architecture": plan["model"],
                    "affect_sha256": digest(profile) if profile.is_file() else None,
                    "stage": "parity-" + (fit.parent.name if fit.name in ("fit", "snapshot") else fit.name).split(".")[0]}
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def root() -> Path:
    folder = paths.state_dir() / "auditions"
    folder.mkdir(mode=0o700, exist_ok=True)
    return folder


def job_dir(identifier: str) -> Path:
    if not ID.fullmatch(identifier):
        raise ValueError("Invalid audition identifier")
    return root() / identifier


def job_status(folder: Path) -> dict:
    status = read(folder / "status.json")
    if status["status"] in ACTIVE and time.time() - status["updated"] > 15:
        try:
            pid = int((folder / "runner.pid").read_text())
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            if b"training_suite.observatory.audition" not in cmd or folder.name.encode() not in cmd:
                raise FileNotFoundError
        except (OSError, ValueError):
            status.update(status="failed", message="Audition generator exited before saving a result")
            atomic(folder / "status.json", status)
    return status


def public_checkpoint(checkpoint):
    if checkpoint is None:
        return None
    return {key: checkpoint[key] for key in ("id", "label", "trained_at", "status", "updates", "training_cases", "strengths", "affect_sha256")}


_cached_checkpoint = None
_cached_at = 0.


def state() -> dict:
    global _cached_checkpoint, _cached_at
    if time.monotonic() - _cached_at > 10:
        _cached_checkpoint = latest_checkpoint()
        _cached_at = time.monotonic()
    entries = []
    for path in sorted(root().glob("*/status.json"), key=lambda p: p.parent.stat().st_mtime, reverse=True)[:12]:
        try:
            entries.append(job_status(path.parent))
        except (OSError, ValueError, KeyError):
            continue
    return {"checkpoint": public_checkpoint(_cached_checkpoint), "jobs": entries}


def start(body: dict) -> dict:
    from training_suite.sophon_speech import MAX_TEXT_CHARS, LANGUAGES, validate_speech_text
    from training_suite.sophon_affect import split_affect

    if not isinstance(body, dict):
        raise ValueError("Expected a voice audition request")
    text = body.get("text")
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Enter 1–{MAX_TEXT_CHARS} characters for a short sample")
    validate_speech_text(text)
    cue, _ = split_affect(text)
    language = body.get("language", "en")
    if language not in LANGUAGES or (cue is not None and language != "en"):
        raise ValueError("The selected affect control requires English")
    checkpoint = latest_checkpoint()
    if not checkpoint or body.get("checkpoint") != checkpoint["id"]:
        raise ValueError("The latest checkpoint changed or is unavailable. Refresh and choose again.")
    strength = body.get("strength")
    if type(strength) not in (int, float) or strength not in checkpoint["strengths"]:
        raise ValueError("Choose a registered correction strength")
    if cue is not None and checkpoint["affect_sha256"] is None:
        raise ValueError("This checkpoint has no pinned affect controls")
    seed = body.get("seed")
    if seed is None:
        seed = secrets.randbelow(2**31)
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Seed must be an integer from 0 through 2147483647")
    with (root() / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for path in root().glob("*/status.json"):
            try:
                existing = job_status(path.parent)
            except (OSError, ValueError, KeyError):
                continue
            if existing["status"] in ACTIVE:
                raise ValueError("An audition is already generating; wait for its result")
        identifier = secrets.token_hex(12)
        folder = job_dir(identifier)
        folder.mkdir(mode=0o700)
        request = {"id": identifier, "text": text.strip(), "language": language, "strength": strength,
                   "seed": seed, "checkpoint": checkpoint}
        atomic(folder / "request.json", request)
        status = {"id": identifier, "text": request["text"], "strength": strength, "seed": seed,
                  "checkpoint": public_checkpoint(checkpoint), "status": "queued", "created": time.time(),
                  "updated": time.time(), "message": "Queued for GPU1"}
        atomic(folder / "status.json", status)
        with (folder / "runner.log").open("ab") as log:
            process = subprocess.Popen([sys.executable, "-m", "training_suite.observatory.audition", "run", identifier],
                                       cwd=REPO, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
        (folder / "runner.pid").write_text(str(process.pid))
        return status


def audio_file(identifier: str) -> Path:
    folder = job_dir(identifier)
    if job_status(folder)["status"] != "done":
        raise ValueError("The audition has not finished")
    receipt = read(folder / "receipt.json")
    file = folder / "sample.wav"
    if digest(file) != receipt["audio_sha256"]:
        raise ValueError("Audition PCM changed")
    return file


def run(identifier: str) -> None:
    from training_suite.observatory.release_gpu_scope import release

    folder = job_dir(identifier)
    request = read(folder / "request.json")
    status = read(folder / "status.json")
    checkpoint = request["checkpoint"]
    owner = f"phosphor-voice-audition-{identifier}"
    resources = [f"path:{folder}"]

    def update(state, message, **fields):
        status.update(status=state, message=message, updated=time.time(), **fields)
        atomic(folder / "status.json", status)
        client.report(owner, title="Generate latest native voice checkpoint sample", curriculum="phosphor-voice",
                      stage=checkpoint["stage"], kind="eval", status=state, resources=resources, message=message)

    try:
        update("waiting", "Checking temporary GPU1 capacity")
        while True:
            discovery = broker.discover()
            if discovery.get("available"):
                place = broker.fit(12000, 9000, ["1"])
                if place:
                    break
            update("waiting", "Waiting for available GPU1 capacity; other workloads retained")
            time.sleep(15)
        gpu, budget = place["uuid"], place["mib"]
        resources += ["gpu:1", f"lease:{owner}"]
        atomic(folder / "broker-before.json", discovery)
        chat = Path("/work/chat/gpu-use.md")
        with chat.open("a") as stream:
            stream.write(f"\n- {time.strftime('%F %R %Z')} · {owner}: request {budget} MiB GPU1 for one fresh native checkpoint audition, expected 2–4 minutes. Release as soon as PCM is rendered; retain concurrent evaluation and other owners.\n")
        update("running", f"Loading pinned original Talker and checkpoint on GPU1 ({budget} MiB lease)")
        native = Path(os.environ.get("FTS_VOICE_NATIVE_PYTHON", str(DEFAULT_NATIVE_PYTHON)))
        env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(REPO), str(EXPERIMENT),
               "/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime")),
               "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "2",
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "FTS_NO_AUTO_INSTALL": "1"}
        command = ["docker", "gpu", "run", "--owner", owner, "--gpu", gpu, "--vram-mib", str(budget),
                   "--justification", "One on-demand original Talker native waveform checkpoint audition", "--expected-duration", "240",
                   "--ttl", "120", "--ready-timeout", "240", "--ready-command", f"test -s {shlex.quote(str(folder / 'ready.json'))}", "--",
                   str(native), "-u", str(EXPERIMENT / "generate_checkpoint_audition.py"), str(folder), gpu, str(budget - 500)]
        with (folder / "generation.log").open("ab") as log:
            process = subprocess.Popen(command, cwd=REPO, env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL)
            ready = False
            while process.poll() is None:
                if not ready and (folder / "ready.json").exists():
                    ready = True
                    update("running", "Native Talker ready; generating complete original-level PCM")
                time.sleep(1)
        worker_pid = int((folder / "native.pid").read_text()) if (folder / "native.pid").exists() else process.pid
        atomic(folder / "released.json", release(owner, gpu, worker_pid, 120))
        resources[:] = [f"path:{folder}"]
        with chat.open("a") as stream:
            stream.write(f"\n- {time.strftime('%F %R %Z')} · {owner}: generation exited {process.returncode}; checked broker release.\n")
        if process.returncode:
            raise RuntimeError("Native generation failed. " + (folder / "generation.log").read_text(errors="replace")[-900:])
        receipt = read(folder / "receipt.json")
        if receipt["checkpoint_sha256"] != checkpoint["id"] or digest(folder / "sample.wav") != receipt["audio_sha256"]:
            raise ValueError("Generated sample receipt does not match the requested checkpoint")
        with wave.open(str(folder / "sample.wav")) as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (24000, 1, 2) or not audio.getnframes():
                raise ValueError("Native audition did not produce original 24 kHz mono PCM16")
            seconds = audio.getnframes() / 24000
        update("done", "Ready to play · original PCM, GPU lease released", seconds=seconds, audio_sha256=receipt["audio_sha256"])
    except Exception as error:
        update("failed", str(error)[-1000:])
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["run"])
    cli.add_argument("id")
    args = cli.parse_args()
    run(args.id)
