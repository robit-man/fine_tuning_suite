"""Wait for a completed native worker's exact CUDA lease to clear through the broker."""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
from time import monotonic, sleep


BROKER_LEASES = Path("/var/lib/ollama-unify/leases.json")


def owned_leases(records, owner, gpu):
    owned = [record for record in records if record["owner"] == owner]
    if len(owned) > 1 or any(record["gpu_uuids"] != [gpu] for record in owned):
        raise ValueError("The registered owner does not have one matching CUDA scope")
    return owned


def release(owner, gpu, worker_pid, timeout):
    if worker_pid <= 0 or timeout <= 0:
        raise ValueError("A positive GPU worker PID and release timeout are required")
    deadline = monotonic() + timeout
    delayed = False
    while True:
        result = subprocess.run(["docker", "gpu", "discover"], capture_output=True, text=True, check=True, timeout=8)
        discovery = json.loads(result.stdout)
        if not discovery["available"]:
            raise RuntimeError("The CUDA lease broker is unavailable")
        if not owned_leases(discovery["active_leases"] + discovery.get("idle_leases", []), owner, gpu):
            return discovery
        if monotonic() >= deadline:
            raise TimeoutError("The completed CUDA worker's lease remains reserved by the broker")
        if Path(f"/proc/{worker_pid}").exists():
            sleep(3)
            continue
        state = json.loads(BROKER_LEASES.read_text())
        owned = owned_leases(state["leases"], owner, gpu)
        if owned:
            token = owned[0]["token"]
            try:
                attempt = subprocess.run(["docker", "gpu", "release", token], capture_output=True, text=True, timeout=8)
            except subprocess.TimeoutExpired:
                if not delayed:
                    print("Waiting for the broker to confirm normal release.", flush=True)
                    delayed = True
            else:
                if attempt.returncode and not delayed:
                    print("The broker deferred release while verifying CUDA cleanup.", flush=True)
                    delayed = True
        sleep(3)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--worker-pid", type=int, required=True)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    snapshot = release(args.owner, args.gpu, args.worker_pid, args.timeout)
    temporary = args.out.with_suffix(".json.partial")
    temporary.write_text(json.dumps(snapshot, indent=2) + "\n")
    temporary.replace(args.out)
