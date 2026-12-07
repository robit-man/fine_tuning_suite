"""Preserve completed acoustic attempts and archive interrupted captures on resume."""

from contextlib import contextmanager
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
from uuid import uuid4

from score_tool_horizon import verify_artifacts


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


@contextmanager
def recording_directory(output, identity, *, resume):
    output.mkdir(mode=0o700, exist_ok=resume)
    lock_path = output / ".capture.lock"
    with lock_path.open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        stamp = output / "capture-identity.json"
        if stamp.is_file():
            if json.loads(stamp.read_text()) != identity:
                raise ValueError("the frozen capture configuration changed")
        else:
            if any(item != lock_path for item in output.iterdir()):
                raise ValueError("cannot resume a nonempty capture directory without its identity record")
            write_json(stamp, identity)
        yield


def next_attempt(output, case_id, runtime_id, panel_sha):
    case = output / case_id
    if not case.exists():
        return True
    receipt = case / "receipt.json"
    if receipt.is_file():
        capture = json.loads(receipt.read_text())
        if (capture.get("runtime_id") != runtime_id or capture.get("panel_sha256") != panel_sha
                or not verify_artifacts(case, capture)):
            raise ValueError(f"completed capture evidence changed for {case_id}")
        return False
    interrupted = output / "interrupted-attempts"
    interrupted.mkdir(mode=0o700, exist_ok=True)
    case.rename(interrupted / f"{case_id}-{uuid4().hex}")
    return True


def publish_receipt(directory, result):
    staging = directory / "receipt.pending.json"
    write_json(staging, result)
    staging.rename(directory / "receipt.json")
