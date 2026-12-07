"""Bind the pinned Prism v3 profile and readiness to every official replay receipt."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def verify(run, manifest, preflight):
    profile_path = run / "profile.json"
    profile = read_json(profile_path)
    if profile.get("qwen4", {}).get("reasoning_effort") != "low":
        raise ValueError("the pinned Prism benchmark profile must use low native thinking")
    inventory = read_json(manifest)["recordings"]
    identities = {row["recording_id"]: row["input_sha256"] for row in inventory}
    selected = (run / "selected-recordings.txt").read_text().splitlines()
    manifest_sha = digest(manifest)
    if (len(inventory) != 100 or len(identities) != len(inventory) or selected != list(identities)
            or manifest_sha != (run / "manifest-sha256.txt").read_text().strip()):
        raise ValueError("the Prism capture plan differs from the ordered official inventory")
    profile_sha = digest(profile_path)
    client_revision = (run / "serving-revision.txt").read_text().strip()
    result = {"recordings_registered": len(inventory), "manifest_sha256": manifest_sha,
              "profile_sha256": profile_sha, "client_revision": client_revision, "native_reasoning_effort": "low"}
    if preflight:
        return {**result, "scope": "planned configuration"}

    model_ready, talker_ready = (run / name for name in ("model.ready", "speech.ready"))
    ready = read_json(model_ready)
    if (ready["status"] != "ready" or ready["native_reasoning_effort"] != "low"
            or ready["speak_tool_prefaces"] is not False or read_json(talker_ready)["ok"] is not True):
        raise ValueError("the deployed Prism runtime and original Talker did not report the pinned configuration")
    official_path = run / "official-tool-score.json"
    official = read_json(official_path)
    rows = official["rows"]
    scored = {row["recording_id"]: row["receipt_sha256"] for row in rows}
    runtime = official["runtime"]
    if (official["recording_manifest_sha256"] != manifest_sha or len(rows) != len(identities)
            or scored.keys() != identities.keys() or official["summary"]["captured_recordings"] != len(identities)
            or runtime["trailing_seconds"] != 45):
        raise ValueError("the Prism official score does not cover the registered 45-second captures")

    errors = 0
    for recording, input_sha in identities.items():
        capture = run / "captures" / recording
        receipt_bytes = (capture / "replay.json").read_bytes()
        receipt = json.loads(receipt_bytes)
        identity = receipt["identity"]
        expected = {"recording_id": recording, "manifest_sha256": manifest_sha, "input_sha256": input_sha, **runtime}
        dispatch = receipt["client_dispatch_profile"]
        if (scored[recording] != sha256(receipt_bytes).hexdigest()
                or any(identity[key] != value for key, value in expected.items())
                or (dispatch["profile_sha256"], dispatch["client_revision"]) != (profile_sha, client_revision)):
            raise ValueError(f"the official Prism receipt does not match its configuration: {recording}")
        error = bool(receipt["capture_error"])
        events_path = capture / "events.jsonl"
        artifacts = {"output.wav": receipt["output_sha256"], "client.log": receipt["client_log_sha256"]}
        if events_sha := receipt["client_events_sha256"]:
            artifacts[events_path.name] = events_sha
        elif events_path.exists() or not error:
            raise ValueError(f"the Prism event trace is unbound: {recording}")
        if any(digest(capture / name) != checksum for name, checksum in artifacts.items()):
            raise ValueError(f"a sealed Prism replay artifact changed: {recording}")
        errors += error

    return {**result, "scope": "deployed readiness and complete official replay receipts", "runtime": runtime,
            "recordings_verified": len(scored), "capture_errors": errors, "model_ready_sha256": digest(model_ready),
            "talker_ready_sha256": digest(talker_ready), "official_score_sha256": digest(official_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.run, args.manifest, args.preflight), indent=2))


if __name__ == "__main__":
    main()
