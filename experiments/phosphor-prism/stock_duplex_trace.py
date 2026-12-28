"""Observe pinned Sophon requests at the model boundary without changing their output."""
from __future__ import annotations

import base64
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from time import monotonic_ns

PLUGIN = "ab1ca536f3b9723506492891901f1a638a632b3b53e43c3d1a4d104555890e47"


def install(duplex, destination):
    """Record the original plugin's decisions and generation-specific PCM receipts."""
    plugin = duplex.SophonRealtimeDuplexPlugin
    plane = duplex.SophonDataPlane

    def record(kind, request, **fields):
        event = {"event": kind, "request": request, "monotonic_ns": monotonic_ns(), **fields}
        with destination.open("a") as stream:
            stream.write(json.dumps(event, separators=(",", ":")) + "\n")

    original_plan = plugin.plan_append

    @wraps(original_plan)
    def plan(self, **kwargs):
        payload = kwargs["payload"]
        result = original_plan(self, **kwargs)
        if isinstance(payload, dict):
            request = kwargs["request_id"]
            info = self._reqs.get(request)
            if info is not None:
                record("request", request, request_kind=info["kind"], speculative=bool(info.get("spec")),
                       session_buffer=payload.get("sophon_buf"), seq=kwargs["seq"],
                       turn_seq=kwargs["turn_seq"], released=bool(info.get("released")))
        return result

    original_check = plugin._finish_check

    @wraps(original_check)
    def check(self, rid, info):
        before = info.get("done")
        result = original_check(self, rid, info)
        if not before and info.get("done"):
            perm = info["perm"]
            scores = duplex.np.array([info["top"].get(duplex.LET[i], -1e9) for i in range(len(perm))])
            weights = duplex.np.exp(scores - scores.max())
            probs = (weights / weights.sum()).tolist()
            record("assessment", rid, options=perm, probabilities=probs,
                   threshold=info["thr"], finished=probs[perm.index(0)])
        return result

    original_release = plugin._release
    original_drop = plugin._drop
    original_accept = duplex.SophonBuffer._accept_reply

    @wraps(original_accept)
    def accept(self, audio_bytes):
        result = original_accept(self, audio_bytes)
        record("commit", self.prev_rid, session_buffer=id(self), input_bytes=len(audio_bytes))
        return result

    @wraps(original_release)
    def release(self, spec_id):
        result = original_release(self, spec_id)
        record("release" if result else "release_refused", self._spec_rid.get(spec_id), spec_id=spec_id)
        return result

    @wraps(original_drop)
    def drop(self, spec_id):
        result = original_drop(self, spec_id)
        record("drop", self._spec_rid.get(spec_id), spec_id=spec_id)
        return result

    original_project = plane.project

    @wraps(original_project)
    def project(self, result, *, context=None):
        # Preserve the original generator and every returned event in order.
        rows = result.get("data_plane_outputs", []) if isinstance(result, dict) else []
        active = []
        for output in rows:
            req = output.request_id
            info = self.plugin._reqs.get(req)
            if info and info["kind"] == "reply":
                first = not info.get("a_text")
                active.append((req, info, first, len(info["held"])))
        for event in original_project(self, result, context=context):
            if event.get("audio_data"):
                block = base64.b64decode(event["audio_data"])
                record("output_pcm", event["data_plane_request_id"], pcm_sha256=sha256(block).hexdigest(),
                       bytes=len(block), turn=event.get("model_turn_id"))
            yield event
        for req, info, first, held in active:
            if first and info.get("a_text"):
                record("first_text", req, released=bool(info.get("released")))
            for result in info["held"][held:]:
                if result.get("audio_data"):
                    block = base64.b64decode(result["audio_data"])
                    record("private_pcm", req, pcm_sha256=sha256(block).hexdigest(), bytes=len(block))

    plugin.plan_append = plan
    plugin._finish_check = check
    plugin._release = release
    plugin._drop = drop
    duplex.SophonBuffer._accept_reply = accept
    plane.project = project


def main():
    # Import the same installed module that vLLM will use. A source change
    # must be reviewed before applying a hook to a different protocol.
    from sophon_realtime import duplex
    if sha256(Path(duplex.__file__).read_bytes()).hexdigest() != PLUGIN:
        raise RuntimeError("Sophon plugin differs from the registered revision")
    destination = Path(sys.argv.pop(1))
    install(duplex, destination)
    runpy.run_path(sys.argv.pop(1), run_name="__main__")


if __name__ == "__main__":
    main()
