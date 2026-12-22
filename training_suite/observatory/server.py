"""The observatory daemon: an HTTP + server-sent-events API on 127.0.0.1 and the window's page.

  GET  /                  the page            GET  /api/state    everything, once
  GET  /api/stream        state on change      GET  /api/health   {"ok": true}
  POST /api/report        one state or a list  POST /api/curriculum  a curriculum definition
  POST /api/stage         {curriculum, stage, status?, note?}
  POST /api/attach        a source spec        POST /api/detach   {"id"}
  POST /api/forget        {"workflow"}
"""

from __future__ import annotations

import json
from hashlib import sha256
import logging
import re
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit

from training_suite.observatory import audition, paths
from training_suite.observatory.dashboard import dashboard_view
from training_suite.observatory.resources import Probe
from training_suite.observatory.sources import Watcher
from training_suite.observatory.store import Store

TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".svg": "image/svg+xml"}
LOG = logging.getLogger(__name__)


def definition_digest(definition: dict) -> str:
    return sha256(json.dumps(definition, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Observatory:
    def __init__(self):
        state = paths.state_dir()
        self.store = Store(state / "snapshot.json")
        self.probe = Probe()
        self.watcher = Watcher(self.store, state / "sources.json")
        self.load_curricula(restore_sources=True)

    def load_curricula(self, *, restore_sources: bool = False) -> None:
        for path in sorted(paths.CURRICULA.glob("*.json")):
            try:
                definition = json.loads(path.read_text())
                revision = definition.get("revision") or 0
                fingerprint = definition_digest(definition)
                with self.store.lock:
                    known = self.store.curricula.get(definition["id"])
                    current_revision = (known.get("revision") or 0) if known is not None else None
                    current_fingerprint = known.get("_definition_digest") if known is not None else None
                    same_revision_change = revision == current_revision and current_fingerprint is not None and (
                        fingerprint != current_fingerprint
                    )
                    changed = current_revision is None or revision > current_revision or same_revision_change
                    if known is not None and revision == current_revision and current_fingerprint is None:
                        # Older snapshots did not store source fingerprints.
                        # Establish the file baseline while preserving live edits.
                        known["_definition_digest"] = fingerprint
                        fingerprints = {stage["id"]: definition_digest(stage) for stage in definition.get("stages", [])}
                        for stage in known.get("stages", []):
                            if stage["id"] in fingerprints:
                                stage["_definition_digest"] = fingerprints[stage["id"]]
                    if changed:
                        previous_stages = {stage["id"]: stage for stage in (known or {}).get("stages", [])}
                        stages = []
                        for stage in definition.get("stages", []):
                            previous = previous_stages.get(stage["id"], {})
                            stage_fingerprint = definition_digest(stage)
                            if same_revision_change and previous.get("_definition_digest") == stage_fingerprint:
                                # A different stage was edited. Preserve this
                                # stage's live status, notes and countdown.
                                stages.append(dict(previous))
                                continue
                            stage["_definition_digest"] = stage_fingerprint
                            stages.append(stage)
                            if stage.get("status") in ("done", "skipped", "failed") or "estimated_end" in stage:
                                continue
                            for field in ("estimated_end", "estimated_measured_end", "estimated_workflow", "estimated_note", "estimated_includes_wait"):
                                if field in previous:
                                    stage[field] = previous[field]
                        self.store.curriculum({
                            **{k: v for k, v in definition.items() if k != "sources"},
                            "stages": stages, "_definition_digest": fingerprint,
                        })
                if changed or (restore_sources and revision == current_revision):
                    attached = {spec["id"] for spec in self.watcher.specs()}
                    for spec in definition.get("sources", []):
                        if changed or spec.get("id") not in attached:
                            self.watcher.attach({"curriculum": definition["id"], **spec})
            except (OSError, ValueError, KeyError, TypeError, AttributeError, re.error):
                LOG.exception("Could not load curriculum %s", path)

    def state(self) -> dict:
        return {**self.store.view(), "resources": self.probe.view(), "sources": self.watcher.specs()}

    def start(self) -> None:
        self.probe.start()
        self.watcher.start()
        threading.Thread(target=self._saver, daemon=True, name="observatory-saver").start()

    def _saver(self) -> None:
        while True:
            time.sleep(15)
            self.load_curricula()
            try:
                self.store.save()
            except OSError:
                LOG.exception("Could not save the observatory snapshot")


def handler(observatory: Observatory):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def _json(self, body, status: int = 200) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            route = self.path.split("?", 1)[0]
            if route == "/api/health":
                return self._json({"ok": True, "service": "fine-tuning-observatory"})
            if route == "/api/state":
                return self._json(observatory.state())
            if route == "/api/dashboard":
                return self._json(dashboard_view(observatory.state(), dict(parse_qsl(urlsplit(self.path).query))))
            if route == "/api/audition":
                return self._json(audition.state())
            if route.startswith("/api/audition/audio/"):
                try:
                    return self._audio(audition.audio_file(route.removeprefix("/api/audition/audio/")))
                except (OSError, ValueError, KeyError):
                    return self._json({"error": "Audition audio unavailable"}, 404)
            if route == "/api/stream":
                return self._stream()
            name = "index.html" if route in ("/", "/index.html") else route.removeprefix("/static/")
            target = (paths.STATIC / name).resolve()
            if paths.STATIC not in target.parents or not target.is_file():
                return self._json({"error": "not found"}, 404)
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", TYPES.get(target.suffix, "application/octet-stream"))
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _audio(self, target):
            # The browser can seek within the exact original PCM WAV.
            data = target.read_bytes()
            start, end = 0, len(data) - 1
            status = 200
            range_header = self.headers.get("Range")
            if range_header:
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", range_header)
                if match:
                    start = int(match[1])
                    end = min(end, int(match[2])) if match[2] else end
                    if start > end:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{len(data)}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    status = 206
            self.send_response(status)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Accept-Ranges", "bytes")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data[start:end + 1])

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            version = -1
            try:
                while True:
                    version = observatory.store.wait(version, timeout=5.0)
                    self.wfile.write(b"data: " + json.dumps(observatory.state()).encode() + b"\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_POST(self):
            try:
                route = self.path.split("?", 1)[0]
                length = int(self.headers.get("Content-Length") or 0)
                if route == "/api/audition":
                    if (self.headers.get_content_type() != "application/json" or not 0 <= length <= 16384
                            or self.headers.get("Origin") not in (None, paths.base_url(), f"http://localhost:{paths.PORT}")):
                        return self._json({"error": "Audition requires a local JSON request"}, 400)
                body = json.loads(self.rfile.read(length) or b"{}")
                if route == "/api/audition":
                    return self._json(audition.start(body), 202)
                return self._json(self._post(route, body))
            except (ValueError, KeyError, TypeError) as error:
                return self._json({"error": str(error)}, 400)

        def _post(self, route: str, body):
            store, watcher = observatory.store, observatory.watcher
            if route == "/api/report":
                events = body if isinstance(body, list) else [body]
                return {"workflows": [store.report(event)["id"] for event in events]}
            if route == "/api/curriculum":
                store.curriculum({k: v for k, v in body.items() if k != "sources"})
                ids = [watcher.attach({"curriculum": body["id"], **spec}) for spec in body.get("sources", [])]
                return {"curriculum": body["id"], "sources": ids}
            if route == "/api/stage":
                store.stage(body["curriculum"], body["stage"], status=body.get("status"), note=body.get("note"),
                            workflows=body.get("workflows"), estimate_minutes=body.get("estimate_minutes"),
                            remaining_minutes=body.get("remaining_minutes"),
                            remaining_workflow=body.get("remaining_workflow"),
                            measured_remaining_seconds=body.get("measured_remaining_seconds"),
                            remaining_includes_wait=body.get("remaining_includes_wait", False))
                return {"ok": True}
            if route == "/api/attach":
                return {"source": watcher.attach(body)}
            if route == "/api/detach":
                return {"detached": watcher.detach(body["id"])}
            if route == "/api/forget":
                store.forget(body["workflow"])
                return {"ok": True}
            raise KeyError(f"no route {route}")

    return Handler


def serve() -> None:
    observatory = Observatory()
    server = ThreadingHTTPServer((paths.HOST, paths.PORT), handler(observatory))
    server.daemon_threads = True
    observatory.start()
    print(json.dumps({"status": "ready", "url": paths.base_url()}), flush=True)

    def stop(*_):  # SIGTERM saves state before exit, so a restart loses nothing
        observatory.store.save()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    try:
        server.serve_forever()
    finally:
        observatory.store.save()
