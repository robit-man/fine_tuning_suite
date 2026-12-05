"""Serve the local browser qualification fixtures with one deterministic redirect."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from sys import argv
from urllib.parse import urlsplit


class FixtureHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if urlsplit(self.path).path == "/executor/redirect/wrong-hop/":
            self.send_response(302)
            self.send_header("Location", "/executor/redirect/wrong/")
            self.end_headers()
            return
        if self.path == "/voice/chain-redirect/destination/":
            self.send_response(302)
            self.send_header("Location", "/voice/chain-redirect/wrong/")
            self.end_headers()
            return
        if self.path == "/controlled-unavailable":
            self.send_error(503, "Fixture service is unavailable")
            return
        super().do_GET()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


with ThreadingHTTPServer(("127.0.0.1",8083), partial(FixtureHandler, directory=argv[1])) as server:
    server.serve_forever()
