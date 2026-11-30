"""HTTP server adapter for the Voice Cloning Studio API (stdlib only).

A thin wrapper around :class:`voice_studio.api.VoiceStudioApi`: it
reads the request off the wire, hands it to the pure handler, and
writes the JSON response back. All routing, validation, and audio
work lives in :mod:`voice_studio.api`, so this module has no socket
binding in the test suite — the handler is exercised in-process there,
and the live server is exercised by the ``examples/api.sh`` tour.

Run it with ``voice-studio serve`` (default ``127.0.0.1:8000``).
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from voice_studio.api import MAX_BODY_BYTES, Request, VoiceStudioApi
from voice_studio.library import VoiceLibrary, default_library_dir

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


class _ApiRequestHandler(BaseHTTPRequestHandler):
    """Translate HTTP requests into :class:`Request` objects."""

    protocol_version = "HTTP/1.1"

    def _handle(self, method: str) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._send_json(400, {"error": "invalid Content-Length header"})
            return
        if length > MAX_BODY_BYTES:
            self._send_json(413, {"error": "request body too large"})
            return
        body = self.rfile.read(length) if length else b""
        path = self.path.split("?", 1)[0]
        request = Request(method=method, path=path, body=body)
        response = self.server.api.handle(request)  # type: ignore[attr-defined]
        if response.raw_body is not None:
            self._send(response.status, response.raw_body, response.content_type)
        else:
            self._send_json(response.status, response.payload)

    def _send(self, status: int, data: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        self._send(status, data, "application/json")

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_DELETE(self) -> None:
        self._handle("DELETE")

    def log_message(self, *args: object) -> None:
        # Keep the console clean: one line per request is enough.
        pass


def make_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    library: VoiceLibrary | None = None,
) -> ThreadingHTTPServer:
    """Build (and bind) the API server; call ``serve_forever()`` on it."""
    # NB: `or` would discard an empty library — VoiceLibrary defines
    # __len__, so an empty one is falsy (same trap as api.py fixed in
    # session 3; make_server kept the old form and silently served the
    # default library when handed an empty one).
    api = VoiceStudioApi(
        library if library is not None else VoiceLibrary(default_library_dir())
    )
    server = ThreadingHTTPServer((host, port), _ApiRequestHandler)
    server.api = api  # type: ignore[attr-defined]
    server.daemon_threads = True
    return server


def serve(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    library: VoiceLibrary | None = None,
) -> None:
    """Serve the studio API until interrupted (Ctrl-C)."""
    server = make_server(host, port, library)
    actual_port = server.server_address[1]
    print(f"Voice Cloning Studio API listening on http://{host}:{actual_port}")
    print("Press Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.server_close()
