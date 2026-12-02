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
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from voice_studio.api import MAX_BODY_BYTES, Request, VoiceStudioApi
from voice_studio.library import VoiceLibrary, default_library_dir
from voice_studio.ratelimit import DEFAULT_RATE_LIMIT, RATE_LIMIT_ENV_VAR

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000

# Environment variable the CLI falls back to when no --token is given,
# so the secret never has to appear in shell history or `ps` output.
TOKEN_ENV_VAR = "VOICE_STUDIO_TOKEN"


def resolve_token(flag: str | None = None) -> str | None:
    """Pick the API token: explicit flag wins, then the environment.

    Returns ``None`` (open API) when neither is set or both are blank.
    """
    for candidate in (flag, os.environ.get(TOKEN_ENV_VAR)):
        if candidate and candidate.strip():
            return candidate.strip()
    return None


def resolve_rate_limit(flag: int | None = None) -> int:
    """Pick the per-minute rate limit: explicit flag wins, then env.

    Blank env means the default (120). A non-integer or negative
    value raises :class:`ValueError` — the CLI turns that into a
    usage error instead of starting a misconfigured server.
    """
    if flag is not None:
        if flag < 0:
            raise ValueError("--rate-limit must be a non-negative integer")
        return flag
    raw = os.environ.get(RATE_LIMIT_ENV_VAR)
    if raw is None or not raw.strip():
        return DEFAULT_RATE_LIMIT
    try:
        value = int(raw.strip(), 10)
    except ValueError:
        raise ValueError(
            f"{RATE_LIMIT_ENV_VAR} must be a non-negative integer, got {raw!r}"
        ) from None
    if value < 0:
        raise ValueError(f"{RATE_LIMIT_ENV_VAR} must be a non-negative integer, got {raw!r}")
    return value


def encode_chunked(chunks) -> bytes:
    """Frame byte chunks as one chunked-transfer-encoding body.

    Pure (no sockets), so the framing is unit-testable: each chunk
    becomes ``<hex size> CRLF <data> CRLF`` and the body ends with
    the zero-length terminator ``0 CRLF CRLF``. Empty chunks are
    skipped — a zero-length frame would end the body early.
    """
    out = bytearray()
    for chunk in chunks:
        if not chunk:
            continue
        out += f"{len(chunk):x}\r\n".encode("ascii")
        out += chunk
        out += b"\r\n"
    out += b"0\r\n\r\n"
    return bytes(out)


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
        # The query string is parsed (first value wins) and handed to
        # the pure handler — endpoints such as /v1/voices/matrix read
        # their parameters from it, so dropping it would silently
        # ignore ?threshold=... on a live server.
        split = urlsplit(self.path)
        path = split.path
        query = {key: values[0] for key, values in parse_qs(split.query).items()}
        # Only the Authorization header crosses into the pure handler,
        # lower-cased to match Request.bearer_token()'s lookup; the
        # rest of the wire headers stay the adapter's business.
        headers = {}
        auth = self.headers.get("Authorization")
        if auth:
            headers["authorization"] = auth
        request = Request(
            method=method,
            path=path,
            body=body,
            query=query,
            headers=headers,
            client=self.client_address[0],
        )
        response = self.server.api.handle(request)  # type: ignore[attr-defined]
        if response.stream is not None:
            self._send_stream(
                response.status,
                response.stream,
                response.content_type,
                response.headers,
            )
        elif response.raw_body is not None:
            self._send(
                response.status,
                response.raw_body,
                response.content_type,
                response.headers,
            )
        else:
            self._send_json(response.status, response.payload, response.headers)

    def _send_stream(
        self,
        status: int,
        chunks,
        content_type: str,
        headers: dict | None = None,
    ) -> None:
        """Send a streaming response with chunked transfer encoding.

        Each chunk is framed and flushed as it arrives, so the client
        receives the first piece before the generator produces the
        last — that is the whole point of a streaming endpoint. The
        generator is consumed lazily: rendering happens between
        writes, not before the response starts.
        """
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for chunk in chunks:
            if not chunk:
                continue
            self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
            self.wfile.write(chunk)
            self.wfile.write(b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _send(
        self,
        status: int,
        data: bytes,
        content_type: str,
        headers: dict | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status: int, payload: dict, headers: dict | None = None) -> None:
        data = json.dumps(payload).encode("utf-8")
        self._send(status, data, "application/json", headers)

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
    token: str | None = None,
    rate_limit: int = DEFAULT_RATE_LIMIT,
) -> ThreadingHTTPServer:
    """Build (and bind) the API server; call ``serve_forever()`` on it."""
    # NB: `or` would discard an empty library — VoiceLibrary defines
    # __len__, so an empty one is falsy (same trap as api.py fixed in
    # session 3; make_server kept the old form and silently served the
    # default library when handed an empty one).
    api = VoiceStudioApi(
        library if library is not None else VoiceLibrary(default_library_dir()),
        token=token,
        rate_limit=rate_limit,
    )
    server = ThreadingHTTPServer((host, port), _ApiRequestHandler)
    server.api = api  # type: ignore[attr-defined]
    server.daemon_threads = True
    return server


def serve(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    library: VoiceLibrary | None = None,
    token: str | None = None,
    rate_limit: int = DEFAULT_RATE_LIMIT,
) -> None:
    """Serve the studio API until interrupted (Ctrl-C)."""
    server = make_server(host, port, library, token=token, rate_limit=rate_limit)
    actual_port = server.server_address[1]
    print(f"Voice Cloning Studio API listening on http://{host}:{actual_port}")
    if token:
        print("API token authentication is ON for /v1/* routes.")
    if rate_limit:
        print(f"Rate limit: {rate_limit} requests/minute per key on /v1/* routes.")
    else:
        print("Rate limiting is OFF.")
    print("Press Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.server_close()
