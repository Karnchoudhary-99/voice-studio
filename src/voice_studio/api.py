"""HTTP API for Voice Cloning Studio — JSON over HTTP, stdlib only.

Every studio operation is exposed as an endpoint so the voice studio
can be driven from another process, a web page, or a curl tour:

- ``GET /health`` — liveness probe.
- ``GET /`` — the browser Web UI (a single HTML page, see
  :mod:`voice_studio.webui`).
- ``GET /v1/voices`` — list the cloned voices in the library.
- ``GET /v1/voices/<name>`` — one voice's speaker profile.
- ``GET /v1/voices/matrix`` — pairwise similarity matrix of the
  library (``?threshold=0.95`` sets the duplicate-cluster threshold).
- ``POST /v1/voices`` — add a speaker profile to the library.
- ``DELETE /v1/voices/<name>`` — remove a voice from the library.
- ``POST /v1/analyze`` — analyse a reference clip into a profile.
- ``POST /v1/compare`` — similarity between two reference clips.
- ``POST /v1/clone`` — reshape a recording into a cloned voice.
- ``POST /v1/speak`` — speak text in a cloned voice, with an optional
  speaking style (``"style"``: neutral/happy/excited/sad/angry/calm),
  optional SSML-lite markup (``"ssml"``: true — break, emphasis,
  prosody, say-as), an optional pronunciation lexicon (``"lexicon"``:
  word -> spoken spelling), optional audio effects (``"effects"``:
  echo/reverb/fade/loudness, each a name string or an object with
  ``"params"``) or an optional prosody source recording
  (``"prosody"``: base64 WAV). SSML and prosody cannot combine: both
  steer delivery, so the request is rejected instead of guessing.
- ``POST /v1/dialogue`` — render a scripted conversation (``"script"``:
  ``[voice]``-tagged turns, optional ``:style`` per turn) in the
  library's voices, joined with a gap or a crossfade; returns the
  joined WAV plus a per-turn report.
- ``POST /v1/narrate`` — render a long-form narration document
  (``"document"``: ``# `` title, ``## `` chapters, ``@voice``/``@style``
  directives) in the library's voices; returns the joined WAV plus a
  per-chapter report, and the SRT captions when ``"srt"`` is true.
- ``POST /v1/evaluate`` — score audio against a speaker profile.
- ``POST /v1/verify`` — accept/reject a clip against a claimed voice.

Pass a token to :class:`VoiceStudioApi` (or ``--token`` to
``voice-studio serve``) and every ``/v1/*`` route requires
``Authorization: Bearer <token>``; ``GET /`` and ``GET /health``
stay public.

Every ``/v1/*`` route is also rate-limited — 120 requests per
minute per Bearer <redacted> (or per client address when no token is
configured), ``0`` disables it. Over the budget the API answers
429 ``{"error": "rate_limited", "retry_after": <seconds>}`` with a
``Retry-After`` header; ``GET /`` and ``GET /health`` are exempt,
and a failed auth check (401) is answered before the limiter runs,
so guessing tokens never spends budget.

Audio travels as base64-encoded WAV bytes (``wav_base64`` fields),
profiles as the same JSON ``SpeakerProfile.to_dict`` produces, so any
HTTP client can use the API without a special codec. Routing lives in
the pure :meth:`VoiceStudioApi.handle` method — it takes a
:class:`Request` and returns a :class:`Response` with no socket
involved — so the whole API is unit-testable without binding a port
(the HTTP server in :mod:`voice_studio.server` is a thin adapter over
it, and binding localhost needs no test).
"""

from __future__ import annotations

import base64
import binascii
import hmac
import json
from collections.abc import Iterator
from dataclasses import dataclass, field

from voice_studio import __version__
from voice_studio.analyze import SpeakerProfile, analyze_samples, describe
from voice_studio.audio import (
    TARGET_SAMPLE_RATE,
    AudioError,
    load_wav_bytes,
    resample,
    write_wav_bytes,
)
from voice_studio.clone import VoiceModel, clone_voice, describe_model
from voice_studio.dialogue import parse_dialogue_script, render_dialogue
from voice_studio.effects import parse_effects
from voice_studio.embedding import cosine_similarity, embed_samples
from voice_studio.eval import evaluate_audio
from voice_studio.lexicon import Lexicon
from voice_studio.library import VoiceLibrary, default_library_dir, describe_entry
from voice_studio.matrix import DEFAULT_MATRIX_THRESHOLD, build_matrix_report
from voice_studio.narration import parse_narration_document, render_narration, to_srt
from voice_studio.prosody import speak_with_prosody
from voice_studio.ratelimit import DEFAULT_RATE_LIMIT, RateLimiter
from voice_studio.stream import iter_speech_chunks
from voice_studio.style import parse_style
from voice_studio.tts import normalize_text, speak
from voice_studio.verify import DEFAULT_VERIFY_THRESHOLD, identify_samples, verify_samples
from voice_studio.webui import WEBUI_HTML

MAX_BODY_BYTES = 64 * 1024 * 1024


class ApiError(Exception):
    """An error that maps to an HTTP status code and a JSON error body."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class Request:
    """One HTTP request, already read off the wire."""

    method: str
    path: str
    body: bytes = b""
    query: dict[str, str] = field(default_factory=dict)
    # HTTP headers, keys lower-cased (the server adapter normalises
    # them); only ``authorization`` is read today, for Bearer tokens.
    headers: dict[str, str] = field(default_factory=dict)
    # Who the request came from (the server adapter fills this with
    # the peer address) — the rate limiter's key when no Bearer token
    # is presented. Empty in tests that do not care about identity.
    client: str = ""

    def bearer_token(self) -> str | None:
        """The token from an ``Authorization: Bearer <token>`` header.

        Returns ``None`` when the header is absent or is not a Bearer
        token — a missing header and a malformed one are both "no
        credentials", not two different errors.
        """
        raw = self.headers.get("authorization")
        if not raw:
            return None
        scheme, _, token = raw.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            return None
        return token.strip()

    def json_body(self) -> dict:
        """Parse the request body as a JSON object.

        Raises ``ApiError`` (400) for empty, malformed, or non-object
        bodies — the API only ever accepts JSON objects.
        """
        if not self.body:
            raise ApiError(400, "request body must be a JSON object")
        try:
            data = json.loads(self.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiError(400, f"request body is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ApiError(400, "request body must be a JSON object")
        return data


@dataclass
class Response:
    """One HTTP response, ready to serialise.

    JSON responses carry a ``payload`` dict. A response with
    ``raw_body`` set instead sends those bytes verbatim with the
    given ``content_type`` — used by the Web UI page (HTML, not
    JSON), so the page is routable through the same pure handler.

    A response with ``stream`` set instead sends its byte chunks one
    at a time over chunked transfer encoding (see
    :func:`voice_studio.server.encode_chunked`) — used by the
    streaming speak endpoint, so the first chunk reaches the client
    before the last sentence is rendered. ``payload`` and
    ``raw_body`` are ignored when ``stream`` is set.
    """

    status: int
    payload: dict = field(default_factory=dict)
    raw_body: bytes | None = None
    content_type: str = "application/json"
    # Extra headers to send with the response — today only
    # ``Retry-After`` on a 429, so a limited client knows how long
    # to wait. The server adapter is responsible for writing them.
    headers: dict[str, str] = field(default_factory=dict)
    # Byte chunks to stream with chunked transfer encoding. The
    # generator is consumed by the server adapter, lazily — a slow
    # renderer yields its next chunk only after the previous one
    # has been written to the wire.
    stream: Iterator[bytes] | None = None


def _wav_field(data: dict, name: str) -> tuple:
    """Decode a base64 WAV field into ``(samples, sample_rate)``.

    Raises ``ApiError`` (400) when the field is missing, not valid
    base64, or not a readable WAV.
    """
    encoded = data.get(name)
    if not isinstance(encoded, str) or not encoded:
        raise ApiError(400, f"field {name!r} must be a base64-encoded WAV")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ApiError(400, f"field {name!r} is not valid base64: {exc}") from exc
    try:
        return load_wav_bytes(raw)
    except AudioError as exc:
        raise ApiError(400, f"field {name!r}: {exc}") from exc


def _wav_base64(samples, sample_rate: int) -> str:
    """Encode samples as a base64 WAV string for a JSON response."""
    return base64.b64encode(write_wav_bytes(samples, sample_rate)).decode("ascii")


def _at_16k(samples, sample_rate: int):
    """Resample to the studio rate when the input is not already there."""
    if sample_rate == TARGET_SAMPLE_RATE:
        return samples
    return resample(samples, sample_rate, TARGET_SAMPLE_RATE)


class VoiceStudioApi:
    """The studio's HTTP routes, as a pure request/response handler.

    Pass ``token`` to require Bearer authentication on every ``/v1/*``
    route: without the token (or with the wrong one) the API answers
    401 ``{"error": "unauthorized"}`` and never touches the library.
    ``GET /`` (the Web UI page) and ``GET /health`` (the liveness
    probe) stay public — the page is how a human operator learns the
    server is up, and a load balancer needs the probe without a
    secret. An empty token is the same as no token (open API).

    ``/v1/*`` routes are also rate-limited (``rate_limit`` requests
    per minute per token, or per client address with no token;
    default 120, 0 disables). Over budget the API answers 429 with
    a ``Retry-After`` header, after the auth check, so a bad token
    still gets its 401 first.
    """

    def __init__(
        self,
        library: VoiceLibrary | None = None,
        token: str | None = None,
        rate_limit: int = DEFAULT_RATE_LIMIT,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        # NB: `or` would discard an empty library — VoiceLibrary
        # defines __len__, so an empty one is falsy.
        self.library = library if library is not None else VoiceLibrary(default_library_dir())
        self.token = token or None
        # A caller-supplied limiter wins (tests inject a small one
        # with a fake clock); otherwise build one from the per-minute
        # budget. 0 disables limiting.
        self.rate_limiter = rate_limiter if rate_limiter is not None else RateLimiter(rate_limit)

    # --- routing -----------------------------------------------------------

    def handle(self, request: Request) -> Response:
        """Route one request and return its response (never raises)."""
        try:
            return self._route(request)
        except ApiError as exc:
            return Response(exc.status, {"error": exc.message})
        except (AudioError, ValueError, KeyError) as exc:
            return Response(400, {"error": str(exc)})

    def _require_auth(self, request: Request) -> None:
        """Reject unauthenticated ``/v1/*`` requests (401).

        No token configured means the API is open. With one configured,
        the presented Bearer token must match exactly — compared with
        :func:`hmac.compare_digest` so the check does not leak the
        token through timing.
        """
        if self.token is None:
            return
        presented = request.bearer_token()
        if presented is None or not hmac.compare_digest(presented, self.token):
            raise ApiError(401, "unauthorized")

    def _rate_limit_key(self, request: Request) -> str:
        """The budget key for this request: its token, or its client.

        With a token configured, auth has already run by the time the
        limiter is consulted, so a presented token is a valid one and
        each token gets its own budget. Without one, the peer address
        is the key (``anonymous`` when the adapter did not fill it in,
        e.g. in tests) — so one address cannot spend another's budget.
        """
        presented = request.bearer_token()
        if presented:
            return f"token:{presented}"
        return f"client:{request.client or 'anonymous'}"

    def _rate_limited_response(self, request: Request) -> Response | None:
        """429 when the key's budget is spent, else ``None`` to proceed.

        Runs after auth, so a 401 is never masked by a 429 — guessing
        tokens does not spend budget, and a limited client still gets
        a 401 for a bad token. ``GET /`` and ``GET /health`` never
        reach here (they return before the ``/v1/`` branch).
        """
        result = self.rate_limiter.allow(self._rate_limit_key(request))
        if result.allowed:
            return None
        return Response(
            429,
            {"error": "rate_limited", "retry_after": result.retry_after},
            headers={"Retry-After": str(result.retry_after)},
        )

    def _route(self, request: Request) -> Response:
        method, path = request.method.upper(), request.path.rstrip("/") or "/"
        if method == "GET" and path == "/":
            return Response(
                200,
                raw_body=WEBUI_HTML.encode("utf-8"),
                content_type="text/html; charset=utf-8",
            )
        if method == "GET" and path == "/health":
            return Response(200, {"status": "ok", "version": __version__})
        if path.startswith("/v1/"):
            self._require_auth(request)
            limited = self._rate_limited_response(request)
            if limited is not None:
                return limited
        if method == "GET" and path == "/v1/voices":
            return self._list_voices()
        if method == "POST" and path == "/v1/voices":
            return self._add_voice(request.json_body())
        # The matrix route must come before the generic /v1/voices/<name>
        # route below, or "matrix" would be read as a voice name.
        if method == "GET" and path == "/v1/voices/matrix":
            return self._matrix(request)
        if method == "GET" and path.startswith("/v1/voices/"):
            return self._get_voice(path[len("/v1/voices/") :])
        if method == "DELETE" and path.startswith("/v1/voices/"):
            return self._delete_voice(path[len("/v1/voices/") :])
        if method == "POST" and path == "/v1/analyze":
            return self._analyze(request.json_body())
        if method == "POST" and path == "/v1/compare":
            return self._compare(request.json_body())
        if method == "POST" and path == "/v1/clone":
            return self._clone(request.json_body())
        if method == "POST" and path == "/v1/speak":
            return self._speak(request.json_body())
        if method == "POST" and path == "/v1/speak/stream":
            return self._speak_stream(request.json_body())
        if method == "POST" and path == "/v1/dialogue":
            return self._dialogue(request.json_body())
        if method == "POST" and path == "/v1/narrate":
            return self._narrate(request.json_body())
        if method == "POST" and path == "/v1/evaluate":
            return self._evaluate(request.json_body())
        if method == "POST" and path == "/v1/verify":
            return self._verify(request.json_body())
        if method == "POST" and path == "/v1/identify":
            return self._identify(request.json_body())
        raise ApiError(404, f"no route for {request.method} {request.path}")

    # --- library -----------------------------------------------------------

    def _list_voices(self) -> Response:
        voices = [
            {
                "name": entry.name,
                "tags": entry.tags,
                "notes": entry.notes,
                "added_at": entry.added_at,
                "mean_f0": entry.profile.mean_f0,
                "duration_s": entry.profile.duration_s,
                "n_references": entry.profile.n_references,
                "summary": describe_entry(entry),
            }
            for entry in self.library.list_voices()
        ]
        return Response(200, {"voices": voices})

    def _matrix(self, request: Request) -> Response:
        raw_threshold = request.query.get("threshold")
        if raw_threshold is None:
            threshold = DEFAULT_MATRIX_THRESHOLD
        else:
            try:
                threshold = float(raw_threshold)
            except ValueError:
                raise ApiError(400, f"threshold must be a number, got {raw_threshold!r}") from None
            if not 0.0 <= threshold <= 1.0:
                raise ApiError(400, f"threshold must be in [0, 1], got {threshold}")
        return Response(200, build_matrix_report(self.library, threshold).to_dict())

    def _get_voice(self, name: str) -> Response:
        try:
            entry = self.library.get(name)
        except KeyError as exc:
            raise ApiError(404, str(exc)) from exc
        return Response(200, {"voice": entry.to_dict()})

    def _add_voice(self, data: dict) -> Response:
        profile_data = data.get("profile")
        if not isinstance(profile_data, dict):
            raise ApiError(400, "field 'profile' must be a speaker profile object")
        try:
            profile = SpeakerProfile.from_dict(profile_data)
        except (KeyError, ValueError, TypeError) as exc:
            raise ApiError(400, f"field 'profile' is not a valid speaker profile: {exc}") from exc
        tags = data.get("tags") or []
        if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
            raise ApiError(400, "field 'tags' must be a list of strings")
        notes = data.get("notes") or ""
        if not isinstance(notes, str):
            raise ApiError(400, "field 'notes' must be a string")
        try:
            entry = self.library.add(
                profile,
                tags=tags,
                notes=notes,
                overwrite=bool(data.get("overwrite", False)),
            )
        except ValueError as exc:
            raise ApiError(409, str(exc)) from exc
        return Response(201, {"voice": entry.to_dict()})

    def _delete_voice(self, name: str) -> Response:
        try:
            self.library.remove(name)
        except KeyError as exc:
            raise ApiError(404, str(exc)) from exc
        return Response(200, {"removed": name})

    # --- analysis ----------------------------------------------------------

    def _analyze(self, data: dict) -> Response:
        samples, sample_rate = _wav_field(data, "wav_base64")
        name = data.get("name")
        if name is not None and not isinstance(name, str):
            raise ApiError(400, "field 'name' must be a string")
        result = analyze_samples(
            samples,
            sample_rate,
            name=name,
            denoise=bool(data.get("denoise", False)),
            source_path="api-upload",
        )
        return Response(
            200,
            {
                "profile": result.profile.to_dict(),
                "n_frames": result.n_frames,
                "summary": describe(result.profile),
                "quality": (None if result.quality is None else result.quality.to_dict()),
            },
        )

    def _compare(self, data: dict) -> Response:
        samples_a, rate_a = _wav_field(data, "wav_a_base64")
        samples_b, rate_b = _wav_field(data, "wav_b_base64")
        profile_a = analyze_samples(samples_a, rate_a, source_path="api-upload-a").profile
        profile_b = analyze_samples(samples_b, rate_b, source_path="api-upload-b").profile
        similarity = cosine_similarity(profile_a.embedding, profile_b.embedding)
        if similarity >= 0.9:
            verdict = "very likely the same voice"
        elif similarity >= 0.8:
            verdict = "possibly the same voice"
        else:
            verdict = "likely different voices"
        return Response(200, {"similarity": similarity, "verdict": verdict, "voices": ["a", "b"]})

    # --- cloning + synthesis -----------------------------------------------

    def _profile_from_body(self, data: dict) -> SpeakerProfile:
        """Resolve a voice from a library name or an inline profile.

        ``{"voice": "<name>"}`` looks the voice up in the library;
        ``{"profile": {...}}`` uses the profile as given. A request
        with neither (or both) is a 400.
        """
        voice = data.get("voice")
        profile_data = data.get("profile")
        if voice is not None and profile_data is not None:
            raise ApiError(400, "give either 'voice' or 'profile', not both")
        if isinstance(voice, str) and voice:
            try:
                return self.library.get(voice).profile
            except KeyError as exc:
                raise ApiError(404, str(exc)) from exc
        if isinstance(profile_data, dict):
            try:
                return SpeakerProfile.from_dict(profile_data)
            except (KeyError, ValueError, TypeError) as exc:
                raise ApiError(
                    400, f"field 'profile' is not a valid speaker profile: {exc}"
                ) from exc
        raise ApiError(400, "give a library voice name ('voice') or a profile ('profile')")

    def _clone(self, data: dict) -> Response:
        profile = self._profile_from_body(data)
        samples, sample_rate = _wav_field(data, "wav_base64")
        model = VoiceModel.from_profile(profile)
        result = clone_voice(
            _at_16k(samples, sample_rate),
            TARGET_SAMPLE_RATE,
            model,
            preserve_formants=bool(data.get("preserve_formants", True)),
            match_timbre=bool(data.get("match_timbre", True)),
        )
        similarity = cosine_similarity(
            embed_samples(result.samples, TARGET_SAMPLE_RATE), model.embedding
        )
        return Response(
            200,
            {
                "wav_base64": _wav_base64(result.samples, TARGET_SAMPLE_RATE),
                "sample_rate": TARGET_SAMPLE_RATE,
                "duration_s": len(result.samples) / TARGET_SAMPLE_RATE,
                "source_f0": result.source_f0,
                "target_f0": result.target_f0,
                "pitch_ratio": result.pitch_ratio,
                "source_centroid": result.source_centroid,
                "target_centroid": result.target_centroid,
                "achieved_centroid": result.achieved_centroid,
                "similarity": similarity,
                "voice": describe_model(model),
            },
        )

    def _speak(self, data: dict) -> Response:
        profile = self._profile_from_body(data)
        text = data.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ApiError(400, "field 'text' must be a non-empty string")
        seed = data.get("seed", 0)
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ApiError(400, "field 'seed' must be an integer")
        style_name = data.get("style", "neutral")
        if not isinstance(style_name, str):
            raise ApiError(400, "field 'style' must be a style name string")
        try:
            style = parse_style(style_name)
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        ssml = data.get("ssml", False)
        if not isinstance(ssml, bool):
            raise ApiError(400, "field 'ssml' must be a boolean")
        lexicon = None
        if "lexicon" in data and data["lexicon"] is not None:
            raw_lexicon = data["lexicon"]
            if not isinstance(raw_lexicon, dict):
                raise ApiError(400, "field 'lexicon' must be an object of word -> spelling")
            try:
                lexicon = Lexicon(entries=raw_lexicon)
            except (ValueError, TypeError) as exc:
                raise ApiError(400, f"field 'lexicon' is invalid: {exc}") from exc
        effects = []
        if "effects" in data and data["effects"] is not None:
            try:
                effects = parse_effects(data["effects"])
            except (ValueError, TypeError) as exc:
                raise ApiError(400, f"field 'effects' is invalid: {exc}") from exc
        has_prosody = "prosody" in data and data["prosody"] is not None
        if ssml and has_prosody:
            raise ApiError(400, "fields 'ssml' and 'prosody' cannot be combined")
        if has_prosody and effects:
            # speak_with_prosody renders its own pipeline, so effects
            # would be silently dropped — refuse instead of lying.
            raise ApiError(400, "fields 'prosody' and 'effects' cannot be combined")
        model = VoiceModel.from_profile(profile)
        if has_prosody:
            source_samples, source_rate = _wav_field(data, "prosody")
            result = speak_with_prosody(
                text,
                model,
                _at_16k(source_samples, source_rate),
                seed=seed,
                style=style,
            )
        else:
            result = speak(
                text, model, seed=seed, style=style, ssml=ssml, lexicon=lexicon, effects=effects
            )
        return Response(
            200,
            {
                "wav_base64": _wav_base64(result.samples, TARGET_SAMPLE_RATE),
                "sample_rate": TARGET_SAMPLE_RATE,
                "text": result.text,
                "duration_s": result.duration_s,
                "n_words": result.n_words,
                "mean_f0": result.mean_f0,
                "target_f0": model.mean_f0,
                "similarity": result.similarity,
                "style": result.style,
                "ssml": result.ssml,
                "lexicon_entries": len(lexicon.entries) if lexicon is not None else 0,
                "effects": [spec.name for spec in effects],
                "prosody": "prosody" in data and data["prosody"] is not None,
                "voice": describe_model(model),
            },
        )

    def _speak_stream(self, data: dict) -> Response:
        """Stream speech as newline-delimited JSON over chunked encoding.

        Each line is one event: ``{"event": "chunk", ...}`` per
        sentence-sized chunk (base64 WAV, index, timings, similarity),
        then a final ``{"event": "done", ...}`` with the totals. The
        text is normalised up front, so an unspeakable request fails
        with a 400 before any chunk is sent — the generator itself
        must never raise mid-stream, or the client would see a
        truncated body after a 200. SSML and effects are refused:
        streaming renders plain text only, like
        :func:`voice_studio.stream.iter_speech_chunks`.
        """
        profile = self._profile_from_body(data)
        text = data.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ApiError(400, "field 'text' must be a non-empty string")
        seed = data.get("seed", 0)
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ApiError(400, "field 'seed' must be an integer")
        style_name = data.get("style", "neutral")
        if not isinstance(style_name, str):
            raise ApiError(400, "field 'style' must be a style name string")
        try:
            style = parse_style(style_name)
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        if data.get("ssml", False):
            raise ApiError(400, "field 'ssml' is not supported while streaming")
        if data.get("effects"):
            raise ApiError(400, "field 'effects' is not supported while streaming")
        lexicon = None
        if "lexicon" in data and data["lexicon"] is not None:
            raw_lexicon = data["lexicon"]
            if not isinstance(raw_lexicon, dict):
                raise ApiError(400, "field 'lexicon' must be an object of word -> spelling")
            try:
                lexicon = Lexicon(entries=raw_lexicon)
            except (ValueError, TypeError) as exc:
                raise ApiError(400, f"field 'lexicon' is invalid: {exc}") from exc
        # Fail fast: normalise now so a bad request is a 400, not a
        # truncated 200 mid-stream. Normalisation is idempotent, so
        # the streaming renderer normalising again is harmless.
        normalised = normalize_text(text, lexicon=lexicon)
        model = VoiceModel.from_profile(profile)

        def events() -> Iterator[bytes]:
            n_chunks = 0
            total_s = 0.0
            for chunk in iter_speech_chunks(
                normalised, model, seed=seed, style=style, lexicon=lexicon
            ):
                n_chunks += 1
                total_s += chunk.duration_s
                yield (
                    json.dumps(
                        {
                            "event": "chunk",
                            "index": chunk.index,
                            "text": chunk.text,
                            "wav_base64": _wav_base64(chunk.samples, TARGET_SAMPLE_RATE),
                            "sample_rate": TARGET_SAMPLE_RATE,
                            "duration_s": round(chunk.duration_s, 3),
                            "start_s": round(chunk.start_s, 3),
                            "mean_f0": round(chunk.mean_f0, 1),
                            "similarity": round(chunk.similarity, 3),
                        }
                    ).encode("utf-8")
                    + b"\n"
                )
            yield (
                json.dumps(
                    {
                        "event": "done",
                        "chunks": n_chunks,
                        "duration_s": round(total_s, 3),
                        "voice": describe_model(model),
                    }
                ).encode("utf-8")
                + b"\n"
            )

        return Response(200, stream=events(), content_type="application/x-ndjson")

    def _dialogue(self, data: dict) -> Response:
        script = data.get("script")
        if not isinstance(script, str) or not script.strip():
            raise ApiError(400, "field 'script' must be a non-empty string")
        seed = data.get("seed", 0)
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ApiError(400, "field 'seed' must be an integer")
        gap_s = data.get("gap_s", 0.4)
        if not isinstance(gap_s, (int, float)) or isinstance(gap_s, bool) or gap_s < 0:
            raise ApiError(400, "field 'gap_s' must be a non-negative number")
        crossfade_ms = data.get("crossfade_ms", 0.0)
        if (
            not isinstance(crossfade_ms, (int, float))
            or isinstance(crossfade_ms, bool)
            or crossfade_ms < 0
        ):
            raise ApiError(400, "field 'crossfade_ms' must be a non-negative number")
        try:
            lines = parse_dialogue_script(script)
            result = render_dialogue(
                lines,
                self.library,
                seed=seed,
                gap_s=float(gap_s),
                crossfade_ms=float(crossfade_ms),
            )
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        return Response(
            200,
            {
                "wav_base64": _wav_base64(result.samples, TARGET_SAMPLE_RATE),
                "sample_rate": TARGET_SAMPLE_RATE,
                "duration_s": result.duration_s,
                "n_lines": result.n_lines,
                "n_words": result.n_words,
                "mean_similarity": result.mean_similarity,
                "summary": result.describe(),
                "lines": [line.to_dict() for line in result.lines],
            },
        )

    def _narrate(self, data: dict) -> Response:
        document = data.get("document")
        if not isinstance(document, str) or not document.strip():
            raise ApiError(400, "field 'document' must be a non-empty string")
        seed = data.get("seed", 0)
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ApiError(400, "field 'seed' must be an integer")
        chapter_gap_s = data.get("chapter_gap_s", 1.0)
        if (
            not isinstance(chapter_gap_s, (int, float))
            or isinstance(chapter_gap_s, bool)
            or chapter_gap_s < 0
        ):
            raise ApiError(400, "field 'chapter_gap_s' must be a non-negative number")
        paragraph_gap_s = data.get("paragraph_gap_s", 0.6)
        if (
            not isinstance(paragraph_gap_s, (int, float))
            or isinstance(paragraph_gap_s, bool)
            or paragraph_gap_s < 0
        ):
            raise ApiError(400, "field 'paragraph_gap_s' must be a non-negative number")
        default_voice = data.get("default_voice")
        if default_voice is not None and not isinstance(default_voice, str):
            raise ApiError(400, "field 'default_voice' must be a voice name string")
        want_srt = data.get("srt", False)
        if not isinstance(want_srt, bool):
            raise ApiError(400, "field 'srt' must be a boolean")
        try:
            parsed = parse_narration_document(document)
            result = render_narration(
                parsed,
                self.library,
                seed=seed,
                chapter_gap_s=float(chapter_gap_s),
                paragraph_gap_s=float(paragraph_gap_s),
                default_voice=default_voice,
            )
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        return Response(
            200,
            {
                "wav_base64": _wav_base64(result.samples, TARGET_SAMPLE_RATE),
                "sample_rate": TARGET_SAMPLE_RATE,
                "title": result.title,
                "duration_s": result.duration_s,
                "n_chapters": result.n_chapters,
                "n_words": result.n_words,
                "mean_similarity": result.mean_similarity,
                "summary": result.describe(),
                "chapters": [chapter.to_dict() for chapter in result.chapters],
                "srt": to_srt(result) if want_srt else None,
            },
        )

    def _verify(self, data: dict) -> Response:
        profile = self._profile_from_body(data)
        samples, sample_rate = _wav_field(data, "wav_base64")
        threshold = data.get("threshold", DEFAULT_VERIFY_THRESHOLD)
        if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
            raise ApiError(400, "field 'threshold' must be a number")
        result = verify_samples(
            _at_16k(samples, sample_rate),
            TARGET_SAMPLE_RATE,
            profile,
            threshold=float(threshold),
        )
        return Response(
            200,
            {
                "similarity": result.similarity,
                "threshold": result.threshold,
                "accepted": result.accepted,
                "margin": result.margin,
                "voice": profile.name,
                "summary": result.describe(),
            },
        )

    def _identify(self, data: dict) -> Response:
        """Rank an uploaded clip against every library voice.

        Verification asks "is this Alice?"; identification asks "who
        is this?" — the same embedding, scored against the whole
        library instead of one claimed voice. ``identified`` is true
        when the closest voice clears ``threshold`` (default 0.85);
        ``top_n`` (default 3) caps the ranking.
        """
        samples, sample_rate = _wav_field(data, "wav_base64")
        threshold = data.get("threshold", DEFAULT_VERIFY_THRESHOLD)
        if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
            raise ApiError(400, "field 'threshold' must be a number")
        if not 0.0 <= threshold <= 1.0:
            raise ApiError(400, "field 'threshold' must be in [0, 1]")
        top_n = data.get("top_n", 3)
        if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
            raise ApiError(400, "field 'top_n' must be a positive integer")
        profiles = [entry.profile for entry in self.library.list_voices()]
        result = identify_samples(
            _at_16k(samples, sample_rate),
            TARGET_SAMPLE_RATE,
            profiles,
            threshold=float(threshold),
            top_n=top_n,
        )
        return Response(
            200,
            {
                "identified": result.identified,
                "threshold": result.threshold,
                "best": (
                    {"voice": result.best[0], "similarity": round(result.best[1], 3)}
                    if result.best
                    else None
                ),
                "ranked": [
                    {"voice": name, "similarity": round(similarity, 3)}
                    for name, similarity in result.ranked
                ],
                "summary": result.describe(),
            },
        )

    def _evaluate(self, data: dict) -> Response:
        profile = self._profile_from_body(data)
        samples, sample_rate = _wav_field(data, "wav_base64")
        evaluation = evaluate_audio(
            _at_16k(samples, sample_rate),
            TARGET_SAMPLE_RATE,
            VoiceModel.from_profile(profile),
        )
        return Response(
            200,
            {
                "similarity": evaluation.similarity,
                "mean_f0": evaluation.mean_f0,
                "pitch_error_semitones": evaluation.pitch_error_semitones,
                "centroid": evaluation.centroid,
                "brightness_error": evaluation.brightness_error,
                "clipping_fraction": evaluation.artifacts.clipping_fraction,
                "dc_offset": evaluation.artifacts.dc_offset,
                "overall_score": evaluation.overall_score,
                "verdict": evaluation.verdict,
                "passed": evaluation.passed,
                "summary": evaluation.describe(),
            },
        )
