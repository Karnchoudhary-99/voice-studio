"""SSML-lite markup for :func:`voice_studio.tts.speak`.

A small, safe subset of SSML (Speech Synthesis Markup Language) so
callers can steer delivery inside the text itself, without learning
the planner's API:

- ``<break time="500ms"/>`` or ``<break strength="strong"/>`` —
  insert a pause (``time`` in ``ms``/``s``; ``strength`` weak 0.25 s,
  medium 0.5 s, strong 1.0 s, x-strong 1.5 s; bare ``<break/>`` is
  medium).
- ``<emphasis level="strong|moderate|reduced">…</emphasis>`` —
  louder (and slightly higher) for strong, quieter for reduced.
- ``<prosody rate="slow|fast|x-slow|x-fast" pitch="+2st">…</prosody>``
  — tempo and pitch shift for the enclosed text. ``rate`` also
  accepts a percentage (``"120%"``); ``pitch`` accepts semitones
  (``"+2st"``, ``"-3st"``) or ``high``/``low``/``medium``.
- ``<say-as interpret-as="digits|characters">…</say-as>`` — spell
  digits one by one (``123`` → "one two three") or spell characters
  (``abc`` → "a b c"). ``cardinal`` is the default (plain spelling).
- ``<s>…</s>`` / ``<p>…</p>`` — sentence / paragraph: a sentence or
  paragraph pause follows the enclosed text.

Everything else is plain text: markup-free input parses to a single
neutral run, and :func:`voice_studio.tts.speak` with ``ssml=False``
never looks at tags at all. Unknown tags, mismatched or unclosed
tags, and bad attribute values raise ``ValueError`` — markup is
never silently dropped, so a typo cannot quietly change the read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from voice_studio.tts import MAX_TEXT_CHARS, normalize_text

# --- Run model -----------------------------------------------------------


@dataclass(frozen=True)
class SsmlRun:
    """One stretch of text with a single delivery.

    ``tempo`` divides segment durations (1.25 = 25% faster),
    ``pitch_factor`` multiplies the pitch contour, ``energy`` scales
    the segment loudness, and the ``break_*_s`` fields are silence
    inserted around the run.
    """

    text: str
    tempo: float = 1.0
    pitch_factor: float = 1.0
    energy: float = 1.0
    break_before_s: float = 0.0
    break_after_s: float = 0.0


@dataclass(frozen=True)
class _Modifiers:
    """The delivery modifiers in force at one point in the markup."""

    tempo: float = 1.0
    pitch_factor: float = 1.0
    energy: float = 1.0

    def combine(self, other: "_Modifiers") -> "_Modifiers":
        """Nest ``other`` inside this one: effects multiply."""
        return _Modifiers(
            tempo=self.tempo * other.tempo,
            pitch_factor=self.pitch_factor * other.pitch_factor,
            energy=self.energy * other.energy,
        )


# --- Attribute values ----------------------------------------------------

_BREAK_STRENGTHS = {
    "weak": 0.25,
    "medium": 0.5,
    "strong": 1.0,
    "x-strong": 1.5,
}

_RATES = {
    "x-slow": 0.6,
    "slow": 0.8,
    "medium": 1.0,
    "fast": 1.25,
    "x-fast": 1.5,
}

_EMPHASIS = {
    "strong": _Modifiers(tempo=1.0, pitch_factor=2.0 ** (1.0 / 12.0), energy=1.35),
    "moderate": _Modifiers(tempo=1.0, pitch_factor=2.0 ** (0.5 / 12.0), energy=1.15),
    "reduced": _Modifiers(tempo=1.0, pitch_factor=2.0 ** (-0.5 / 12.0), energy=0.8),
}

_TAG_RE = re.compile(r"<(/?)([a-z][a-z0-9-]*)([^>]*?)(/?)>")
_ATTR_RE = re.compile(r'([a-z][a-z0-9-]*)="([^"]*)"')
_SUPPORTED_TAGS = frozenset({"break", "emphasis", "prosody", "say-as", "s", "p"})
_CONTAINER_TAGS = frozenset({"emphasis", "prosody", "say-as", "s", "p"})


def _parse_attrs(raw: str, tag: str) -> dict[str, str]:
    """Parse ``key="value"`` attributes; reject anything malformed."""
    attrs: dict[str, str] = {}
    stripped = raw.strip()
    if not stripped:
        return attrs
    pos = 0
    for match in _ATTR_RE.finditer(stripped):
        if match.start() != pos and stripped[pos : match.start()].strip():
            raise ValueError(f"<{tag}> has a malformed attribute near {stripped[pos:]!r}")
        attrs[match.group(1)] = match.group(2)
        pos = match.end()
    if stripped[pos:].strip():
        raise ValueError(f"<{tag}> has a malformed attribute near {stripped[pos:]!r}")
    return attrs


def _break_seconds(attrs: dict[str, str]) -> float:
    """Resolve a <break> tag's pause length in seconds."""
    if "time" in attrs and "strength" in attrs:
        raise ValueError("<break> takes either time= or strength=, not both")
    if "time" in attrs:
        raw = attrs["time"].strip().lower()
        match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(ms|s)", raw)
        if match is None:
            raise ValueError(f"<break time={attrs['time']!r}> is not a time like '500ms' or '1.5s'")
        value = float(match.group(1))
        return value / 1000.0 if match.group(2) == "ms" else value
    if "strength" in attrs:
        strength = attrs["strength"].strip().lower()
        if strength not in _BREAK_STRENGTHS:
            raise ValueError(
                f"<break strength={attrs['strength']!r}> is unknown "
                f"(expected one of {', '.join(sorted(_BREAK_STRENGTHS))})"
            )
        return _BREAK_STRENGTHS[strength]
    return _BREAK_STRENGTHS["medium"]


def _rate_tempo(attrs: dict[str, str]) -> float:
    """Resolve a <prosody rate> to a tempo multiplier."""
    if "rate" not in attrs:
        return 1.0
    raw = attrs["rate"].strip().lower()
    if raw in _RATES:
        return _RATES[raw]
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*%", raw)
    if match is not None:
        return float(match.group(1)) / 100.0
    raise ValueError(
        f"<prosody rate={attrs['rate']!r}> is unknown "
        f"(expected one of {', '.join(sorted(_RATES))} or a percentage like '120%')"
    )


def _pitch_factor(attrs: dict[str, str]) -> float:
    """Resolve a <prosody pitch> to an F0 multiplier."""
    if "pitch" not in attrs:
        return 1.0
    raw = attrs["pitch"].strip().lower()
    if raw in ("high", "+2st"):
        return 2.0 ** (2.0 / 12.0)
    if raw in ("low", "-2st"):
        return 2.0 ** (-2.0 / 12.0)
    if raw == "medium":
        return 1.0
    match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*st", raw)
    if match is not None:
        return 2.0 ** (float(match.group(1)) / 12.0)
    raise ValueError(
        f"<prosody pitch={attrs['pitch']!r}> is unknown "
        "(expected '+2st', '-3st', 'high', 'low' or 'medium')"
    )


def _say_as_transform(text: str, attrs: dict[str, str]) -> str:
    """Rewrite text for a <say-as> interpretation."""
    mode = attrs.get("interpret-as", "cardinal").strip().lower()
    if mode == "cardinal":
        return text
    if mode == "digits":
        # "123" -> "1 2 3" so normalisation spells each digit out.
        return " ".join(text)
    if mode == "characters":
        return " ".join(text)
    raise ValueError(
        f"<say-as interpret-as={attrs.get('interpret-as')!r}> is unknown "
        "(expected 'cardinal', 'digits' or 'characters')"
    )


def _normalise_chunk(text: str) -> str:
    """Normalise one markup text chunk; ``""`` when nothing is speakable.

    A chunk that is only sentence punctuation (``.``, ``,`` …) keeps
    the punctuation: it still plans a pause, so ``</emphasis>,`` does
    not silently lose its comma pause.
    """
    try:
        return normalize_text(text)
    except ValueError:
        punctuation = re.sub(r"[^.,?!]", "", text)
        return punctuation if punctuation else ""


# --- Parser --------------------------------------------------------------


def parse_ssml(text: str) -> list[SsmlRun]:
    """Parse SSML-lite markup into a list of delivery runs.

    Plain text (no tags) yields a single neutral run. Raises
    ``ValueError`` for unknown, mismatched or unclosed tags, bad
    attribute values, over-long input, or text with nothing
    speakable in it.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"text is too long ({len(text)} chars, max {MAX_TEXT_CHARS})")

    runs: list[SsmlRun] = []
    # Stack of (tag, modifiers, say-as mode): the delivery in force.
    stack: list[tuple[str, _Modifiers, str | None]] = []
    pending_break_s = 0.0
    pos = 0

    def current_modifiers() -> _Modifiers:
        combined = _Modifiers()
        for _, modifiers, _ in stack:
            combined = combined.combine(modifiers)
        return combined

    def flush_text(chunk: str) -> None:
        nonlocal pending_break_s
        # A say-as ancestor rewrites the text before normalisation.
        for _, _, mode in stack:
            if mode is not None:
                chunk = _say_as_transform(chunk, {"interpret-as": mode})
        normalised = _normalise_chunk(chunk)
        if not normalised:
            return
        modifiers = current_modifiers()
        run = SsmlRun(
            text=normalised,
            tempo=modifiers.tempo,
            pitch_factor=modifiers.pitch_factor,
            energy=modifiers.energy,
            break_before_s=pending_break_s,
        )
        pending_break_s = 0.0
        runs.append(run)

    for match in _TAG_RE.finditer(text):
        flush_text(text[pos : match.start()])
        closing, tag, raw_attrs, self_closing = match.groups()
        if tag not in _SUPPORTED_TAGS:
            raise ValueError(f"unsupported SSML tag <{tag}>")
        attrs = _parse_attrs(raw_attrs, tag)
        if closing:
            if self_closing or not stack or stack[-1][0] != tag:
                raise ValueError(f"mismatched closing tag </{tag}>")
            popped = stack.pop()
            # <s> / <p> leave a pause after their content.
            if tag == "s":
                _add_break_after(runs, 0.35)
            elif tag == "p":
                _add_break_after(runs, 0.7)
            _ = popped
            pos = match.end()
            continue
        if tag == "break":
            if stack and stack[-1][0] == "break":
                raise ValueError("<break> cannot be nested")
            pending_break_s += _break_seconds(attrs)
            pos = match.end()
            continue
        if tag not in _CONTAINER_TAGS:
            raise ValueError(f"<{tag}> must be self-closing")
        if self_closing:
            raise ValueError(f"<{tag}> needs a closing tag (</{tag}>)")
        if tag == "emphasis":
            level = attrs.get("level", "moderate").strip().lower()
            if level not in _EMPHASIS:
                raise ValueError(
                    f"<emphasis level={attrs.get('level')!r}> is unknown "
                    f"(expected one of {', '.join(sorted(_EMPHASIS))})"
                )
            stack.append((tag, _EMPHASIS[level], None))
        elif tag == "prosody":
            stack.append(
                (tag, _Modifiers(tempo=_rate_tempo(attrs), pitch_factor=_pitch_factor(attrs)), None)
            )
        elif tag == "say-as":
            mode = attrs.get("interpret-as", "cardinal").strip().lower()
            if mode not in ("cardinal", "digits", "characters"):
                raise ValueError(
                    f"<say-as interpret-as={attrs.get('interpret-as')!r}> is unknown "
                    "(expected 'cardinal', 'digits' or 'characters')"
                )
            stack.append((tag, _Modifiers(), mode))
        else:  # "s" or "p": no delivery change, only the closing pause.
            stack.append((tag, _Modifiers(), None))
        pos = match.end()

    flush_text(text[pos:])
    if stack:
        raise ValueError(f"unclosed SSML tag <{stack[-1][0]}>")
    if not runs and pending_break_s == 0.0:
        raise ValueError("text has nothing speakable in it")
    if not runs:
        # Only breaks and no words: keep the pause as a lone run.
        runs.append(SsmlRun(text="", break_after_s=pending_break_s))
    return runs


def _add_break_after(runs: list[SsmlRun], seconds: float) -> None:
    """Add a trailing pause to the last run (or remember it if empty)."""
    if not runs:
        return
    last = runs[-1]
    runs[-1] = SsmlRun(
        text=last.text,
        tempo=last.tempo,
        pitch_factor=last.pitch_factor,
        energy=last.energy,
        break_before_s=last.break_before_s,
        break_after_s=last.break_after_s + seconds,
    )
