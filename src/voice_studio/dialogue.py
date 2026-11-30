"""Multi-speaker dialogue: render a scripted conversation in library voices.

A dialogue script is plain text — one turn per line, tagged with the
voice that speaks it::

    [alice] Hello, Bob. Did you see the launch?
    [bob:excited] I did! The whole dome was shaking.
    [alice] Then we should watch the replay tonight.

Lines starting with ``#`` are comments and blank lines are ignored.
A line without a tag continues the previous turn (so a long line can
wrap). The optional ``:style`` after the voice name speaks that turn
in a speaking style (see :mod:`voice_studio.style`); the default is
neutral.

Turns are rendered one at a time with :func:`voice_studio.tts.speak`
and joined with a short silence gap — or, when ``crossfade_ms`` is
set, overlapped with a linear crossfade instead of a gap, so a fast
back-and-forth sounds like one conversation rather than separate
clips. Every turn is measured against its own voice (pitch and
embedding similarity), so the report shows at a glance whether a
voice drifted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from voice_studio.audio import TARGET_SAMPLE_RATE
from voice_studio.clone import VoiceModel
from voice_studio.library import VoiceLibrary
from voice_studio.tts import speak

__all__ = [
    "DialogueLine",
    "DialogueLineResult",
    "DialogueResult",
    "parse_dialogue_script",
    "render_dialogue",
]

# [alice] text  — or  [alice:excited] text. Voice names may contain
# letters, digits, spaces, dots, dashes and underscores.
_TAG_RE = re.compile(r"^\[([A-Za-z0-9 _.\-]+)(?::\s*([A-Za-z]+))?\]\s*(.*)$")


@dataclass(frozen=True)
class DialogueLine:
    """One turn of a dialogue script: who speaks, and what they say."""

    voice: str
    text: str
    style: str = "neutral"


@dataclass
class DialogueLineResult:
    """Measurements for one rendered turn."""

    voice: str
    text: str
    style: str
    start_s: float
    duration_s: float
    n_words: int
    mean_f0: float
    target_f0: float
    similarity: float

    def to_dict(self) -> dict:
        return {
            "voice": self.voice,
            "text": self.text,
            "style": self.style,
            "start_s": round(self.start_s, 2),
            "duration_s": round(self.duration_s, 2),
            "n_words": self.n_words,
            "mean_f0": round(self.mean_f0, 1),
            "target_f0": round(self.target_f0, 1),
            "similarity": round(self.similarity, 3),
        }


@dataclass
class DialogueResult:
    """A rendered dialogue: joined audio plus a per-turn report."""

    samples: np.ndarray
    sample_rate: int
    lines: list[DialogueLineResult] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate

    @property
    def n_lines(self) -> int:
        return len(self.lines)

    @property
    def n_words(self) -> int:
        return sum(line.n_words for line in self.lines)

    @property
    def mean_similarity(self) -> float:
        if not self.lines:
            return 0.0
        return float(np.mean([line.similarity for line in self.lines]))

    def describe(self) -> str:
        turns = ", ".join(
            f"{line.voice} ({line.duration_s:.1f}s, sim {line.similarity:.2f})"
            for line in self.lines
        )
        return (
            f"Dialogue: {self.n_lines} turns, {self.n_words} words, "
            f"{self.duration_s:.1f}s, mean similarity {self.mean_similarity:.3f} "
            f"[{turns}]"
        )

    def to_dict(self) -> dict:
        return {
            "duration_s": round(self.duration_s, 2),
            "n_lines": self.n_lines,
            "n_words": self.n_words,
            "mean_similarity": round(self.mean_similarity, 3),
            "lines": [line.to_dict() for line in self.lines],
        }


def parse_dialogue_script(text: str) -> list[DialogueLine]:
    """Parse dialogue script text into :class:`DialogueLine` turns.

    Raises ``ValueError`` for text before any ``[voice]`` tag, for a
    malformed tag, or for a turn with no words.
    """
    if not isinstance(text, str):
        raise ValueError("dialogue script must be a string")
    lines: list[DialogueLine] = []
    pending: DialogueLine | None = None

    def flush() -> None:
        nonlocal pending
        if pending is not None:
            if not pending.text.strip():
                raise ValueError(f"turn for voice {pending.voice!r} has no words")
            lines.append(pending)
            pending = None

    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _TAG_RE.match(stripped)
        if match:
            flush()
            voice, style, spoken = match.groups()
            pending = DialogueLine(
                voice=voice.strip(),
                text=spoken.strip(),
                style=(style or "neutral").strip().lower(),
            )
        elif stripped.startswith("["):
            raise ValueError(f"line {lineno}: malformed voice tag {stripped!r}")
        elif pending is None:
            raise ValueError(
                f"line {lineno}: text before any [voice] tag: {stripped!r}"
            )
        else:
            # Continuation line: appends to the previous turn.
            pending = DialogueLine(
                voice=pending.voice,
                text=f"{pending.text} {stripped}".strip(),
                style=pending.style,
            )
    flush()
    if not lines:
        raise ValueError("dialogue script has no turns")
    return lines


def _crossfade_join(
    head: np.ndarray, tail: np.ndarray, crossfade_ms: float, sample_rate: int
) -> np.ndarray:
    """Overlap ``tail`` onto the end of ``head`` with a linear crossfade."""
    overlap = int(round(crossfade_ms / 1000.0 * sample_rate))
    overlap = max(0, min(overlap, len(head), len(tail)))
    if overlap == 0:
        return np.concatenate([head, tail])
    ramp = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
    blended = head[-overlap:] * (1.0 - ramp) + tail[:overlap] * ramp
    return np.concatenate([head[:-overlap], blended, tail[overlap:]])


def render_dialogue(
    lines: list[DialogueLine],
    library: VoiceLibrary,
    seed: int = 0,
    sample_rate: int = TARGET_SAMPLE_RATE,
    gap_s: float = 0.4,
    crossfade_ms: float = 0.0,
) -> DialogueResult:
    """Render dialogue turns into one joined WAV.

    Each turn is spoken in its library voice (``KeyError`` becomes a
    ``ValueError`` naming the available voices). ``gap_s`` seconds of
    silence sit between turns; when ``crossfade_ms`` is greater than
    zero the turns overlap by that much instead of leaving a gap, so a
    quick exchange sounds continuous. ``seed`` is offset per turn so
    repeated renders stay deterministic but turns do not share the
    exact same pitch wander.
    """
    if not lines:
        raise ValueError("dialogue needs at least one turn")
    if gap_s < 0:
        raise ValueError("gap_s must not be negative")
    if crossfade_ms < 0:
        raise ValueError("crossfade_ms must not be negative")

    joined: np.ndarray | None = None
    results: list[DialogueLineResult] = []
    for index, line in enumerate(lines):
        try:
            profile = library.get(line.voice).profile
        except KeyError as exc:
            available = ", ".join(library.names()) or "(library is empty)"
            raise ValueError(
                f"voice {line.voice!r} is not in the library "
                f"(available: {available})"
            ) from exc
        model = VoiceModel.from_profile(profile)
        try:
            spoken = speak(line.text, model, seed=seed + index, style=line.style)
        except ValueError as exc:
            raise ValueError(f"turn {index + 1} ({line.voice}): {exc}") from exc
        start_s = 0.0
        if joined is None:
            joined = spoken.samples
        elif crossfade_ms > 0:
            # The new turn starts where the overlap begins.
            overlap = int(round(crossfade_ms / 1000.0 * sample_rate))
            overlap = max(0, min(overlap, len(joined), len(spoken.samples)))
            start_s = (len(joined) - overlap) / sample_rate
            joined = _crossfade_join(joined, spoken.samples, crossfade_ms, sample_rate)
        else:
            gap = np.zeros(int(round(gap_s * sample_rate)), dtype=np.float32)
            start_s = (len(joined) + len(gap)) / sample_rate
            joined = np.concatenate([joined, gap, spoken.samples])
        results.append(
            DialogueLineResult(
                voice=line.voice,
                text=spoken.text,
                style=spoken.style,
                start_s=round(start_s, 3),
                duration_s=spoken.duration_s,
                n_words=spoken.n_words,
                mean_f0=spoken.mean_f0,
                target_f0=model.mean_f0,
                similarity=spoken.similarity,
            )
        )
    assert joined is not None
    return DialogueResult(samples=joined.astype(np.float32), sample_rate=sample_rate, lines=results)
