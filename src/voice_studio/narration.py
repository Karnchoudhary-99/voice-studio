"""Long-form narration: render a multi-chapter document in library voices.

A narration document is plain text — a title, chapters, paragraphs,
and two directives::

    # Mars Log
    @voice alice
    @style calm

    ## Chapter One: Arrival
    The dome lights came on at dawn. Nobody had slept.

    The second paragraph of the chapter follows after a blank line.

    ## Chapter Two: The Storm
    @voice bob
    @style excited
    Dust rolled over the ridge like a red tide.

The optional ``# `` line at the top is the document title (it must
come before the first chapter). A line starting with ``## `` opens a
chapter (the rest of the line is its title). ``@voice`` and ``@style``
set the voice and speaking style (see :mod:`voice_studio.style`) for
a chapter: placed before a chapter heading they apply to the
following chapter, and placed just after a heading — before the
chapter's first paragraph — they apply to that chapter. One directive
at the top of the document therefore covers every chapter until
another directive appears. Other lines
starting with ``#`` are comments, and blank lines are ignored.
Inside a chapter, consecutive non-blank lines join into one paragraph
(so a long paragraph can wrap), and a blank line starts a new
paragraph.

Chapters are rendered one paragraph at a time with
:func:`voice_studio.tts.speak` and joined with a short silence gap
between paragraphs and a longer one between chapters, so a whole
audiobook chapter sounds continuous rather than stitched. Every
chapter and paragraph is measured against its own voice (pitch and
embedding similarity), and the word timings that fall out of the
segment plan are kept, so the result can be exported as an SRT
caption file alongside the audio.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from voice_studio.audio import TARGET_SAMPLE_RATE
from voice_studio.clone import VoiceModel, adapt_speaker_spec
from voice_studio.lexicon import Lexicon
from voice_studio.style import StylePreset
from voice_studio.synth import SPEAKER_A, SpeakerSpec
from voice_studio.tts import normalize_text, plan_segments

__all__ = [
    "NarrationChapter",
    "NarrationChapterResult",
    "NarrationDocument",
    "NarrationParagraphResult",
    "NarrationResult",
    "WordTiming",
    "parse_narration_document",
    "word_timings",
]

# @voice alice  — or  @style excited. Names follow the library's
# naming rules (letters, digits, spaces, dots, dashes, underscores);
# style names are single words.
_DIRECTIVE_RE = re.compile(r"^@(voice|style)\s+([A-Za-z0-9 _.\-]+)\s*$")


@dataclass(frozen=True)
class NarrationChapter:
    """One chapter of a narration document: title, voice, style, text."""

    title: str
    paragraphs: tuple[str, ...]
    voice: str | None = None
    style: str = "neutral"


@dataclass(frozen=True)
class NarrationDocument:
    """A parsed narration document: optional title plus its chapters."""

    title: str
    chapters: tuple[NarrationChapter, ...]


@dataclass(frozen=True)
class WordTiming:
    """When one spoken word starts and ends, in seconds."""

    word: str
    start_s: float
    end_s: float

    def to_dict(self) -> dict:
        return {
            "word": self.word,
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
        }


@dataclass
class NarrationParagraphResult:
    """Measurements for one rendered paragraph, with word timings."""

    text: str
    start_s: float
    duration_s: float
    n_words: int
    mean_f0: float
    similarity: float
    words: list[WordTiming] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "start_s": round(self.start_s, 3),
            "duration_s": round(self.duration_s, 3),
            "n_words": self.n_words,
            "mean_f0": round(self.mean_f0, 1),
            "similarity": round(self.similarity, 3),
            "words": [word.to_dict() for word in self.words],
        }


@dataclass
class NarrationChapterResult:
    """Measurements for one rendered chapter."""

    title: str
    voice: str
    style: str
    start_s: float
    duration_s: float
    n_words: int
    mean_f0: float
    target_f0: float
    similarity: float
    paragraphs: list[NarrationParagraphResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "voice": self.voice,
            "style": self.style,
            "start_s": round(self.start_s, 3),
            "duration_s": round(self.duration_s, 3),
            "n_words": self.n_words,
            "mean_f0": round(self.mean_f0, 1),
            "target_f0": round(self.target_f0, 1),
            "similarity": round(self.similarity, 3),
            "paragraphs": [para.to_dict() for para in self.paragraphs],
        }


@dataclass
class NarrationResult:
    """A rendered narration: joined audio plus a per-chapter report."""

    samples: np.ndarray
    sample_rate: int
    chapters: list[NarrationChapterResult] = field(default_factory=list)
    title: str = ""

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate

    @property
    def n_chapters(self) -> int:
        return len(self.chapters)

    @property
    def n_words(self) -> int:
        return sum(chapter.n_words for chapter in self.chapters)

    @property
    def mean_similarity(self) -> float:
        if not self.chapters:
            return 0.0
        weighted = sum(chapter.similarity * chapter.duration_s for chapter in self.chapters)
        total = sum(chapter.duration_s for chapter in self.chapters)
        return float(weighted / total) if total > 0 else 0.0

    def describe(self) -> str:
        parts = ", ".join(
            f"{chapter.title!r} ({chapter.voice}, {chapter.duration_s:.1f}s, "
            f"sim {chapter.similarity:.2f})"
            for chapter in self.chapters
        )
        return (
            f"Narration: {self.n_chapters} chapters, {self.n_words} words, "
            f"{self.duration_s:.1f}s, mean similarity {self.mean_similarity:.3f} "
            f"[{parts}]"
        )

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "duration_s": round(self.duration_s, 2),
            "n_chapters": self.n_chapters,
            "n_words": self.n_words,
            "mean_similarity": round(self.mean_similarity, 3),
            "chapters": [chapter.to_dict() for chapter in self.chapters],
        }


def parse_narration_document(text: str) -> NarrationDocument:
    """Parse narration document text into a :class:`NarrationDocument`.

    Raises ``ValueError`` for text before the first chapter heading,
    for a document title after the first chapter, for a heading with
    no title, for a malformed directive, or for a chapter with no
    paragraphs.
    """
    if not isinstance(text, str):
        raise TypeError("narration document must be a string")

    title = ""
    chapters: list[NarrationChapter] = []
    pending_voice: str | None = None
    pending_style = "neutral"
    current_title: str | None = None
    current_voice: str | None = None
    current_style = "neutral"
    current_paragraphs: list[str] = []
    current_lines: list[str] = []

    def flush_paragraph() -> None:
        nonlocal current_lines
        if current_lines:
            current_paragraphs.append(" ".join(current_lines))
            current_lines = []

    def flush_chapter() -> None:
        nonlocal current_title, current_paragraphs
        if current_title is None:
            return
        flush_paragraph()
        if not current_paragraphs:
            raise ValueError(f"chapter {current_title!r} has no paragraphs")
        chapters.append(
            NarrationChapter(
                title=current_title,
                paragraphs=tuple(current_paragraphs),
                voice=current_voice,
                style=current_style,
            )
        )
        current_title = None
        current_paragraphs = []

    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            flush_paragraph()
            continue
        # A heading marker with nothing after it ("## " or "# " on
        # its own line) is an empty heading, not a comment — the
        # stripped line alone cannot tell them apart.
        if raw.startswith("## ") and not raw[3:].strip():
            raise ValueError(f"line {lineno}: chapter heading has no title")
        if raw.startswith("# ") and not raw[2:].strip():
            raise ValueError(f"line {lineno}: document title has no text")
        if stripped.startswith("## "):
            chapter_title = stripped[3:].strip()
            flush_chapter()
            current_title = chapter_title
            current_voice = pending_voice
            current_style = pending_style
            continue
        if stripped.startswith("# "):
            if chapters or current_title is not None:
                raise ValueError(
                    f"line {lineno}: document title must come before the first chapter"
                )
            if title:
                raise ValueError(f"line {lineno}: document has two titles")
            title = stripped[2:].strip()
            continue
        if stripped.startswith("#"):
            # A comment line.
            continue
        if stripped.startswith("@"):
            match = _DIRECTIVE_RE.match(stripped)
            if not match:
                raise ValueError(f"line {lineno}: malformed directive {stripped!r}")
            kind, value = match.groups()
            if current_title is not None and not current_paragraphs and not current_lines:
                # A directive after a heading but before the chapter's
                # first paragraph belongs to this chapter, not the next.
                if kind == "voice":
                    current_voice = value.strip()
                else:
                    current_style = value.strip().lower()
            elif kind == "voice":
                pending_voice = value.strip()
            else:
                pending_style = value.strip().lower()
            continue
        if current_title is None:
            raise ValueError(f"line {lineno}: text before any chapter heading: {stripped!r}")
        current_lines.append(stripped)
    flush_chapter()
    if not chapters:
        raise ValueError("narration document has no chapters")
    return NarrationDocument(title=title, chapters=tuple(chapters))


# --- Word timings --------------------------------------------------------


def word_timings(
    text: str,
    model: VoiceModel,
    style: StylePreset | str | None = None,
    seed: int = 0,
    sample_rate: int = TARGET_SAMPLE_RATE,
    lexicon: Lexicon | None = None,
    base_spec: SpeakerSpec = SPEAKER_A,
) -> list[WordTiming]:
    """When each word of ``text`` starts and ends in the spoken audio.

    The timings come from the same segment plan :func:`voice_studio.tts.speak`
    renders, so they line up with the audio exactly — a word starts at
    its first letter segment and ends at its last, with the comma and
    sentence pauses counted as gaps between words, not part of them.
    A punctuation-only token (``...``) has no letters and gets no
    timing, but it still consumes its slot, so later words stay aligned.

    Timings are exact for the plain ``speak`` path. Audio effects are
    not applied here, so a narration rendered with effects would drift
    from these timings — narration does not apply effects.
    """
    normalised = normalize_text(text, lexicon=lexicon)
    adapted = adapt_speaker_spec(base_spec, model, seed=seed, sample_rate=sample_rate)
    segments = plan_segments(normalised, adapted, style=style, lexicon=lexicon)
    words = normalised.split()
    timings: list[WordTiming] = []
    index = 0
    start: float | None = None
    end = 0.0
    t = 0.0
    for segment in segments:
        if segment.kind == "pause":
            if segment.text == " " and index < len(words):
                # A space closes the current word (if it had letters).
                if start is not None:
                    timings.append(WordTiming(words[index], start, end))
                index += 1
                start = None
            t += segment.duration_s
            continue
        if start is None:
            start = t
        t += segment.duration_s
        end = t
    if start is not None and index < len(words):
        timings.append(WordTiming(words[index], start, end))
    return timings
