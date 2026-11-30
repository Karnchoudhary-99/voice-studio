"""Custom pronunciation lexicon: teach the studio how to say words.

A cloned voice can only pronounce what the letter-by-letter planner
can spell, so names, acronyms and loanwords often come out wrong:
"NASA" is spoken as "nasa" (fine), but "Muse" becomes "muse", "SQL"
becomes "s q l" spelled out letter by letter, and "GIF" is a coin
toss. A lexicon maps a word or phrase to the spelling it should be
spoken as — ``"SQL" -> "sequel"``, ``"Muse" -> "myooz"`` — and the
planner substitutes it before normalising the text.

Entries are case-insensitive and matched on word boundaries, so
"SQL" inside "MySQL" is left alone. Multi-word phrases win over
single words: ``"New York" -> "new yawk"`` beats a ``"York"``
entry. A lexicon is a plain JSON file (``{"version": 1, "entries":
{...}}``) so users can edit it by hand, share it, and version it
with a project.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

LEXICON_FORMAT_VERSION = 1

# A key is one or more words of letters (apostrophes allowed inside a
# word, e.g. "o'clock"); a replacement must normalise to speakable
# letters, spaces and sentence punctuation.
_KEY_RE = re.compile(r"^[a-z]+(?:'[a-z]+)?(?: [a-z]+(?:'[a-z]+)?)*$")
_REPLACEMENT_RE = re.compile(r"^[a-z][a-z .,?!']*$")


def default_lexicon_path() -> Path:
    """Default lexicon location, honouring ``VOICE_STUDIO_LEXICON``."""
    override = os.environ.get("VOICE_STUDIO_LEXICON")
    if override:
        return Path(override)
    return Path.home() / ".voice-studio" / "lexicon.json"


def _validate_key(key: str) -> str:
    if not isinstance(key, str) or not key.strip():
        raise ValueError("lexicon key must be a non-empty string")
    normalised = re.sub(r"\s+", " ", key.strip().lower())
    if not _KEY_RE.match(normalised):
        raise ValueError(
            f"lexicon key {key!r} must be one or more words of letters "
            "(apostrophes allowed inside a word)"
        )
    return normalised


def _validate_replacement(replacement: str) -> str:
    if not isinstance(replacement, str) or not replacement.strip():
        raise ValueError("lexicon replacement must be a non-empty string")
    normalised = re.sub(r"\s+", " ", replacement.strip().lower())
    if not _REPLACEMENT_RE.match(normalised) or not re.search(r"[a-z]", normalised):
        raise ValueError(
            f"lexicon replacement {replacement!r} must be speakable text "
            "(letters, spaces and .,?!)"
        )
    return normalised


@dataclass
class Lexicon:
    """A word/phrase -> spoken-spelling map."""

    entries: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.entries = {
            _validate_key(key): _validate_replacement(value)
            for key, value in self.entries.items()
        }

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, key: str) -> bool:
        return _validate_key(key) in self.entries

    def add(self, key: str, replacement: str) -> None:
        """Add or replace one entry (both sides validated)."""
        self.entries[_validate_key(key)] = _validate_replacement(replacement)

    def remove(self, key: str) -> bool:
        """Remove one entry; returns False when it was not present."""
        return self.entries.pop(_validate_key(key), None) is not None

    def lookup(self, key: str) -> str | None:
        """The spoken spelling for ``key``, or None when absent."""
        return self.entries.get(_validate_key(key))

    def to_dict(self) -> dict:
        """Serialise to the on-disk JSON shape."""
        return {"version": LEXICON_FORMAT_VERSION, "entries": dict(self.entries)}

    @classmethod
    def from_dict(cls, data: object) -> "Lexicon":
        """Parse the on-disk JSON shape (raises ValueError on bad data)."""
        if not isinstance(data, dict):
            raise ValueError("lexicon must be a JSON object")
        version = data.get("version", LEXICON_FORMAT_VERSION)
        if version != LEXICON_FORMAT_VERSION:
            raise ValueError(
                f"unsupported lexicon version {version!r} "
                f"(expected {LEXICON_FORMAT_VERSION})"
            )
        entries = data.get("entries")
        if not isinstance(entries, dict):
            raise ValueError("lexicon 'entries' must be an object")
        return cls(entries=entries)


def load_lexicon(path: str | Path) -> Lexicon:
    """Load a lexicon from a JSON file."""
    with open(path, encoding="utf-8") as handle:
        return Lexicon.from_dict(json.load(handle))


def save_lexicon(lexicon: Lexicon, path: str | Path) -> None:
    """Save a lexicon to a JSON file (creating parent dirs)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(lexicon.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")


def apply_lexicon(text: str, lexicon: Lexicon | None) -> str:
    """Substitute lexicon entries into ``text`` (before normalisation).

    Case-insensitive, word-boundary matched, longest phrases first,
    so "New York" wins over "York" and "SQL" never fires inside
    "MySQL". Returns ``text`` unchanged for an empty/None lexicon.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if lexicon is None or not lexicon.entries:
        return text
    # Longest first: the regex alternation tries phrases before the
    # single words they contain, and the \b guards stop partial-word
    # matches ("SQL" must not fire inside "MySQL").
    keys = sorted(lexicon.entries, key=len, reverse=True)
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(key) for key in keys) + r")\b",
        re.IGNORECASE,
    )
    return pattern.sub(lambda m: lexicon.entries[m.group(1).lower()], text)
