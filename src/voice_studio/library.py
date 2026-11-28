"""Voice library: save, list, and manage cloned voices.

A library is a directory of one JSON file per voice. Each file holds
a ``SpeakerProfile`` (embedding + measurements, no raw audio) plus
library metadata — tags, a note, and when the voice was added — so a
library stays light, portable, and easy to back up or share.

Voices are addressed by name (case-insensitive, unique within a
library). The on-disk file name is a slug of the name, which keeps
the directory readable without constraining the display name.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from voice_studio.analyze import SpeakerProfile
from voice_studio.embedding import SpeakerEmbedding, cosine_similarity

PACK_FORMAT = "voice-studio-pack"
PACK_VERSION = 1


def default_library_dir() -> Path:
    """Default library location, honouring ``VOICE_STUDIO_LIBRARY``."""
    override = os.environ.get("VOICE_STUDIO_LIBRARY")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".voice-studio" / "library"


def slugify(name: str) -> str:
    """Turn a voice name into a safe file stem (``"Alicia Keys"`` -> ``"alicia-keys"``)."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    if not slug:
        raise ValueError(f"voice name {name!r} has no usable characters")
    return slug


@dataclass
class LibraryEntry:
    """One voice in the library: its profile plus library metadata."""

    profile: SpeakerProfile
    tags: list[str] = field(default_factory=list)
    notes: str = ""
    added_at: str = ""

    def __post_init__(self) -> None:
        if not self.added_at:
            self.added_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    @property
    def name(self) -> str:
        return self.profile.name

    def to_dict(self) -> dict:
        return {
            "profile": self.profile.to_dict(),
            "tags": list(self.tags),
            "notes": self.notes,
            "added_at": self.added_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> LibraryEntry:
        return cls(
            profile=SpeakerProfile.from_dict(data["profile"]),
            tags=list(data.get("tags", [])),
            notes=data.get("notes", ""),
            added_at=data.get("added_at", ""),
        )

    def save(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> LibraryEntry:
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


class VoiceLibrary:
    """A directory-backed collection of cloned voices."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.path.mkdir(parents=True, exist_ok=True)

    # --- internal helpers -------------------------------------------------

    def _file_for(self, name: str) -> Path:
        return self.path / f"{slugify(name)}.json"

    def _load_all(self) -> dict[str, LibraryEntry]:
        """All entries keyed by lower-cased name; skips unreadable files."""
        entries: dict[str, LibraryEntry] = {}
        for file in sorted(self.path.glob("*.json")):
            try:
                entry = LibraryEntry.load(file)
            except (OSError, ValueError, KeyError):
                continue
            entries[entry.name.lower()] = entry
        return entries

    # --- basic CRUD -------------------------------------------------------

    def add(
        self,
        profile: SpeakerProfile,
        tags: list[str] | None = None,
        notes: str = "",
        overwrite: bool = False,
    ) -> LibraryEntry:
        """Store ``profile`` as a new voice.

        Raises ``ValueError`` for an empty name or a name that already
        exists (case-insensitively, or whose slug collides) unless
        ``overwrite`` is set.
        """
        if not profile.name.strip():
            raise ValueError("voice name must not be empty")
        entries = self._load_all()
        key = profile.name.lower()
        if key in entries and not overwrite:
            raise ValueError(f"voice {profile.name!r} already exists in the library")
        target = self._file_for(profile.name)
        for existing in entries.values():
            if self._file_for(existing.name) == target and existing.name.lower() != key:
                raise ValueError(
                    f"voice {profile.name!r} collides on disk with {existing.name!r}"
                )
        entry = LibraryEntry(profile=profile, tags=list(tags or []), notes=notes)
        if overwrite and key in entries:
            entry.added_at = entries[key].added_at
        entry.save(target)
        return entry

    def get(self, name: str) -> LibraryEntry:
        """Return the voice ``name`` (case-insensitive), or raise ``KeyError``."""
        entries = self._load_all()
        try:
            return entries[name.lower()]
        except KeyError:
            raise KeyError(f"no voice named {name!r} in the library") from None

    def remove(self, name: str) -> None:
        """Delete the voice ``name`` (case-insensitive), or raise ``KeyError``."""
        entry = self.get(name)
        self._file_for(entry.name).unlink(missing_ok=True)

    def list_voices(self) -> list[LibraryEntry]:
        """All voices, sorted by name (case-insensitive)."""
        return sorted(self._load_all().values(), key=lambda entry: entry.name.lower())

    def names(self) -> list[str]:
        return [entry.name for entry in self.list_voices()]

    def __len__(self) -> int:
        return len(self._load_all())

    def __contains__(self, name: str) -> bool:
        return name.lower() in self._load_all()

    # --- search and similarity --------------------------------------------

    def search(self, query: str) -> list[LibraryEntry]:
        """Voices whose name or any tag contains ``query`` (case-insensitive)."""
        needle = query.lower()
        return [
            entry
            for entry in self.list_voices()
            if needle in entry.name.lower()
            or any(needle in tag.lower() for tag in entry.tags)
        ]

    def find_similar(
        self, profile: SpeakerProfile, top_n: int = 3
    ) -> list[tuple[str, float]]:
        """The ``top_n`` library voices closest to ``profile``'s embedding.

        Returns ``(name, similarity)`` pairs, highest similarity first.
        The profile's own voice (same name) is excluded, so the result
        answers "which other voices sound like this one?".
        """
        scored = [
            (entry.name, cosine_similarity(profile.embedding, entry.profile.embedding))
            for entry in self.list_voices()
            if entry.name.lower() != profile.name.lower()
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: max(0, top_n)]


def describe_entry(entry: LibraryEntry) -> str:
    """One-line human-readable summary of a library voice."""
    tags = f" [{', '.join(entry.tags)}]" if entry.tags else ""
    return (
        f"{entry.name}: {entry.profile.mean_f0:.0f} Hz, "
        f"{entry.profile.duration_s:.1f}s reference, added {entry.added_at[:10]}{tags}"
    )
