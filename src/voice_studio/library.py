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
from datetime import UTC, datetime
from pathlib import Path

from voice_studio.analyze import SpeakerProfile
from voice_studio.embedding import cosine_similarity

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
            self.added_at = datetime.now(UTC).isoformat(timespec="seconds")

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
                raise ValueError(f"voice {profile.name!r} collides on disk with {existing.name!r}")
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

    # --- management ---------------------------------------------------------

    def rename(self, old_name: str, new_name: str) -> LibraryEntry:
        """Rename a voice, moving its file; the display name changes too.

        Raises ``KeyError`` for a missing voice and ``ValueError`` for
        an empty or already-taken new name (case-insensitive).
        """
        entry = self.get(old_name)
        if not new_name.strip():
            raise ValueError("new voice name must not be empty")
        if new_name.lower() in self._load_all() and new_name.lower() != old_name.lower():
            raise ValueError(f"voice {new_name!r} already exists in the library")
        old_file = self._file_for(entry.name)
        entry.profile.name = new_name
        new_file = self._file_for(new_name)
        if new_file != old_file and new_file.exists():
            raise ValueError(f"voice {new_name!r} collides on disk with another voice")
        entry.save(new_file)
        if new_file != old_file:
            old_file.unlink(missing_ok=True)
        return entry

    def tag(self, name: str, *tags: str) -> LibraryEntry:
        """Add tags to a voice (duplicates and blanks ignored)."""
        entry = self.get(name)
        for tag in tags:
            cleaned = tag.strip()
            if cleaned and cleaned not in entry.tags:
                entry.tags.append(cleaned)
        entry.save(self._file_for(entry.name))
        return entry

    def untag(self, name: str, *tags: str) -> LibraryEntry:
        """Remove tags from a voice (missing tags ignored)."""
        entry = self.get(name)
        entry.tags = [tag for tag in entry.tags if tag not in {t.strip() for t in tags}]
        entry.save(self._file_for(entry.name))
        return entry

    def list_voices(self) -> list[LibraryEntry]:
        """All voices, sorted by name (case-insensitive)."""
        return sorted(self._load_all().values(), key=lambda entry: entry.name.lower())

    def names(self) -> list[str]:
        return [entry.name for entry in self.list_voices()]

    def __len__(self) -> int:
        return len(self._load_all())

    def __contains__(self, name: str) -> bool:
        return name.lower() in self._load_all()

    # --- duplicates and statistics ------------------------------------------

    def find_duplicates(self, threshold: float = 0.95) -> list[tuple[str, str, float]]:
        """Pairs of voices whose embeddings are suspiciously alike.

        Returns ``(name_a, name_b, similarity)`` triples, highest
        similarity first. A similarity above the threshold usually
        means the same speaker was added twice under different names.
        """
        voices = self.list_voices()
        pairs: list[tuple[str, str, float]] = []
        for i, first in enumerate(voices):
            for second in voices[i + 1 :]:
                similarity = cosine_similarity(first.profile.embedding, second.profile.embedding)
                if similarity >= threshold:
                    pairs.append((first.name, second.name, similarity))
        pairs.sort(key=lambda item: item[2], reverse=True)
        return pairs

    def stats(self) -> dict:
        """Summary numbers for the library: counts, pitch, tags."""
        voices = self.list_voices()
        tag_counts: dict[str, int] = {}
        for entry in voices:
            for tag in entry.tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
        pitches = [entry.profile.mean_f0 for entry in voices]
        return {
            "count": len(voices),
            "mean_f0_min": min(pitches) if pitches else None,
            "mean_f0_max": max(pitches) if pitches else None,
            "mean_f0_avg": (sum(pitches) / len(pitches)) if pitches else None,
            "total_reference_s": round(sum(entry.profile.duration_s for entry in voices), 1),
            "tags": dict(sorted(tag_counts.items())),
        }

    def describe_stats(self) -> str:
        """One-paragraph human-readable summary of :meth:`stats`."""
        data = self.stats()
        if data["count"] == 0:
            return "Library is empty."
        lines = [
            (
                f"{data['count']} voice(s), {data['total_reference_s']}s of reference audio, "
                f"pitch {data['mean_f0_min']:.0f}–{data['mean_f0_max']:.0f} Hz "
                f"(avg {data['mean_f0_avg']:.0f} Hz)."
            )
        ]
        if data["tags"]:
            lines.append(
                "Tags: "
                + ", ".join(f"{tag} ({count})" for tag, count in data["tags"].items())
                + "."
            )
        return " ".join(lines)

    def search(self, query: str) -> list[LibraryEntry]:
        """Voices whose name or any tag contains ``query`` (case-insensitive)."""
        needle = query.lower()
        return [
            entry
            for entry in self.list_voices()
            if needle in entry.name.lower() or any(needle in tag.lower() for tag in entry.tags)
        ]

    def find_similar(self, profile: SpeakerProfile, top_n: int = 3) -> list[tuple[str, float]]:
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

    # --- batch operations ---------------------------------------------------

    def import_dir(self, directory: str | Path, overwrite: bool = False) -> dict[str, list[str]]:
        """Import every ``*.json`` profile/entry file in ``directory``.

        Returns ``{"imported": [...names], "skipped": [...filenames]}``:
        files that are not voice JSON are skipped, not fatal. A name
        clash skips that single file without stopping the rest.
        """
        imported: list[str] = []
        skipped: list[str] = []
        for file in sorted(Path(directory).glob("*.json")):
            try:
                entry = self.import_voice(file, overwrite=overwrite)
            except (OSError, ValueError, KeyError):
                skipped.append(file.name)
                continue
            imported.append(entry.name)
        return {"imported": imported, "skipped": skipped}

    def prune_duplicates(self, threshold: float = 0.95, keep: str = "first") -> list[str]:
        """Remove near-duplicate voices, keeping one of each pair.

        ``keep="first"`` keeps the alphabetically-first name of each
        duplicate pair; ``keep="newest"`` keeps the most recently
        added. Returns the removed names.
        """
        if keep not in ("first", "newest"):
            raise ValueError(f"keep must be 'first' or 'newest', got {keep!r}")
        removed: list[str] = []
        for first, second, _ in self.find_duplicates(threshold=threshold):
            if first in removed or second in removed:
                continue
            if keep == "first":
                victim = second
            else:
                first_entry = self.get(first)
                second_entry = self.get(second)
                victim = first if second_entry.added_at >= first_entry.added_at else second
            self.remove(victim)
            removed.append(victim)
        return removed

    # --- report ---------------------------------------------------------------

    def report(self) -> str:
        """A Markdown report of the whole library.

        One table row per voice (name, pitch, reference length, tags,
        added date), the summary statistics, and any near-duplicate
        pairs worth a look.
        """
        lines = ["# Voice Library Report", ""]
        lines.append(self.describe_stats())
        lines.append("")
        voices = self.list_voices()
        if voices:
            lines.append("| Voice | Pitch (Hz) | Reference (s) | Tags | Added |")
            lines.append("| --- | ---: | ---: | --- | --- |")
            for entry in voices:
                tags = ", ".join(entry.tags) if entry.tags else "—"
                lines.append(
                    f"| {entry.name} | {entry.profile.mean_f0:.0f} | "
                    f"{entry.profile.duration_s:.1f} | {tags} | {entry.added_at[:10]} |"
                )
            lines.append("")
        duplicates = self.find_duplicates()
        if duplicates:
            lines.append("## Possible duplicates")
            lines.append("")
            for first, second, similarity in duplicates:
                lines.append(f"- {first} ~ {second} (similarity {similarity:.3f})")
            lines.append("")
        return "\n".join(lines)

    # --- export / import ----------------------------------------------------

    def export(self, name: str, path: str | Path) -> Path:
        """Write one voice's entry JSON to ``path``; returns the path."""
        entry = self.get(name)
        target = Path(path)
        entry.save(target)
        return target

    def import_voice(self, path: str | Path, overwrite: bool = False) -> LibraryEntry:
        """Import a voice from a JSON file.

        Accepts both a library entry file (``{"profile": ...}``) and a
        plain speaker profile (``analyze --save`` output); the latter
        is stored with no tags or notes.
        """
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        if "profile" in data:
            entry = LibraryEntry.from_dict(data)
        else:
            entry = LibraryEntry(profile=SpeakerProfile.from_dict(data))
        return self.add(entry.profile, tags=entry.tags, notes=entry.notes, overwrite=overwrite)

    def export_pack(self, path: str | Path) -> Path:
        """Write the whole library as one portable pack file."""
        pack = {
            "format": PACK_FORMAT,
            "version": PACK_VERSION,
            "voices": [entry.to_dict() for entry in self.list_voices()],
        }
        target = Path(path)
        with open(target, "w", encoding="utf-8") as handle:
            json.dump(pack, handle, indent=2)
        return target

    def backup(self, directory: str | Path | None = None) -> Path:
        """Write a timestamped pack into ``directory`` (default: the library's parent).

        The file is named ``voice-library-YYYYMMDD-HHMMSS.json``, so
        repeated backups never overwrite each other.
        """
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        target_dir = Path(directory) if directory else self.path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        return self.export_pack(target_dir / f"voice-library-{stamp}.json")

    def import_pack(self, path: str | Path, overwrite: bool = False) -> list[str]:
        """Import every voice in a pack file; returns the imported names.

        Raises ``ValueError`` for files that are not voice-studio packs.
        A duplicate name aborts the import before anything is written
        unless ``overwrite`` is set.
        """
        with open(path, encoding="utf-8") as handle:
            pack = json.load(handle)
        if pack.get("format") != PACK_FORMAT or pack.get("version") != PACK_VERSION:
            raise ValueError(f"{path!r} is not a voice-studio pack (format v{PACK_VERSION})")
        entries = [LibraryEntry.from_dict(item) for item in pack.get("voices", [])]
        if not overwrite:
            existing = {name.lower() for name in self.names()}
            clashes = [entry.name for entry in entries if entry.name.lower() in existing]
            if clashes:
                raise ValueError(
                    f"pack voices already in library: {', '.join(clashes)} "
                    "(re-run with overwrite to replace them)"
                )
        return [
            self.add(entry.profile, tags=entry.tags, notes=entry.notes, overwrite=overwrite).name
            for entry in entries
        ]


def describe_entry(entry: LibraryEntry) -> str:
    """One-line human-readable summary of a library voice."""
    tags = f" [{', '.join(entry.tags)}]" if entry.tags else ""
    return (
        f"{entry.name}: {entry.profile.mean_f0:.0f} Hz, "
        f"{entry.profile.duration_s:.1f}s reference, added {entry.added_at[:10]}{tags}"
    )
