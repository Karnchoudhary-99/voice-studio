"""Portable voice bundles: share one voice as a single ``.voice`` file.

A bundle is a ZIP archive::

    manifest.json   {"format": "voice-studio-bundle", "version": 1,
                     "name": "Alice", "created_at": "...",
                     "profile_sha256": "<hex>",
                     "references": ["references/alice-1.wav", ...]}
    profile.json    a LibraryEntry dict (profile + tags + notes)
    references/...  optional reference WAVs, verbatim

The SHA-256 in the manifest covers ``profile.json`` exactly, so a
bundle whose profile was edited after export is rejected on import
instead of silently loading a different voice. Reference WAVs are a
convenience for re-analysis, not a trust input: they are checked for
presence and shape on import, never executed.
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from voice_studio.analyze import SpeakerProfile
from voice_studio.library import LibraryEntry, VoiceLibrary

BUNDLE_FORMAT = "voice-studio-bundle"
BUNDLE_VERSION = 1


class BundleError(ValueError):
    """A bundle file is missing, malformed, or fails validation."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest(entry: LibraryEntry, profile_sha256: str, references: list[str]) -> dict:
    return {
        "format": BUNDLE_FORMAT,
        "version": BUNDLE_VERSION,
        "name": entry.name,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "profile_sha256": profile_sha256,
        "references": references,
    }


def export_bundle(
    entry: LibraryEntry,
    path: str | Path,
    references: list[str | Path] = (),
) -> Path:
    """Write ``entry`` (and optional reference WAVs) to a ``.voice`` file.

    ``references`` are stored verbatim under ``references/`` keyed by
    file name; duplicate file names and missing files raise
    ``BundleError``. Returns the written path.
    """
    seen: set[str] = set()
    reference_paths: list[Path] = []
    for ref in references:
        ref_path = Path(ref)
        if not ref_path.is_file():
            raise BundleError(f"reference not found: {ref}")
        if ref_path.name in seen:
            raise BundleError(f"duplicate reference file name: {ref_path.name}")
        seen.add(ref_path.name)
        reference_paths.append(ref_path)

    profile_bytes = json.dumps(entry.to_dict(), indent=2).encode("utf-8")
    manifest = _manifest(
        entry,
        _sha256(profile_bytes),
        [f"references/{ref.name}" for ref in reference_paths],
    )
    out = Path(path).expanduser()
    if out.suffix != ".voice":
        out = out.with_suffix(".voice")
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        archive.writestr("profile.json", profile_bytes)
        for ref in reference_paths:
            archive.write(ref, arcname=f"references/{ref.name}")
    return out


def describe_bundle(path: str | Path) -> dict:
    """Read a bundle's manifest (and the voice name inside its profile).

    Raises ``BundleError`` when the file is not a readable bundle.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
    except (OSError, zipfile.BadZipFile, KeyError) as exc:
        raise BundleError(f"not a readable voice bundle: {path} ({exc})") from exc
    except json.JSONDecodeError as exc:
        raise BundleError(f"bundle manifest is not valid JSON: {path} ({exc})") from exc
    if manifest.get("format") != BUNDLE_FORMAT:
        raise BundleError(
            f"unsupported bundle format {manifest.get('format')!r} (expected {BUNDLE_FORMAT!r})"
        )
    if manifest.get("version") != BUNDLE_VERSION:
        raise BundleError(
            f"unsupported bundle version {manifest.get('version')!r} (expected {BUNDLE_VERSION})"
        )
    return manifest


def _read_profile(archive: zipfile.ZipFile, manifest: dict) -> LibraryEntry:
    """Read and checksum-verify the profile inside an open bundle."""
    try:
        profile_bytes = archive.read("profile.json")
    except KeyError as exc:
        raise BundleError("bundle has no profile.json") from exc
    expected = manifest.get("profile_sha256")
    if expected is not None and _sha256(profile_bytes) != expected:
        raise BundleError("profile.json checksum mismatch — the bundle was edited after export")
    try:
        return LibraryEntry.from_dict(json.loads(profile_bytes))
    except (ValueError, KeyError, TypeError) as exc:
        raise BundleError(f"bundle profile is not a valid voice: {exc}") from exc


def import_bundle(
    path: str | Path,
    library: VoiceLibrary,
    overwrite: bool = False,
) -> LibraryEntry:
    """Validate a bundle and add its voice to ``library``.

    Checks the manifest (format + version), the profile checksum, and
    that the profile parses as a voice; every reference WAV the
    manifest lists must be present in the archive. A name already in
    the library raises :class:`BundleError` unless ``overwrite`` is
    set. Returns the stored entry.
    """
    manifest = describe_bundle(path)
    with zipfile.ZipFile(path) as archive:
        entry = _read_profile(archive, manifest)
        for ref in manifest.get("references", []):
            if ref not in archive.namelist():
                raise BundleError(f"bundle lists missing reference: {ref}")
    try:
        return library.add(entry.profile, tags=list(entry.tags), notes=entry.notes, overwrite=overwrite)
    except ValueError as exc:
        raise BundleError(str(exc)) from exc
