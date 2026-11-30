"""Speaking styles: emotional delivery presets for text-to-speech.

A style is a small, interpretable set of prosody knobs applied on top
of a cloned voice — it changes *how* the voice speaks, never *whose*
voice it is:

- ``pitch_shift_semitones`` moves the whole voice up or down.
- ``pitch_range`` exaggerates (``> 1``) or flattens (``< 1``) the
  sentence pitch contour — the declarative fall / question rise.
- ``tempo`` speeds the delivery up (``> 1``) or slows it down
  (``< 1``); segment durations are divided by it.
- ``energy`` scales the output peak level (a loudness cue).
- ``pause_scale`` stretches (``> 1``) or compresses (``< 1``) the
  comma and sentence pauses.

The presets are deliberately coarse: a few semitones and tens of
percent, so a style is audible in the measurements (mean F0, total
duration, peak level) without pushing the voice out of its identity
— the embedding similarity stays in the cloned-voice band.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StylePreset:
    """One named delivery style."""

    name: str
    pitch_shift_semitones: float
    pitch_range: float
    tempo: float
    energy: float
    pause_scale: float
    description: str


STYLES: dict[str, StylePreset] = {
    "neutral": StylePreset(
        name="neutral",
        pitch_shift_semitones=0.0,
        pitch_range=1.0,
        tempo=1.0,
        energy=1.0,
        pause_scale=1.0,
        description="The cloned voice as measured — no delivery change.",
    ),
    "happy": StylePreset(
        name="happy",
        pitch_shift_semitones=2.0,
        pitch_range=1.6,
        tempo=1.15,
        energy=1.1,
        pause_scale=0.8,
        description="Brighter, quicker and more animated than neutral.",
    ),
    "excited": StylePreset(
        name="excited",
        pitch_shift_semitones=3.0,
        pitch_range=2.0,
        tempo=1.3,
        energy=1.15,
        pause_scale=0.7,
        description="The brightest, fastest delivery — a big announcement.",
    ),
    "sad": StylePreset(
        name="sad",
        pitch_shift_semitones=-2.0,
        pitch_range=0.5,
        tempo=0.8,
        energy=0.7,
        pause_scale=1.6,
        description="Lower, slower and quieter, with long pauses.",
    ),
    "angry": StylePreset(
        name="angry",
        pitch_shift_semitones=1.0,
        pitch_range=1.8,
        tempo=1.25,
        energy=1.15,
        pause_scale=0.6,
        description="Sharp and forceful — fast, loud, clipped pauses.",
    ),
    "calm": StylePreset(
        name="calm",
        pitch_shift_semitones=-1.0,
        pitch_range=0.6,
        tempo=0.9,
        energy=0.8,
        pause_scale=1.3,
        description="Soft, slow and even — a bedtime-story delivery.",
    ),
}


def list_styles() -> list[str]:
    """Names of the built-in styles, in a stable order."""
    return list(STYLES)


def parse_style(value: StylePreset | str | None) -> StylePreset:
    """Resolve a style argument to a preset.

    Accepts a preset (passed through), a name (case-insensitive,
    surrounding whitespace ignored) or ``None`` (neutral). Raises
    ``ValueError`` for an unknown name and ``TypeError`` for anything
    else.
    """
    if value is None:
        return STYLES["neutral"]
    if isinstance(value, StylePreset):
        return value
    if isinstance(value, str):
        name = value.strip().lower()
        if name in STYLES:
            return STYLES[name]
        raise ValueError(
            f"unknown speaking style {value!r} (known: {', '.join(list_styles())})"
        )
    raise TypeError("style must be a StylePreset, a style name, or None")
