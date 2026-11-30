"""Audio effects for rendered speech: echo, reverb, fades, loudness.

Spoken output from :func:`voice_studio.tts.speak` is dry by design —
one clean harmonic stack per segment. These effects are the small
post-processing chain that makes a line sound finished: an echo for
a cavernous announcement, a touch of reverb for warmth, fades so a
clip does not start or end with a click, and loudness normalisation
so clips from different voices sit at the same level.

Everything is first-principles (numpy only, like the rest of the
studio). The reverb is a Schroeder design — four parallel feedback
comb filters feeding two series allpass filters — with the classic
Freeverb tunings scaled to the studio's 16 kHz sample rate. Effects
apply in the order given and the chain is capped at peak 0.99, so
no effect can push the output into clipping.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from voice_studio.audio import peak_normalize, rms_normalize

# Classic Freeverb comb delays (samples at 44.1 kHz), scaled to the
# studio rate; allpass delays likewise. The exact numbers are not
# sacred — what matters is that they are incommensurate, so the
# reflections do not line up into a flutter echo.
_COMB_DELAYS_44100 = (1116, 1188, 1277, 1356)
_ALLPASS_DELAYS_44100 = (556, 441)
_ALLPASS_GAIN = 0.5


@dataclass(frozen=True)
class EffectSpec:
    """One effect in a chain: a name plus its parameters."""

    name: str
    params: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.name not in EFFECT_NAMES:
            raise ValueError(
                f"unknown effect {self.name!r} (expected one of {', '.join(sorted(EFFECT_NAMES))})"
            )


def _comb_filter(samples: np.ndarray, delay: int, feedback: float) -> np.ndarray:
    """Feedback comb: y[n] = x[n] + feedback * y[n - delay]."""
    out = np.zeros_like(samples)
    for n in range(len(samples)):
        prev = out[n - delay] if n >= delay else 0.0
        out[n] = samples[n] + feedback * prev
    return out


def _allpass_filter(samples: np.ndarray, delay: int, gain: float) -> np.ndarray:
    """Allpass: y[n] = -gain * x[n] + x[n - delay] + gain * y[n - delay]."""
    out = np.zeros_like(samples)
    for n in range(len(samples)):
        delayed_in = samples[n - delay] if n >= delay else 0.0
        delayed_out = out[n - delay] if n >= delay else 0.0
        out[n] = -gain * samples[n] + delayed_in + gain * delayed_out
    return out


def apply_echo(
    samples: np.ndarray,
    sample_rate: int,
    delay_s: float = 0.25,
    decay: float = 0.45,
    repeats: int = 3,
) -> np.ndarray:
    """Add decaying repeats: each echo is ``decay`` times the last.

    The output grows by ``repeats`` delays of tail, so a 1 s clip
    with the defaults ends ~0.75 s later. Raises ``ValueError`` on
    a non-positive delay, a decay outside [0, 1) or repeats < 1.
    """
    if delay_s <= 0:
        raise ValueError("echo delay_s must be positive")
    if not 0 <= decay < 1:
        raise ValueError("echo decay must be in [0, 1)")
    if repeats < 1:
        raise ValueError("echo repeats must be at least 1")
    if int(repeats) != repeats:
        raise ValueError("echo repeats must be a whole number")
    repeats = int(repeats)
    delay = max(1, round(delay_s * sample_rate))
    tail = np.zeros(len(samples) + repeats * delay, dtype=np.float64)
    tail[: len(samples)] += samples.astype(np.float64)
    for repeat in range(1, repeats + 1):
        start = repeat * delay
        tail[start : start + len(samples)] += (decay**repeat) * samples.astype(np.float64)
    return peak_normalize(tail, peak=0.99).astype(np.float32)


def apply_reverb(
    samples: np.ndarray,
    sample_rate: int,
    mix: float = 0.3,
    room: float = 0.5,
) -> np.ndarray:
    """Schroeder reverb: parallel combs into series allpasses.

    ``mix`` is the wet share (0 = dry, 1 = fully wet) and ``room``
    scales the comb feedback (0.5 ≈ a medium room). Raises
    ``ValueError`` when either parameter is outside [0, 1].
    """
    if not 0 <= mix <= 1:
        raise ValueError("reverb mix must be in [0, 1]")
    if not 0 <= room <= 1:
        raise ValueError("reverb room must be in [0, 1]")
    scale = sample_rate / 44100.0
    dry = samples.astype(np.float64)
    # Four combs in parallel, summed; feedback grows with room size
    # but must stay below 1.0 or the tail grows instead of decaying
    # (0.84 is the classic Freeverb value, reached at room = 1).
    feedback = 0.5 + 0.34 * room
    wet = np.zeros_like(dry)
    for delay_44k in _COMB_DELAYS_44100:
        wet += _comb_filter(dry, max(1, round(delay_44k * scale)), feedback)
    wet /= len(_COMB_DELAYS_44100)
    for delay_44k in _ALLPASS_DELAYS_44100:
        wet = _allpass_filter(wet, max(1, round(delay_44k * scale)), _ALLPASS_GAIN)
    out = (1.0 - mix) * dry + mix * wet
    return peak_normalize(out, peak=0.99).astype(np.float32)


def apply_fade(
    samples: np.ndarray,
    sample_rate: int,
    fade_in_s: float = 0.1,
    fade_out_s: float = 0.2,
) -> np.ndarray:
    """Linear fades at both ends (a fade longer than the clip is
    clipped to the clip length). Raises ``ValueError`` on a negative
    fade length."""
    if fade_in_s < 0 or fade_out_s < 0:
        raise ValueError("fade lengths must be non-negative")
    out = samples.astype(np.float64, copy=True)
    n_in = min(len(out), round(fade_in_s * sample_rate))
    if n_in > 1:
        out[:n_in] *= np.linspace(0.0, 1.0, n_in)
    n_out = min(len(out), round(fade_out_s * sample_rate))
    if n_out > 1:
        out[-n_out:] *= np.linspace(1.0, 0.0, n_out)
    return out.astype(np.float32)


def apply_loudness(
    samples: np.ndarray,
    sample_rate: int,
    target_db: float = -18.0,
) -> np.ndarray:
    """Match loudness to ``target_db`` RMS (dBFS, -60 to 0).

    Reuses :func:`voice_studio.audio.rms_normalize`: the target RMS
    is ``10 ** (target_db / 20)``. Raises ``ValueError`` outside
    [-60, 0] dB.
    """
    if not -60 <= target_db <= 0:
        raise ValueError("loudness target_db must be in [-60, 0]")
    return rms_normalize(samples, target_rms=10.0 ** (target_db / 20.0))


def _check_params(name: str, params: dict, allowed: set[str]) -> dict:
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(f"effect {name!r} takes no parameter(s): {', '.join(unknown)}")
    for key, value in params.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError(f"effect {name!r} parameter {key!r} must be a number")
    return dict(params)


def _parse_float_params(raw: str) -> dict:
    """Parse the ``k=v,k=v`` tail of a CLI effect spec."""
    params: dict[str, float] = {}
    for part in raw.split(","):
        if "=" not in part:
            raise ValueError(f"effect parameter {part!r} must be k=v")
        key, value = part.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"effect parameter {part!r} has an empty name")
        try:
            params[key] = float(value)
        except ValueError as exc:
            raise ValueError(f"effect parameter {part!r} is not a number") from exc
    return params


def parse_effect_spec(spec: str) -> EffectSpec:
    """Parse one CLI effect spec: ``echo``, ``reverb:mix=0.4`` or
    ``fade:fade_in_s=0.05,fade_out_s=0.1``. Raises ``ValueError`` on
    an unknown effect, a bad parameter or a bad number."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("effect spec must be a non-empty string")
    name, _, tail = spec.strip().partition(":")
    name = name.strip().lower()
    if name not in EFFECT_NAMES:
        raise ValueError(
            f"unknown effect {name!r} (expected one of {', '.join(sorted(EFFECT_NAMES))})"
        )
    params = _parse_float_params(tail) if tail else {}
    return effect_from_dict({"name": name, "params": params})


def effect_from_dict(data: object) -> EffectSpec:
    """Build an :class:`EffectSpec` from an API/batch dict.

    Accepts ``{"name": "echo", "params": {...}}`` or a bare
    ``"echo"`` string; an :class:`EffectSpec` passes through
    unchanged. Raises ``ValueError``/``TypeError`` on bad
    shapes, unknown effects or unknown parameters.
    """
    if isinstance(data, EffectSpec):
        return data
    if isinstance(data, str):
        return parse_effect_spec(data)
    if not isinstance(data, dict):
        raise TypeError("effect must be an object or a name string")
    name = data.get("name")
    if not isinstance(name, str):
        raise TypeError("effect 'name' must be a string")
    params = data.get("params", {})
    if not isinstance(params, dict):
        raise TypeError("effect 'params' must be an object")
    if name not in EFFECT_NAMES:
        raise ValueError(
            f"unknown effect {name!r} (expected one of {', '.join(sorted(EFFECT_NAMES))})"
        )
    return EffectSpec(name=name, params=_check_params(name, params, _EFFECT_PARAMS[name]))


def parse_effects(specs: object) -> list[EffectSpec]:
    """Parse a list of effect specs (strings or dicts) into a chain."""
    if specs is None:
        return []
    if not isinstance(specs, list):
        raise TypeError("effects must be a list")
    return [effect_from_dict(spec) for spec in specs]


def apply_effect(spec: EffectSpec, samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply one parsed :class:`EffectSpec` to samples."""
    if spec.name == "echo":
        return apply_echo(samples, sample_rate, **spec.params)
    if spec.name == "reverb":
        return apply_reverb(samples, sample_rate, **spec.params)
    if spec.name == "fade":
        return apply_fade(samples, sample_rate, **spec.params)
    if spec.name == "loudness":
        return apply_loudness(samples, sample_rate, **spec.params)
    raise ValueError(f"unknown effect {spec.name!r}")


def apply_effects(
    samples: np.ndarray,
    sample_rate: int,
    effects: list[EffectSpec] | list[str] | list[dict] | None,
) -> np.ndarray:
    """Apply an effect chain in order (no-op for None/empty)."""
    if not effects:
        return samples
    parsed = parse_effects(list(effects))
    out = samples
    for spec in parsed:
        out = apply_effect(spec, out, sample_rate)
    return out


EFFECT_NAMES = frozenset({"echo", "reverb", "fade", "loudness"})

_EFFECT_PARAMS = {
    "echo": {"delay_s", "decay", "repeats"},
    "reverb": {"mix", "room"},
    "fade": {"fade_in_s", "fade_out_s"},
    "loudness": {"target_db"},
}
