"""WAV loading, resampling, and basic signal conditioning.

Everything here uses the standard library plus numpy, so reference
analysis works with no extra audio dependencies. Only uncompressed
PCM WAV files are supported — the format a reference recording is
most likely to arrive in.
"""

from __future__ import annotations

import io
import wave

import numpy as np

TARGET_SAMPLE_RATE = 16000


class AudioError(ValueError):
    """Raised when an audio file cannot be read or used."""


def _encode_pcm16(samples: np.ndarray) -> bytes:
    """Float samples in [-1, 1] as 16-bit PCM mono bytes."""
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def write_wav(path: str, samples: np.ndarray, sample_rate: int) -> None:
    """Write float samples in [-1, 1] as 16-bit PCM mono WAV."""
    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(_encode_pcm16(samples))


def write_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode float samples in [-1, 1] as a 16-bit PCM mono WAV in memory."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(_encode_pcm16(samples))
    return buffer.getvalue()


def _decode_wav(wav: wave.Wave_read) -> tuple[np.ndarray, int]:
    """Decode an open WAV reader as float32 samples in [-1, 1]."""
    n_channels = wav.getnchannels()
    sample_width = wav.getsampwidth()
    sample_rate = wav.getframerate()
    raw = wav.readframes(wav.getnframes())

    if sample_width == 1:
        # 8-bit PCM is unsigned, centred on 128.
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        samples = (data - 128.0) / 128.0
    elif sample_width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32)
        samples = data / 32768.0
    elif sample_width == 3:
        # 24-bit PCM: little-endian, sign-extend by hand.
        raw_bytes = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        ints = (
            raw_bytes[:, 0].astype(np.int32)
            | (raw_bytes[:, 1].astype(np.int32) << 8)
            | (raw_bytes[:, 2].astype(np.int32) << 16)
        )
        ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)
        samples = ints.astype(np.float32) / 8388608.0
    elif sample_width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32)
        samples = data / 2147483648.0
    else:
        raise AudioError(f"unsupported sample width {sample_width} bytes")

    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    return np.ascontiguousarray(samples, dtype=np.float32), sample_rate


def load_wav(path: str) -> tuple[np.ndarray, int]:
    """Load a PCM WAV file as float32 samples in [-1, 1].

    Multi-channel audio is downmixed to mono by averaging channels.
    Returns ``(samples, sample_rate)``.
    """
    try:
        with wave.open(path, "rb") as wav:
            return _decode_wav(wav)
    except (wave.Error, OSError, EOFError) as exc:
        raise AudioError(f"cannot read WAV file {path!r}: {exc}") from exc


def load_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """Load WAV bytes (as ``write_wav_bytes`` produces) as float samples.

    Raises ``AudioError`` for anything that is not a readable PCM WAV.
    """
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            return _decode_wav(wav)
    except (wave.Error, EOFError) as exc:
        raise AudioError(f"cannot read WAV data: {exc}") from exc
    except AudioError:
        raise


def resample(samples: np.ndarray, sample_rate: int, target_rate: int) -> np.ndarray:
    """Resample by linear interpolation (identity when rates match)."""
    if sample_rate == target_rate:
        return samples.astype(np.float32, copy=True)
    if len(samples) == 0:
        return samples.astype(np.float32, copy=True)
    duration = len(samples) / sample_rate
    n_target = max(1, round(duration * target_rate))
    old_positions = np.arange(len(samples), dtype=np.float64)
    new_positions = np.linspace(0, len(samples) - 1, n_target)
    return np.interp(new_positions, old_positions, samples).astype(np.float32)


def peak_normalize(samples: np.ndarray, peak: float = 0.9) -> np.ndarray:
    """Scale so the largest absolute sample equals ``peak`` (no-op on silence)."""
    max_amp = float(np.max(np.abs(samples))) if len(samples) else 0.0
    if max_amp == 0.0:
        return samples.astype(np.float32, copy=True)
    return (samples * (peak / max_amp)).astype(np.float32)


def rms_normalize(samples: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
    """Scale so the RMS loudness equals ``target_rms`` (no-op on silence).

    Unlike :func:`peak_normalize`, this matches *loudness* across clips,
    so a quiet reference and a loud one contribute equally to an
    averaged profile. A peak cap of 0.95 keeps a very quiet clip from
    clipping when it is amplified up to the target.
    """
    if len(samples) == 0:
        return samples.astype(np.float32, copy=True)
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    if rms == 0.0:
        return samples.astype(np.float32, copy=True)
    scaled = samples.astype(np.float64) * (target_rms / rms)
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.95:
        scaled *= 0.95 / peak
    return scaled.astype(np.float32)


def _stft(samples: np.ndarray, n_fft: int = 512, hop: int = 128) -> np.ndarray:
    """Short-time Fourier transform (Hann window, complex frames)."""
    window = np.hanning(n_fft).astype(np.float64)
    n_frames = 1 + max(0, len(samples) - n_fft) // hop
    padded = np.concatenate(
        [samples, np.zeros(max(0, n_frames * hop + n_fft - len(samples)), dtype=np.float64)]
    )
    indices = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = padded[indices] * window
    return np.fft.rfft(frames, n=n_fft, axis=1)


def _istft(frames: np.ndarray, n_fft: int = 512, hop: int = 128, length: int = 0) -> np.ndarray:
    """Inverse STFT by overlap-add with squared-window normalisation."""
    window = np.hanning(n_fft).astype(np.float64)
    n_frames = len(frames)
    out_len = (n_frames - 1) * hop + n_fft
    signal = np.zeros(out_len, dtype=np.float64)
    envelope = np.zeros(out_len, dtype=np.float64)
    time_frames = np.fft.irfft(frames, n=n_fft, axis=1) * window
    for i, frame in enumerate(time_frames):
        start = i * hop
        signal[start : start + n_fft] += frame
        envelope[start : start + n_fft] += window**2
    nonzero = envelope > 1e-8
    signal[nonzero] /= envelope[nonzero]
    if length and len(signal) < length:
        signal = np.concatenate([signal, np.zeros(length - len(signal))])
    return signal[:length] if length else signal


def spectral_gate_denoise(
    samples: np.ndarray,
    sample_rate: int,
    over_subtraction: float = 1.0,
    floor: float = 0.5,
) -> np.ndarray:
    """Reduce steady background noise by spectral gating.

    The noise spectrum is estimated from the quietest decile of
    frames (pauses and room tone), as a per-bin median — robust if
    a weak speech frame slips in. Each bin is then suppressed by
    ``over_subtraction`` times the noise magnitude, down to a
    ``floor`` fraction of its original magnitude, so speech is kept
    and the noise floor drops.

    The defaults are deliberately gentle (subtract once, keep at
    least half of every bin): the speaker embedding is already
    fairly noise-robust, and aggressive subtraction distorts the
    spectral shape the embedding reads — measured on synthetic
    voices, over-subtraction 2.0 with a 0.1 floor *lowered*
    clean-vs-noisy similarity from 0.88 to 0.77, while 1.0/0.5
    roughly halves steady noise and *raised* it to 0.94.

    Recordings with no genuinely quiet passage (the quietest
    decile is within 4 dB of the median frame) are returned
    unchanged — with nothing to estimate the noise from, gating
    would eat the signal itself. The signal is reflect-padded
    before the transform so the Hann window's zero endpoints do
    not blow up the first and last frames on reconstruction.
    """
    if len(samples) < 512:
        return samples.astype(np.float32, copy=True)
    n_fft = 512
    padded = np.pad(samples.astype(np.float64), n_fft, mode="reflect")
    frames = _stft(padded, n_fft=n_fft)
    magnitudes = np.abs(frames)
    energies = np.mean(magnitudes**2, axis=1)
    if float(np.max(energies)) == 0.0:
        return samples.astype(np.float32, copy=True)
    n_noise = max(3, len(frames) // 10)
    quiet_idx = np.argsort(energies)[:n_noise]
    quiet_energy = float(np.mean(energies[quiet_idx]))
    if quiet_energy > 0.4 * float(np.median(energies)):
        return samples.astype(np.float32, copy=True)
    # Median across quiet frames: robust if a weak speech frame slips in.
    noise = np.median(magnitudes[quiet_idx], axis=0)
    gain = np.maximum(magnitudes - over_subtraction * noise, floor * magnitudes)
    gain = np.divide(gain, magnitudes, out=np.ones_like(magnitudes), where=magnitudes > 0)
    cleaned = _istft(frames * gain, n_fft=n_fft, length=len(padded))
    return cleaned[n_fft : n_fft + len(samples)].astype(np.float32)


def condition_reference(
    samples: np.ndarray,
    sample_rate: int,
    denoise: bool = True,
    target_rms: float = 0.1,
) -> np.ndarray:
    """Prepare a reference clip for analysis: denoise, trim, level.

    Denoising runs first so pauses and room tone can inform the
    noise estimate; silence is then trimmed and the remaining
    speech is RMS-normalised so clips recorded at different levels
    contribute equally.
    """
    conditioned = spectral_gate_denoise(samples, sample_rate) if denoise else samples
    trimmed = trim_silence(conditioned, sample_rate)
    if len(trimmed) == 0:
        return trimmed
    return rms_normalize(trimmed, target_rms=target_rms)


def frame_signal(
    samples: np.ndarray,
    sample_rate: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> np.ndarray:
    """Split audio into overlapping Hann-windowed frames.

    Returns an array of shape ``(n_frames, frame_length)``. Short
    trailing audio that cannot fill a frame is dropped.
    """
    frame_len = max(1, round(sample_rate * frame_ms / 1000.0))
    hop_len = max(1, round(sample_rate * hop_ms / 1000.0))
    if len(samples) < frame_len:
        return np.empty((0, frame_len), dtype=np.float32)
    n_frames = 1 + (len(samples) - frame_len) // hop_len
    indices = np.arange(frame_len)[None, :] + hop_len * np.arange(n_frames)[:, None]
    frames = samples[indices].astype(np.float32)
    window = np.hanning(frame_len).astype(np.float32)
    return frames * window


def frame_energy(frames: np.ndarray) -> np.ndarray:
    """Mean squared amplitude per frame."""
    if frames.size == 0:
        return np.empty(0, dtype=np.float32)
    return np.mean(frames.astype(np.float64) ** 2, axis=1)


def trim_silence(
    samples: np.ndarray,
    sample_rate: int,
    threshold_db: float = -40.0,
    margin_ms: float = 100.0,
) -> np.ndarray:
    """Trim leading/trailing silence using frame-energy thresholding.

    A frame counts as speech when its energy is within ``threshold_db``
    of the loudest frame. A short margin is kept on both sides so
    onsets and offsets are not clipped.
    """
    if len(samples) == 0:
        return samples
    frames = frame_signal(samples, sample_rate)
    if len(frames) == 0:
        return samples
    energies = frame_energy(frames)
    peak = float(np.max(energies))
    if peak == 0.0:
        return np.empty(0, dtype=np.float32)
    threshold = peak * 10.0 ** (threshold_db / 10.0)
    voiced = np.flatnonzero(energies >= threshold)
    if len(voiced) == 0:
        return np.empty(0, dtype=np.float32)
    hop_len = max(1, round(sample_rate * 10.0 / 1000.0))
    frame_len = frames.shape[1]
    margin = round(sample_rate * margin_ms / 1000.0)
    start = max(0, int(voiced[0]) * hop_len - margin)
    end = min(len(samples), int(voiced[-1]) * hop_len + frame_len + margin)
    return samples[start:end]
