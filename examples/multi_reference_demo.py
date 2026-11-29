"""Demo multi-reference profiles and reference denoising.

Three noisy recordings of one synthetic speaker are analysed three
ways — a single noisy clip, the same clip denoised, and all three
clips averaged into one profile — and each is scored against the
clean profile of the same voice. Averaging cancels per-clip noise
and sentence variation, and the gentle spectral gate removes about
half the steady background noise, so the averaged profile lands
closest to the clean voice.

Usage: python examples/multi_reference_demo.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from voice_studio.analyze import analyze_reference, analyze_references
from voice_studio.audio import write_wav
from voice_studio.embedding import cosine_similarity
from voice_studio.synth import SPEAKER_A, synthesize_utterance

SAMPLE_RATE = 16000
NOISE_LEVEL = 0.08


def _noisy_clip(seed: int) -> np.ndarray:
    rng = np.random.default_rng(100 + seed)
    clean = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=seed, sample_rate=SAMPLE_RATE)
    return np.clip(clean + rng.normal(0, NOISE_LEVEL, len(clean)).astype(np.float32), -1, 1)


def main() -> int:
    workdir = os.path.join(os.path.dirname(__file__), "samples")
    os.makedirs(workdir, exist_ok=True)
    clean_path = os.path.join(workdir, "multi-clean.wav")
    write_wav(
        clean_path,
        synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=0, sample_rate=SAMPLE_RATE),
        SAMPLE_RATE,
    )
    clean = analyze_reference(clean_path).profile

    noisy_paths = []
    for seed in (1, 2, 3):
        path = os.path.join(workdir, f"multi-noisy-{seed}.wav")
        write_wav(path, _noisy_clip(seed), SAMPLE_RATE)
        noisy_paths.append(path)

    singles = [
        cosine_similarity(clean.embedding, analyze_reference(path).profile.embedding)
        for path in noisy_paths
    ]
    denoised = [
        cosine_similarity(clean.embedding, analyze_reference(path, denoise=True).profile.embedding)
        for path in noisy_paths
    ]
    multi = analyze_references(noisy_paths, name="alice-noisy").profile
    multi_no_denoise = analyze_references(noisy_paths, denoise=False).profile

    print("Similarity to the clean speaker-A profile (higher is better):")
    print(f"  single noisy clip (mean of 3): {np.mean(singles):.3f}")
    print(f"  single clip, denoised (mean):  {np.mean(denoised):.3f}")
    print(
        "  3 clips averaged, no denoise:  "
        f"{cosine_similarity(clean.embedding, multi_no_denoise.embedding):.3f}"
    )
    print(
        "  3 clips averaged + denoised:   "
        f"{cosine_similarity(clean.embedding, multi.embedding):.3f}"
    )
    print(f"  ({multi.n_references} clips, {multi.duration_s:.1f}s of reference audio)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
