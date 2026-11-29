"""Demo formant-preserving pitch shifting against the legacy shift.

Clones a base utterance toward the other synthetic speaker both
ways (A->B upward, B->A downward) with formant preservation on and
off, and prints pitch, brightness and similarity for each. The
preserved shift keeps the source's resonances in place while the
pitch moves, so the clone sounds more like the target voice —
the difference is largest on the downward B->A clone, where the
plain vocoder drags the formants down with the pitch.

Usage: python examples/formant_demo.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.clone import VoiceModel, clone_voice, measure_voice
from voice_studio.embedding import cosine_similarity, embed_samples
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SAMPLE_RATE = 16000


def _report(label: str, samples, model: VoiceModel) -> None:
    f0, centroid = measure_voice(samples, SAMPLE_RATE)
    similarity = cosine_similarity(embed_samples(samples, SAMPLE_RATE), model.embedding)
    print(
        f"  {label}: pitch {f0:.0f} Hz (target {model.mean_f0:.0f}), "
        f"brightness {centroid:.0f} Hz, similarity {similarity:.3f}"
    )


def main() -> int:
    for source, target, seed in ((SPEAKER_A, SPEAKER_B, 1), (SPEAKER_B, SPEAKER_A, 7)):
        reference_path = os.path.join(os.path.dirname(__file__), "samples", f"{target.name}-1.wav")
        profile = analyze_reference(reference_path, name=target.name).profile
        model = VoiceModel.from_profile(profile)
        base = synthesize_utterance(source, duration_s=3.0, seed=seed, sample_rate=SAMPLE_RATE)
        print(f"\n{source.name} -> {target.name} (ratio {model.mean_f0 / source.base_f0:.2f}):")
        _report("base            ", base, model)
        preserved = clone_voice(
            base, SAMPLE_RATE, model, preserve_formants=True, match_timbre=False
        )
        _report("formant-preserved", preserved.samples, model)
        default = clone_voice(base, SAMPLE_RATE, model)
        _report("default (+timbre)", default.samples, model)
        legacy = clone_voice(base, SAMPLE_RATE, model, preserve_formants=False, match_timbre=False)
        _report("legacy vocoder  ", legacy.samples, model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
