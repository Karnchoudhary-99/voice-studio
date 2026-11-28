"""Demo the few-shot cloning pipeline end to end.

Synthesises a base utterance in speaker A's voice and a reference
utterance in speaker B's voice, analyses the reference into a voice
model, then clones the base utterance toward B two ways — the
waveform path (``clone_voice``) and the synthesis path
(``clone_utterance``) — and prints pitch, brightness and similarity
before and after. Cloned audio lands in ``examples/samples/``
(WAV files are gitignored — regenerate any time with this script).

Usage: python examples/clone_demo.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.clone import VoiceModel, clone_utterance, clone_voice, measure_voice
from voice_studio.embedding import cosine_similarity, embed_samples
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SAMPLE_RATE = 16000


def main() -> int:
    out_dir = os.path.join(os.path.dirname(__file__), "samples")
    os.makedirs(out_dir, exist_ok=True)

    base_path = os.path.join(out_dir, "base-a.wav")
    base = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=1, sample_rate=SAMPLE_RATE)
    write_wav(base_path, base, SAMPLE_RATE)
    print(f"Wrote base utterance {base_path} (speaker A)")

    reference_path = os.path.join(out_dir, "reference-b.wav")
    reference = synthesize_utterance(SPEAKER_B, duration_s=3.0, seed=1, sample_rate=SAMPLE_RATE)
    write_wav(reference_path, reference, SAMPLE_RATE)
    profile = analyze_reference(reference_path, name="speaker-b").profile
    model = VoiceModel.from_profile(profile)
    print(
        f"Reference voice: mean pitch {model.mean_f0:.0f} Hz, "
        f"brightness {model.centroid_mean:.0f} Hz"
    )

    base_f0, base_centroid = measure_voice(base, SAMPLE_RATE)
    base_similarity = cosine_similarity(embed_samples(base, SAMPLE_RATE), model.embedding)
    print(
        f"\nBase utterance: pitch {base_f0:.0f} Hz, brightness {base_centroid:.0f} Hz, "
        f"similarity to B {base_similarity:.3f}"
    )

    result = clone_voice(base, SAMPLE_RATE, model)
    cloned_path = os.path.join(out_dir, "cloned-a-as-b.wav")
    write_wav(cloned_path, result.samples, SAMPLE_RATE)
    cloned_f0, _ = measure_voice(result.samples, SAMPLE_RATE)
    cloned_similarity = cosine_similarity(
        embed_samples(result.samples, SAMPLE_RATE), model.embedding
    )
    print(f"Wrote {cloned_path} (waveform clone)")
    print(
        f"  pitch {cloned_f0:.0f} Hz (target {result.target_f0:.0f}), "
        f"brightness {result.achieved_centroid:.0f} Hz, similarity to B {cloned_similarity:.3f}"
    )

    utterance, adapted = clone_utterance(SPEAKER_A, model, duration_s=3.0, seed=1)
    synth_path = os.path.join(out_dir, "synth-a-as-b.wav")
    write_wav(synth_path, utterance, SAMPLE_RATE)
    synth_f0, synth_centroid = measure_voice(utterance, SAMPLE_RATE)
    synth_similarity = cosine_similarity(embed_samples(utterance, SAMPLE_RATE), model.embedding)
    print(f"Wrote {synth_path} (synthesis clone, {adapted.name})")
    print(
        f"  pitch {synth_f0:.0f} Hz, brightness {synth_centroid:.0f} Hz, "
        f"similarity to B {synth_similarity:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
