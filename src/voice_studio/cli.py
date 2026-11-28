"""Command-line entry point for Voice Cloning Studio."""

import argparse
import json
import sys

from voice_studio import __version__
from voice_studio.analyze import SpeakerProfile, analyze_reference, describe
from voice_studio.audio import TARGET_SAMPLE_RATE, AudioError, load_wav, resample, write_wav
from voice_studio.clone import VoiceModel, clone_voice, describe_model
from voice_studio.embedding import cosine_similarity, embed_samples
from voice_studio.tts import speak


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-studio",
        description="Few-shot text-to-speech voice cloning.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--list-voices",
        action="store_true",
        help="List the cloned voices in the library (none yet).",
    )
    subparsers = parser.add_subparsers(dest="command")

    analyze = subparsers.add_parser(
        "analyze", help="Analyse a reference clip into a speaker profile."
    )
    analyze.add_argument("wav", help="Path to a WAV reference recording.")
    analyze.add_argument("--name", help="Name for the cloned voice (defaults to the file name).")
    analyze.add_argument("--json", action="store_true", help="Print the full profile as JSON.")
    analyze.add_argument("--save", help="Write the profile JSON to this path.")

    compare = subparsers.add_parser(
        "compare", help="Compare two reference clips by voice similarity."
    )
    compare.add_argument("wav_a", help="First WAV reference recording.")
    compare.add_argument("wav_b", help="Second WAV reference recording.")

    clone = subparsers.add_parser(
        "clone", help="Clone a base recording toward a speaker profile's voice."
    )
    clone.add_argument("profile", help="Speaker profile JSON (from `analyze --save`).")
    clone.add_argument("wav", help="Base WAV recording to reshape into the cloned voice.")
    clone.add_argument("--out", required=True, help="Path for the cloned WAV output.")

    speak = subparsers.add_parser(
        "speak", help="Speak text in a cloned voice (from a speaker profile)."
    )
    speak.add_argument("profile", help="Speaker profile JSON (from `analyze --save`).")
    speak.add_argument("text", help="Text to speak.")
    speak.add_argument("--out", required=True, help="Path for the spoken WAV output.")
    speak.add_argument("--seed", type=int, default=0, help="Random seed (default 0).")
    return parser


def _analyze(args: argparse.Namespace) -> int:
    try:
        result = analyze_reference(args.wav, name=args.name)
    except (AudioError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    profile = result.profile
    if args.save:
        profile.save(args.save)
        print(f"Profile saved to {args.save}")
    if args.json:
        print(json.dumps(profile.to_dict(), indent=2))
    else:
        print(describe(profile))
        print(f"Frames analysed: {result.n_frames}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    try:
        profile_a = analyze_reference(args.wav_a).profile
        profile_b = analyze_reference(args.wav_b).profile
    except (AudioError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    similarity = cosine_similarity(profile_a.embedding, profile_b.embedding)
    print(f"Similarity: {similarity:.3f}")
    if similarity >= 0.9:
        print("Verdict: very likely the same voice.")
    elif similarity >= 0.8:
        print("Verdict: possibly the same voice.")
    else:
        print("Verdict: likely different voices.")
    return 0


def _clone(args: argparse.Namespace) -> int:
    try:
        profile = SpeakerProfile.load(args.profile)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: cannot load profile {args.profile!r}: {exc}", file=sys.stderr)
        return 2
    try:
        samples, sample_rate = load_wav(args.wav)
    except AudioError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if sample_rate != TARGET_SAMPLE_RATE:
        samples = resample(samples, sample_rate, TARGET_SAMPLE_RATE)
    model = VoiceModel.from_profile(profile)
    try:
        result = clone_voice(samples, TARGET_SAMPLE_RATE, model)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    write_wav(args.out, result.samples, TARGET_SAMPLE_RATE)
    similarity = cosine_similarity(
        embed_samples(result.samples, TARGET_SAMPLE_RATE), model.embedding
    )
    print(describe_model(model))
    print(
        f"Pitch: {result.source_f0:.0f} Hz -> {result.target_f0:.0f} Hz (ratio {result.pitch_ratio:.2f})"
    )
    print(
        f"Brightness: {result.source_centroid:.0f} Hz -> {result.achieved_centroid:.0f} Hz "
        f"(target {result.target_centroid:.0f} Hz)"
    )
    print(f"Similarity to reference voice: {similarity:.3f}")
    print(f"Cloned audio written to {args.out}")
    return 0


def _speak(args: argparse.Namespace) -> int:
    try:
        profile = SpeakerProfile.load(args.profile)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: cannot load profile {args.profile!r}: {exc}", file=sys.stderr)
        return 2
    model = VoiceModel.from_profile(profile)
    try:
        result = speak(args.text, model, seed=args.seed)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    write_wav(args.out, result.samples, TARGET_SAMPLE_RATE)
    print(describe_model(model))
    print(f"Speaking ({result.n_words} words, {result.duration_s:.1f}s): {result.text!r}")
    print(f"Pitch: {result.mean_f0:.0f} Hz (target {model.mean_f0:.0f} Hz)")
    print(f"Similarity to reference voice: {result.similarity:.3f}")
    print(f"Spoken audio written to {args.out}")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "analyze":
        return _analyze(args)
    if args.command == "compare":
        return _compare(args)
    if args.command == "clone":
        return _clone(args)
    if args.command == "speak":
        return _speak(args)
    if args.list_voices:
        print("No cloned voices yet — record a reference clip first.")
        return 0
    print("Voice Cloning Studio — analyse a reference clip, then clone a voice.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
