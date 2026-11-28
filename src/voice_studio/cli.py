"""Command-line entry point for Voice Cloning Studio."""

import argparse
import json
import sys

from voice_studio import __version__
from voice_studio.analyze import analyze_reference, describe
from voice_studio.audio import AudioError
from voice_studio.embedding import cosine_similarity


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


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "analyze":
        return _analyze(args)
    if args.command == "compare":
        return _compare(args)
    if args.list_voices:
        print("No cloned voices yet — record a reference clip first.")
        return 0
    print("Voice Cloning Studio — scaffold ready. Next: reference voice analysis.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
