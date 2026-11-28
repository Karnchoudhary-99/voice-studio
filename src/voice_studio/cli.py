"""Command-line entry point for Voice Cloning Studio."""

import argparse

from voice_studio import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-studio",
        description="Few-shot text-to-speech voice cloning.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--list-voices", action="store_true",
                        help="List the cloned voices in the library (none yet).")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_voices:
        print("No cloned voices yet — record a reference clip first.")
        return 0
    print("Voice Cloning Studio — scaffold ready. Next: reference voice analysis.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
