"""Command-line entry point for Voice Cloning Studio."""

import argparse
import json
import os
import sys

import numpy as np

from voice_studio import __version__
from voice_studio.analyze import (
    SpeakerProfile,
    analyze_reference,
    analyze_references,
    describe,
)
from voice_studio.audio import TARGET_SAMPLE_RATE, AudioError, load_wav, resample, write_wav
from voice_studio.batch import (
    load_job_file,
    run_batch,
    validate_workers,
    write_report,
    write_result_json,
)
from voice_studio.bundle import BundleError, export_bundle, import_bundle
from voice_studio.clone import VoiceModel, clone_voice, describe_model, measure_voice
from voice_studio.config import (
    CONFIG_HELP,
    CONFIG_KEYS,
    Config,
    ConfigError,
    default_config_path,
    effective_eval_history_path,
    effective_lexicon_path,
    effective_library_dir,
    load_config,
    save_config,
)
from voice_studio.dialogue import parse_dialogue_script, render_dialogue
from voice_studio.effects import parse_effects
from voice_studio.embedding import cosine_similarity, embed_samples
from voice_studio.eval import (
    CaseEvaluation,
    EvalCase,
    GoldSetReport,
    evaluate_file,
    evaluate_gold_set,
    format_report,
)
from voice_studio.eval_history import (
    append_run,
    find_regressions,
    format_history,
    load_runs,
    run_from_report,
    summarize_trend,
)
from voice_studio.lexicon import Lexicon, load_lexicon, save_lexicon
from voice_studio.library import VoiceLibrary, describe_entry
from voice_studio.matrix import (
    DEFAULT_MATRIX_THRESHOLD,
    build_matrix_report,
    format_matrix_report,
)
from voice_studio.morph import morph_profiles
from voice_studio.narration import parse_narration_document, render_narration, to_srt
from voice_studio.prosody import extract_prosody, speak_with_prosody
from voice_studio.quality import assess_file
from voice_studio.repl import run_repl
from voice_studio.server import (
    RATE_LIMIT_ENV_VAR,
    resolve_rate_limit,
    resolve_token,
    serve,
)
from voice_studio.style import STYLES, list_styles, parse_style
from voice_studio.tts import normalize_text, speak
from voice_studio.vad import detect_speech, extract_speech, speech_ratio
from voice_studio.verify import (
    DEFAULT_VERIFY_THRESHOLD,
    evaluate_verification,
    format_verification_report,
    identify_file,
    verify_file,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-studio",
        description="Few-shot text-to-speech voice cloning.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--library",
        help="Path to the voice library directory (default: ~/.voice-studio/library).",
    )
    parser.add_argument(
        "--list-voices",
        action="store_true",
        help="List the cloned voices in the library.",
    )
    subparsers = parser.add_subparsers(dest="command")

    analyze = subparsers.add_parser(
        "analyze", help="Analyse a reference clip into a speaker profile."
    )
    analyze.add_argument(
        "wav",
        nargs="+",
        help="Path to a WAV reference recording (give several clips of the "
        "same voice to average them into one steadier profile).",
    )
    analyze.add_argument("--name", help="Name for the cloned voice (defaults to the file name).")
    analyze.add_argument("--json", action="store_true", help="Print the full profile as JSON.")
    analyze.add_argument("--save", help="Write the profile JSON to this path.")
    analyze.add_argument(
        "--denoise",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Gate out steady background noise before analysis "
        "(default: on for several clips, off for one).",
    )

    compare = subparsers.add_parser(
        "compare", help="Compare two reference clips by voice similarity."
    )
    compare.add_argument("wav_a", help="First WAV reference recording.")
    compare.add_argument("wav_b", help="Second WAV reference recording.")

    quality = subparsers.add_parser(
        "quality", help="Score a reference recording before cloning from it."
    )
    quality.add_argument("wav", help="WAV reference recording to assess.")
    quality.add_argument("--json", action="store_true", help="Print the report as JSON.")

    vad = subparsers.add_parser("vad", help="Detect the speech segments in a recording.")
    vad.add_argument("wav", help="WAV recording to scan for speech.")
    vad.add_argument("--json", action="store_true", help="Print the segments as JSON.")
    vad.add_argument(
        "--extract",
        help="Write a speech-only WAV (the detected segments joined) to this path.",
    )

    clone = subparsers.add_parser(
        "clone", help="Clone a base recording toward a speaker profile's voice."
    )
    clone.add_argument(
        "profile",
        nargs="?",
        help="Speaker profile JSON (from `analyze --save`), or omit with --voice.",
    )
    clone.add_argument("wav", help="Base WAV recording to reshape into the cloned voice.")
    clone.add_argument("--out", required=True, help="Path for the cloned WAV output.")
    clone.add_argument("--voice", help="Use a voice from the library by name instead of a file.")
    clone.add_argument(
        "--no-formant-preservation",
        action="store_true",
        help="Use the plain phase-vocoder pitch shift (formants move with the pitch).",
    )
    clone.add_argument(
        "--no-timbre-match",
        action="store_true",
        help="Skip reshaping the spectrum toward the target voice's timbre.",
    )

    speak = subparsers.add_parser(
        "speak", help="Speak text in a cloned voice (from a speaker profile)."
    )
    speak.add_argument(
        "profile",
        nargs="?",
        help="Speaker profile JSON (from `analyze --save`), or omit with --voice.",
    )
    speak.add_argument("text", help="Text to speak.")
    speak.add_argument("--out", required=True, help="Path for the spoken WAV output.")
    speak.add_argument("--seed", type=int, default=0, help="Random seed (default 0).")
    speak.add_argument("--voice", help="Use a voice from the library by name instead of a file.")
    speak.add_argument(
        "--style",
        default=None,
        help="Speaking style: neutral, happy, excited, sad, angry or calm "
        "(default: the configured default_style, else neutral).",
    )
    speak.add_argument(
        "--ssml",
        action="store_true",
        help="Parse the text as SSML-lite markup (break, emphasis, prosody, say-as).",
    )
    speak.add_argument(
        "--lexicon",
        help="Pronunciation lexicon JSON file (word -> spoken spelling).",
    )
    speak.add_argument(
        "--stream",
        action="store_true",
        help="Render sentence by sentence, reporting each chunk as it lands.",
    )
    speak.add_argument(
        "--effect",
        action="append",
        default=[],
        help="Audio effect to apply, repeatable: echo, reverb, fade, loudness, "
        "optionally with parameters (e.g. --effect reverb:mix=0.4).",
    )

    subparsers.add_parser("styles", help="List the speaking styles (for `speak --style`).")

    dialogue = subparsers.add_parser(
        "dialogue",
        help="Render a scripted conversation in library voices ([voice] tags).",
    )
    dialogue.add_argument("script", help="Dialogue script file ([voice] tags, see README).")
    dialogue.add_argument("--out", required=True, help="Path for the dialogue WAV output.")
    dialogue.add_argument("--seed", type=int, default=0, help="Random seed (default 0).")
    dialogue.add_argument(
        "--gap",
        type=float,
        default=0.4,
        help="Silence between turns in seconds (default 0.4; ignored with --crossfade-ms).",
    )
    dialogue.add_argument(
        "--crossfade-ms",
        type=float,
        default=0.0,
        help="Overlap turns by this many milliseconds instead of leaving a gap.",
    )
    dialogue.add_argument("--json", action="store_true", help="Print the per-turn report as JSON.")

    narrate = subparsers.add_parser(
        "narrate",
        help="Render a long-form narration document in library voices (## chapters).",
    )
    narrate.add_argument("document", help="Narration document file (see README).")
    narrate.add_argument("--out", required=True, help="Path for the narration WAV output.")
    narrate.add_argument("--voice", help="Default voice for chapters without an @voice directive.")
    narrate.add_argument("--style", default="neutral", help="Default style (default neutral).")
    narrate.add_argument("--seed", type=int, default=0, help="Random seed (default 0).")
    narrate.add_argument(
        "--chapter-gap",
        type=float,
        default=1.0,
        help="Silence between chapters in seconds (default 1.0).",
    )
    narrate.add_argument(
        "--paragraph-gap",
        type=float,
        default=0.6,
        help="Silence between paragraphs in seconds (default 0.6).",
    )
    narrate.add_argument("--index", help="Path for the chapter index JSON output.")
    narrate.add_argument("--srt", help="Path for the SRT captions output.")
    narrate.add_argument("--json", action="store_true", help="Print the chapter report as JSON.")

    lexicon_cmd = subparsers.add_parser(
        "lexicon", help="Manage the pronunciation lexicon (word -> spoken spelling)."
    )
    lexicon_cmd.add_argument(
        "--path",
        help="Lexicon JSON file (default: ~/.voice-studio/lexicon.json).",
    )
    lexicon_sub = lexicon_cmd.add_subparsers(dest="lexicon_command")
    lexicon_sub.add_parser("list", help="List every lexicon entry.")
    lex_add = lexicon_sub.add_parser("add", help="Add a word -> spoken spelling entry.")
    lex_add.add_argument("word", help="Word or phrase to pronounce differently.")
    lex_add.add_argument("spelling", help="How it should be spoken (letters and spaces).")
    lex_remove = lexicon_sub.add_parser("remove", help="Remove a lexicon entry.")
    lex_remove.add_argument("word", help="Word or phrase to remove.")
    lex_export = lexicon_sub.add_parser("export", help="Copy the lexicon to a JSON file.")
    lex_export.add_argument("file", help="Destination JSON file.")
    lex_import = lexicon_sub.add_parser("import", help="Merge entries from a lexicon JSON file.")
    lex_import.add_argument("file", help="Lexicon JSON file to import.")
    lex_import.add_argument(
        "--overwrite", action="store_true", help="Replace entries with the same words."
    )

    prosody = subparsers.add_parser(
        "prosody",
        help="Speak text in a cloned voice with a source recording's delivery.",
    )
    prosody.add_argument("source", help="WAV recording whose pitch + energy contour to borrow.")
    prosody.add_argument(
        "profile",
        nargs="?",
        help="Speaker profile JSON (from `analyze --save`), or omit with --voice.",
    )
    prosody.add_argument("--text", required=True, help="Text to speak.")
    prosody.add_argument("--out", required=True, help="Path for the spoken WAV output.")
    prosody.add_argument("--seed", type=int, default=0, help="Random seed (default 0).")
    prosody.add_argument("--voice", help="Use a voice from the library by name instead of a file.")
    prosody.add_argument(
        "--style",
        default="neutral",
        help="Speaking style: neutral, happy, excited, sad, angry or calm (default neutral).",
    )

    evaluate = subparsers.add_parser("evaluate", help="Score a WAV file against a speaker profile.")
    evaluate.add_argument(
        "profile",
        nargs="?",
        help="Speaker profile JSON (from `analyze --save`), or omit with --voice.",
    )
    evaluate.add_argument("wav", help="WAV file to score.")
    evaluate.add_argument("--voice", help="Use a voice from the library by name instead of a file.")
    evaluate.add_argument("--report", help="Write a Markdown report to this path.")

    eval_cmd = subparsers.add_parser(
        "eval", help="Run the gold-set quality evaluation (exit 1 if any case fails)."
    )
    eval_cmd.add_argument("--report", help="Write a Markdown report to this path.")
    eval_cmd.add_argument(
        "--record",
        action="store_true",
        help="Append this run to the evaluation history (default: ~/.voice-studio/eval-history.jsonl).",
    )
    eval_cmd.add_argument("--history", help="History file to record into (default: see --record).")
    eval_cmd.add_argument("--label", default="", help="Label for the recorded run.")

    history_cmd = subparsers.add_parser(
        "eval-history", help="Show the recorded evaluation history and trend."
    )
    history_cmd.add_argument(
        "--history", help="History file to read (default: ~/.voice-studio/eval-history.jsonl)."
    )
    history_cmd.add_argument(
        "--json", action="store_true", help="Print the recorded runs as JSON instead of a table."
    )

    verify = subparsers.add_parser(
        "verify", help="Check a clip against a speaker profile (accept/reject)."
    )
    verify.add_argument(
        "profile",
        nargs="?",
        help="Speaker profile JSON (from `analyze --save`), or omit with --voice.",
    )
    verify.add_argument(
        "wav",
        nargs="?",
        help="WAV file to verify against the profile (not needed with --calibrate).",
    )
    verify.add_argument("--voice", help="Use a voice from the library by name instead of a file.")
    verify.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_VERIFY_THRESHOLD,
        help=f"Accept when similarity >= threshold (default {DEFAULT_VERIFY_THRESHOLD}).",
    )
    verify.add_argument(
        "--calibrate",
        action="store_true",
        help="Measure the EER threshold on the built-in synthetic speakers instead.",
    )
    verify.add_argument("--report", help="Write a Markdown calibration report to this path.")

    morph = subparsers.add_parser("morph", help="Blend two speaker profiles into a new voice.")
    morph.add_argument("profile_a", help="First speaker profile JSON.")
    morph.add_argument("profile_b", help="Second speaker profile JSON.")
    morph.add_argument(
        "--weight",
        type=float,
        default=0.5,
        help="Blend weight: 0.0 is entirely the first voice, 1.0 the second (default 0.5).",
    )
    morph.add_argument("--name", help="Name for the blended voice.")
    morph.add_argument("--save", help="Write the blended profile JSON to this path.")
    morph.add_argument("--speak", help="Text to speak in the blended voice.")
    morph.add_argument("--out", help="Path for the spoken WAV output (with --speak).")
    morph.add_argument("--seed", type=int, default=0, help="Random seed for --speak (default 0).")

    identify = subparsers.add_parser(
        "identify", help="Rank a clip against every voice in the library."
    )
    identify.add_argument("wav", help="WAV file to identify.")
    identify.add_argument(
        "--top",
        type=int,
        default=3,
        help="How many closest voices to show (default 3).",
    )
    identify.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_VERIFY_THRESHOLD,
        help=f"Identify only when the closest voice clears this (default {DEFAULT_VERIFY_THRESHOLD}).",
    )

    matrix = subparsers.add_parser(
        "matrix", help="Compare every library voice against every other."
    )
    matrix.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_MATRIX_THRESHOLD,
        help=f"Similarity at or above which voices cluster as duplicates (default {DEFAULT_MATRIX_THRESHOLD}).",
    )
    matrix.add_argument(
        "--json", action="store_true", help="Print the report as JSON instead of text."
    )
    matrix.add_argument("--out", help="Write the Markdown report to this file instead of stdout.")

    serve_cmd = subparsers.add_parser(
        "serve", help="Serve the studio as a JSON HTTP API (default 127.0.0.1:8000)."
    )
    serve_cmd.add_argument(
        "--host",
        default=None,
        help="Bind host (default: the configured host, else 127.0.0.1).",
    )
    serve_cmd.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port (default: the configured port, else 8000).",
    )
    serve_cmd.add_argument(
        "--token",
        default=None,
        help="Require 'Authorization: Bearer <token>' on every /v1/* route "
        "(or set VOICE_STUDIO_TOKEN instead, so the secret stays out of shell history).",
    )
    serve_cmd.add_argument(
        "--token-file",
        default=None,
        help="Read the API token from this file (first line, stripped) — "
        "an alternative to --token that keeps the secret out of argv "
        "(or the configured token_file).",
    )
    serve_cmd.add_argument(
        "--rate-limit",
        type=int,
        default=None,
        help="Cap /v1/* requests per minute per key (default 120, 0 disables; "
        "or set VOICE_STUDIO_RATE_LIMIT, or the configured rate_limit). "
        "Over the budget the API answers 429.",
    )

    batch_cmd = subparsers.add_parser(
        "batch", help="Run a JSON job file of speak/clone/analyze/evaluate tasks."
    )
    batch_cmd.add_argument("jobs", help="Path to the batch job JSON file.")
    batch_cmd.add_argument(
        "--out-dir",
        help="Directory for task outputs (overrides the job file's out_dir).",
    )
    batch_cmd.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop at the first failed task (later tasks are skipped).",
    )
    batch_cmd.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Run independent tasks concurrently on N threads (1..16; "
        'overrides the configured workers and the job file\'s "workers" key).',
    )
    batch_cmd.add_argument("--report", help="Write a Markdown report of the run to this path.")
    batch_cmd.add_argument(
        "--result-json", help="Write the machine-readable result JSON to this path."
    )

    library = subparsers.add_parser(
        "library", help="Manage the voice library (save, list, and share voices)."
    )
    library_sub = library.add_subparsers(dest="library_command")

    lib_add = library_sub.add_parser("add", help="Add a speaker profile to the library.")
    lib_add.add_argument("profile", help="Speaker profile JSON (from `analyze --save`).")
    lib_add.add_argument("--tags", help="Comma-separated tags for the voice.")
    lib_add.add_argument("--notes", default="", help="A note about the voice.")
    lib_add.add_argument(
        "--overwrite", action="store_true", help="Replace a voice with the same name."
    )

    library_sub.add_parser("list", help="List every voice in the library.")

    lib_show = library_sub.add_parser("show", help="Show one voice in detail.")
    lib_show.add_argument("name", help="Name of the voice.")

    lib_remove = library_sub.add_parser("remove", help="Remove a voice from the library.")
    lib_remove.add_argument("name", help="Name of the voice.")

    lib_rename = library_sub.add_parser("rename", help="Rename a voice in the library.")
    lib_rename.add_argument("old_name", help="Current name of the voice.")
    lib_rename.add_argument("new_name", help="New name for the voice.")

    lib_tag = library_sub.add_parser("tag", help="Add tags to a voice.")
    lib_tag.add_argument("name", help="Name of the voice.")
    lib_tag.add_argument("tags", nargs="+", help="Tags to add.")

    lib_untag = library_sub.add_parser("untag", help="Remove tags from a voice.")
    lib_untag.add_argument("name", help="Name of the voice.")
    lib_untag.add_argument("tags", nargs="+", help="Tags to remove.")

    lib_dupes = library_sub.add_parser(
        "duplicates", help="List voice pairs that sound suspiciously alike."
    )
    lib_dupes.add_argument(
        "--threshold",
        type=float,
        default=0.95,
        help="Minimum similarity to report (default 0.95).",
    )

    lib_import_dir = library_sub.add_parser(
        "import-dir", help="Import every voice JSON in a directory."
    )
    lib_import_dir.add_argument("directory", help="Directory of voice JSON files.")
    lib_import_dir.add_argument(
        "--overwrite", action="store_true", help="Replace voices with the same names."
    )

    lib_prune = library_sub.add_parser(
        "prune", help="Remove near-duplicate voices, keeping one of each pair."
    )
    lib_prune.add_argument(
        "--threshold",
        type=float,
        default=0.95,
        help="Minimum similarity to prune (default 0.95).",
    )
    lib_prune.add_argument(
        "--keep",
        choices=["first", "newest"],
        default="first",
        help="Which voice of a pair to keep (default first).",
    )

    library_sub.add_parser("stats", help="Show library summary statistics.")

    lib_search = library_sub.add_parser("search", help="Search voices by name or tag.")
    lib_search.add_argument("query", help="Text to match in names and tags.")

    lib_similar = library_sub.add_parser(
        "similar", help="Find library voices closest to a speaker profile."
    )
    lib_similar.add_argument("profile", help="Speaker profile JSON to compare.")
    lib_similar.add_argument("--top", type=int, default=3, help="How many to show (default 3).")

    lib_export = library_sub.add_parser("export", help="Export one voice to a JSON file.")
    lib_export.add_argument("name", help="Name of the voice.")
    lib_export.add_argument("--out", required=True, help="Path for the exported JSON.")

    lib_import = library_sub.add_parser("import", help="Import a voice from a JSON file.")
    lib_import.add_argument("path", help="Voice JSON or profile JSON to import.")
    lib_import.add_argument(
        "--overwrite", action="store_true", help="Replace a voice with the same name."
    )

    lib_pack = library_sub.add_parser(
        "export-pack", help="Export the whole library as one pack file."
    )
    lib_pack.add_argument("--out", required=True, help="Path for the pack JSON.")

    lib_backup = library_sub.add_parser(
        "backup", help="Write a timestamped pack backup of the library."
    )
    lib_backup.add_argument(
        "--dir", help="Directory for the backup (default: the library's parent)."
    )

    lib_report = library_sub.add_parser(
        "report", help="Print (or write) a Markdown report of the library."
    )
    lib_report.add_argument("--out", help="Write the report to this file instead of stdout.")

    lib_unpack = library_sub.add_parser("import-pack", help="Import every voice in a pack file.")
    lib_unpack.add_argument("path", help="Pack JSON to import.")
    lib_unpack.add_argument(
        "--overwrite", action="store_true", help="Replace voices with the same names."
    )

    bundle = subparsers.add_parser(
        "bundle", help="Share one voice as a single portable .voice file."
    )
    bundle_sub = bundle.add_subparsers(dest="bundle_command")

    bundle_export = bundle_sub.add_parser(
        "export", help="Export a library voice to a .voice bundle."
    )
    bundle_export.add_argument("name", help="Name of the voice in the library.")
    bundle_export.add_argument(
        "--out", required=True, help="Bundle file to write (gets a .voice suffix)."
    )
    bundle_export.add_argument(
        "--reference",
        action="append",
        default=[],
        help="Reference WAV to include in the bundle (repeatable).",
    )

    bundle_import = bundle_sub.add_parser("import", help="Import a voice from a .voice bundle.")
    bundle_import.add_argument("file", help="Bundle file to import.")
    bundle_import.add_argument(
        "--overwrite", action="store_true", help="Replace a voice with the same name."
    )

    repl_cmd = subparsers.add_parser(
        "repl", help="Interactive mode: try the studio one command at a time."
    )
    repl_cmd.add_argument(
        "--out-dir",
        default="repl-out",
        help="Directory for spoken/cloned WAVs (default repl-out).",
    )
    config_cmd = subparsers.add_parser(
        "config",
        help="Remember defaults (voice, style, paths, server) in ~/.voice-studio/config.json.",
    )
    config_sub = config_cmd.add_subparsers(dest="config_command")
    config_sub.add_parser("list", help="Show every remembered default.")
    config_sub.add_parser("path", help="Print the config file path.")
    config_get = config_sub.add_parser("get", help="Show one remembered default.")
    config_get.add_argument("key", help=f"One of: {', '.join(CONFIG_KEYS)}.")
    config_set = config_sub.add_parser("set", help="Remember one default.")
    config_set.add_argument("key", help=f"One of: {', '.join(CONFIG_KEYS)}.")
    config_set.add_argument(
        "value",
        help="New value (integers for port/rate_limit/workers; 'none' clears an optional setting).",
    )
    config_unset = config_sub.add_parser("unset", help="Forget one remembered default.")
    config_unset.add_argument("key", help=f"One of: {', '.join(CONFIG_KEYS)}.")
    return parser


def _analyze(args: argparse.Namespace) -> int:
    try:
        if len(args.wav) == 1:
            result = analyze_reference(args.wav[0], name=args.name, denoise=bool(args.denoise))
        else:
            result = analyze_references(args.wav, name=args.name, denoise=args.denoise is not False)
    except (AudioError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    profile = result.profile
    if args.save:
        profile.save(args.save)
        print(f"Profile saved to {args.save}")
    if args.json:
        data = profile.to_dict()
        if result.quality is not None:
            data["quality"] = result.quality.to_dict()
        print(json.dumps(data, indent=2))
    else:
        print(describe(profile))
        print(f"Frames analysed: {result.n_frames}")
        if result.quality is not None:
            print(f"Reference quality: {result.quality.describe()}")
            if result.quality.verdict in ("usable", "poor"):
                for recommendation in result.quality.recommendations:
                    print(f"  Tip: {recommendation}")
    return 0


def _quality(args: argparse.Namespace) -> int:
    try:
        quality = assess_file(args.wav)
    except (AudioError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(quality.to_dict(), indent=2))
    else:
        print(f"Reference quality: {quality.verdict}")
        print(
            f"  Duration: {quality.duration_s:.1f}s "
            f"({quality.voiced_duration_s:.1f}s of speech, {quality.voiced_fraction:.0%} voiced)"
        )
        print(
            f"  Speech segments: {quality.speech_segments} "
            f"(longest pause {quality.longest_pause_s:.1f}s)"
        )
        if quality.snr_db is not None:
            print(f"  SNR: {quality.snr_db:.0f} dB")
        print(
            f"  Level: RMS {quality.rms:.4f}, peak {quality.peak:.3f}, "
            f"clipped {quality.clipping_fraction:.1%}"
        )
        if quality.pitch_spread_semitones is not None:
            print(f"  Pitch spread: ±{quality.pitch_spread_semitones:.1f} semitones")
        for issue in quality.issues:
            print(f"  Issue: {issue}")
        for recommendation in quality.recommendations:
            print(f"  Tip: {recommendation}")
    return 0


def _vad(args: argparse.Namespace) -> int:
    try:
        samples, sample_rate = load_wav(args.wav)
    except (AudioError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if sample_rate != TARGET_SAMPLE_RATE:
        samples = resample(samples, sample_rate, TARGET_SAMPLE_RATE)
        sample_rate = TARGET_SAMPLE_RATE
    segments = detect_speech(samples, sample_rate)
    ratio = speech_ratio(samples, sample_rate)
    duration_s = len(samples) / sample_rate
    if args.extract:
        write_wav(args.extract, extract_speech(samples, sample_rate), sample_rate)
    if args.json:
        print(
            json.dumps(
                {
                    "file": args.wav,
                    "duration_s": round(duration_s, 3),
                    "speech_s": round(sum(s.duration_s for s in segments), 3),
                    "speech_ratio": round(ratio, 3),
                    "segments": [s.to_dict() for s in segments],
                    "extracted_to": args.extract,
                },
                indent=2,
            )
        )
    else:
        print(f"Speech segments: {len(segments)} ({ratio:.0%} of {duration_s:.1f}s)")
        for i, segment in enumerate(segments, start=1):
            print(
                f"  {i}. {segment.start_s:.2f}s - {segment.end_s:.2f}s ({segment.duration_s:.2f}s)"
            )
        if args.extract:
            print(f"Speech-only audio written to {args.extract}")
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


def _profile_from_args(args: argparse.Namespace) -> SpeakerProfile | None:
    """Resolve a speaker profile from --voice (library) or a profile file.

    Returns ``None`` (after printing an error) when neither source
    yields a profile.
    """
    if getattr(args, "voice", None):
        try:
            return _library(args).get(args.voice).profile
        except KeyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return None
    if getattr(args, "profile", None):
        try:
            return SpeakerProfile.load(args.profile)
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: cannot load profile {args.profile!r}: {exc}", file=sys.stderr)
            return None
    # Last resort: the configured default voice, so `speak` works with
    # no profile file and no --voice once a default is remembered.
    config = _load_config_or_none()
    if config is None:
        return None
    if config.default_voice:
        try:
            return _library(args).get(config.default_voice).profile
        except KeyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return None
    print("error: give a profile file or --voice <name>", file=sys.stderr)
    return None


def _clone(args: argparse.Namespace) -> int:
    profile = _profile_from_args(args)
    if profile is None:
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
        result = clone_voice(
            samples,
            TARGET_SAMPLE_RATE,
            model,
            preserve_formants=not args.no_formant_preservation,
            match_timbre=not args.no_timbre_match,
        )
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
    profile = _profile_from_args(args)
    if profile is None:
        return 2
    lexicon = _load_lexicon_arg(args.lexicon)
    if args.lexicon is not None and lexicon is None:
        return 2
    # Configured defaults apply only where a flag was omitted, so an
    # explicit --style and --lexicon never consult the config file.
    style = args.style
    if style is None or (lexicon is None and args.lexicon is None):
        config = _load_config_or_none()
        if config is None:
            return 2
        if style is None:
            style = config.default_style or "neutral"
        # A configured lexicon applies when --lexicon is omitted; a
        # missing default lexicon file is not an error (the `lexicon`
        # command owns it).
        if lexicon is None and args.lexicon is None and config.lexicon_path is not None:
            lexicon = _load_lexicon_arg(config.lexicon_path)
            if lexicon is None:
                return 2
    if args.stream and args.effect:
        print(
            "error: --stream cannot be combined with --effect "
            "(effects need the whole utterance; apply them afterwards)",
            file=sys.stderr,
        )
        return 2
    if args.stream and args.ssml:
        print("error: --stream does not support --ssml yet", file=sys.stderr)
        return 2
    try:
        effects = parse_effects(args.effect)
    except (ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    model = VoiceModel.from_profile(profile)
    try:
        if args.stream:
            # Render chunk by chunk, reporting each one as it lands,
            # then measure the assembled audio like speak() does.
            from voice_studio.stream import iter_speech_chunks, split_text_chunks

            normalised = normalize_text(args.text, lexicon=lexicon)
            expected = split_text_chunks(normalised)
            parts: list[np.ndarray] = []
            for chunk in iter_speech_chunks(
                normalised,
                model,
                seed=args.seed,
                style=style,
                lexicon=lexicon,
            ):
                parts.append(chunk.samples)
                print(
                    f"chunk {chunk.index + 1}/{len(expected)}: "
                    f"{chunk.duration_s:.2f}s, {chunk.text!r}"
                )
            samples = np.concatenate(parts).astype(np.float32)
            mean_f0, _ = measure_voice(samples, TARGET_SAMPLE_RATE)
            similarity = float(
                cosine_similarity(embed_samples(samples, TARGET_SAMPLE_RATE), model.embedding)
            )
            text, n_words = normalised, len(normalised.split())
            duration_s = len(samples) / TARGET_SAMPLE_RATE
            style_name, effect_names = parse_style(style).name, ()
            ssml_flag = False
        else:
            result = speak(
                args.text,
                model,
                seed=args.seed,
                style=style,
                ssml=args.ssml,
                lexicon=lexicon,
                effects=effects,
            )
            samples = result.samples
            text, n_words = result.text, result.n_words
            duration_s = result.duration_s
            mean_f0, similarity = result.mean_f0, result.similarity
            style_name, effect_names = result.style, result.effects
            ssml_flag = args.ssml
    except (ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    write_wav(args.out, samples, TARGET_SAMPLE_RATE)
    print(describe_model(model))
    print(f"Speaking ({n_words} words, {duration_s:.1f}s): {text!r}")
    if ssml_flag:
        print("SSML markup parsed (break, emphasis, prosody, say-as).")
    if args.stream:
        print("Streamed in sentence-sized chunks (first chunk rendered first).")
    if lexicon is not None and len(lexicon) > 0:
        print(f"Pronunciation lexicon applied ({len(lexicon)} entries).")
    if effect_names:
        print(f"Audio effects applied: {', '.join(effect_names)}.")
    print(f"Style: {style_name}")
    print(f"Pitch: {mean_f0:.0f} Hz (target {model.mean_f0:.0f} Hz)")
    print(f"Similarity to reference voice: {similarity:.3f}")
    print(f"Spoken audio written to {args.out}")
    return 0


def _dialogue(args: argparse.Namespace) -> int:
    try:
        with open(args.script, encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        print(f"error: cannot read script {args.script!r}: {exc}", file=sys.stderr)
        return 2
    try:
        lines = parse_dialogue_script(text)
        result = render_dialogue(
            lines,
            _library(args),
            seed=args.seed,
            gap_s=args.gap,
            crossfade_ms=args.crossfade_ms,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    write_wav(args.out, result.samples, TARGET_SAMPLE_RATE)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(result.describe())
        for line in result.lines:
            print(
                f"  [{line.voice}] {line.text!r} ({line.duration_s:.1f}s, "
                f"pitch {line.mean_f0:.0f} Hz, similarity {line.similarity:.3f})"
            )
    print(f"Dialogue audio written to {args.out}")
    return 0


def _narrate(args: argparse.Namespace) -> int:
    try:
        with open(args.document, encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        print(f"error: cannot read document {args.document!r}: {exc}", file=sys.stderr)
        return 2
    try:
        document = parse_narration_document(text)
        result = render_narration(
            document,
            _library(args),
            seed=args.seed,
            chapter_gap_s=args.chapter_gap,
            paragraph_gap_s=args.paragraph_gap,
            default_voice=args.voice,
            default_style=args.style,
        )
    except (ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    write_wav(args.out, result.samples, TARGET_SAMPLE_RATE)
    if args.index:
        with open(args.index, "w", encoding="utf-8") as handle:
            json.dump(result.to_dict(), handle, indent=2)
    if args.srt:
        with open(args.srt, "w", encoding="utf-8") as handle:
            handle.write(to_srt(result))
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(result.describe())
        for chapter in result.chapters:
            print(
                f"  {chapter.title!r} [{chapter.voice}, {chapter.style}] "
                f"({chapter.duration_s:.1f}s, pitch {chapter.mean_f0:.0f} Hz, "
                f"similarity {chapter.similarity:.3f})"
            )
    print(f"Narration audio written to {args.out}")
    if args.index:
        print(f"Chapter index written to {args.index}")
    if args.srt:
        print(f"SRT captions written to {args.srt}")
    return 0


def _lexicon_path(args: argparse.Namespace) -> str:
    config = _load_config_or_none()
    if config is None:
        raise SystemExit(2)
    return args.path or str(effective_lexicon_path(config))


def _load_lexicon_arg(path: str | None) -> Lexicon | None:
    """Load a --lexicon file; None means no lexicon requested.

    Returns None (and prints an error) when the file cannot be loaded.
    """
    if path is None:
        return None
    try:
        return load_lexicon(path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: cannot load lexicon {path!r}: {exc}", file=sys.stderr)
        return None


def _read_lexicon_store(args: argparse.Namespace) -> Lexicon:
    """Load the managed lexicon, or an empty one when it does not exist yet."""
    try:
        return load_lexicon(_lexicon_path(args))
    except FileNotFoundError:
        return Lexicon()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: cannot load lexicon {_lexicon_path(args)!r}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


def _lexicon_cmd(args: argparse.Namespace) -> int:
    if args.lexicon_command is None:
        print("usage: voice-studio lexicon {list,add,remove,export,import} ...")
        return 2
    if args.lexicon_command == "list":
        lexicon = _read_lexicon_store(args)
        if not lexicon.entries:
            print("Lexicon is empty — add an entry with `voice-studio lexicon add WORD SPELLING`.")
            return 0
        for word in sorted(lexicon.entries):
            print(f"{word} -> {lexicon.entries[word]}")
        return 0
    if args.lexicon_command == "add":
        lexicon = _read_lexicon_store(args)
        try:
            lexicon.add(args.word, args.spelling)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        save_lexicon(lexicon, _lexicon_path(args))
        print(f"Added {args.word.lower()} -> {args.spelling.lower()} ({len(lexicon)} entries).")
        return 0
    if args.lexicon_command == "remove":
        lexicon = _read_lexicon_store(args)
        if not lexicon.remove(args.word):
            print(f"error: {args.word!r} is not in the lexicon", file=sys.stderr)
            return 2
        save_lexicon(lexicon, _lexicon_path(args))
        print(f"Removed {args.word.lower()} ({len(lexicon)} entries left).")
        return 0
    if args.lexicon_command == "export":
        lexicon = _read_lexicon_store(args)
        save_lexicon(lexicon, args.file)
        print(f"Exported {len(lexicon)} entries to {args.file}")
        return 0
    if args.lexicon_command == "import":
        lexicon = _read_lexicon_store(args)
        try:
            incoming = load_lexicon(args.file)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"error: cannot load lexicon {args.file!r}: {exc}", file=sys.stderr)
            return 2
        added = replaced = 0
        for word, spelling in incoming.entries.items():
            if word in lexicon.entries and not args.overwrite:
                continue
            if word in lexicon.entries:
                replaced += 1
            else:
                added += 1
            lexicon.entries[word] = spelling
        save_lexicon(lexicon, _lexicon_path(args))
        print(f"Imported {added} new, {replaced} replaced ({len(lexicon)} entries total).")
        return 0
    print(f"error: unknown lexicon command {args.lexicon_command!r}", file=sys.stderr)
    return 2


def _list_styles(args: argparse.Namespace) -> int:
    for name in list_styles():
        preset = STYLES[name]
        print(f"{name:<9} {preset.description}")
    return 0


def _prosody(args: argparse.Namespace) -> int:
    profile = _profile_from_args(args)
    if profile is None:
        return 2
    try:
        source, source_rate = load_wav(args.source)
    except AudioError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if source_rate != TARGET_SAMPLE_RATE:
        source = resample(source, source_rate, TARGET_SAMPLE_RATE)
    model = VoiceModel.from_profile(profile)
    try:
        contour = extract_prosody(source, TARGET_SAMPLE_RATE)
        result = speak_with_prosody(args.text, model, source, seed=args.seed, style=args.style)
    except (ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    write_wav(args.out, result.samples, TARGET_SAMPLE_RATE)
    print(describe_model(model))
    print(contour.describe())
    print(f"Speaking ({result.n_words} words, {result.duration_s:.1f}s): {result.text!r}")
    print(f"Style: {result.style}")
    print(f"Pitch: {result.mean_f0:.0f} Hz (target {model.mean_f0:.0f} Hz)")
    print(f"Similarity to reference voice: {result.similarity:.3f}")
    print(f"Spoken audio written to {args.out}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    profile = _profile_from_args(args)
    if profile is None:
        return 2
    try:
        evaluation = evaluate_file(args.wav, profile)
    except (AudioError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(describe(profile))
    print(evaluation.describe())
    print(f"Verdict: {evaluation.verdict} — {'passed' if evaluation.passed else 'failed'}")
    if args.report:
        case = EvalCase("evaluate", "file", profile.name, profile.name)
        report = GoldSetReport([CaseEvaluation(case, evaluation)])
        with open(args.report, "w", encoding="utf-8") as handle:
            handle.write(format_report(report))
        print(f"Report written to {args.report}")
    return 0 if evaluation.passed else 1


def _verify(args: argparse.Namespace) -> int:
    if args.calibrate:
        report = evaluate_verification()
        print(report.headline())
        if args.report:
            with open(args.report, "w", encoding="utf-8") as handle:
                handle.write(format_verification_report(report))
            print(f"Report written to {args.report}")
        return 0
    profile = _profile_from_args(args)
    if profile is None:
        return 2
    if not args.wav:
        print("error: give a WAV file to verify", file=sys.stderr)
        return 2
    try:
        result = verify_file(args.wav, profile, threshold=args.threshold)
    except (AudioError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(describe(profile))
    print(result.describe())
    return 0 if result.accepted else 1


def _morph(args: argparse.Namespace) -> int:
    try:
        first = SpeakerProfile.load(args.profile_a)
        second = SpeakerProfile.load(args.profile_b)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: cannot load profile: {exc}", file=sys.stderr)
        return 2
    try:
        result = morph_profiles(first, second, args.weight, name=args.name)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(result.describe())
    if args.save:
        result.profile.save(args.save)
        print(f"Blended profile saved to {args.save}")
    if args.speak:
        if not args.out:
            print("error: --speak needs --out <path>", file=sys.stderr)
            return 2
        model = VoiceModel.from_profile(result.profile)
        try:
            spoken = speak(args.speak, model, seed=args.seed)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        write_wav(args.out, spoken.samples, TARGET_SAMPLE_RATE)
        print(f"Speaking ({spoken.n_words} words, {spoken.duration_s:.1f}s): {spoken.text!r}")
        print(f"Pitch: {spoken.mean_f0:.0f} Hz (target {model.mean_f0:.0f} Hz)")
        print(f"Spoken audio written to {args.out}")
    return 0


def _matrix(args: argparse.Namespace) -> int:
    library = _library(args)
    try:
        report = build_matrix_report(library, threshold=args.threshold)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(report.to_json())
        return 0
    text = format_matrix_report(report)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text)
        print(f"Report written to {args.out}")
    else:
        print(text, end="")
    return 0


def _identify(args: argparse.Namespace) -> int:
    library = _library(args)
    entries = library.list_voices()
    if not entries:
        print("error: the library is empty — analyse a reference clip first", file=sys.stderr)
        return 2
    try:
        result = identify_file(
            args.wav,
            [entry.profile for entry in entries],
            threshold=args.threshold,
            top_n=args.top,
        )
    except (AudioError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(result.describe())
    return 0 if result.identified else 1


def _eval(args: argparse.Namespace) -> int:
    report = evaluate_gold_set()
    print(report.headline())
    for item in report.cases:
        status = "pass" if item.evaluation.passed else "FAIL"
        print(f"{item.case.name}: {item.evaluation.describe()} — {status}")
    if args.report:
        with open(args.report, "w", encoding="utf-8") as handle:
            handle.write(format_report(report))
        print(f"Report written to {args.report}")
    if args.record:
        config = _load_config_or_none()
        if config is None:
            return 2
        history_path = args.history or effective_eval_history_path(config)
        previous = load_runs(history_path)
        run = run_from_report(report, label=args.label)
        append_run(history_path, run)
        print(f"Run recorded to {history_path}")
        if previous:
            warnings = find_regressions(run, previous[-1])
            if warnings:
                print("Regressions vs the previous run:")
                for warning in warnings:
                    print(f"  - {warning}")
            else:
                print("No regressions vs the previous run.")
    return 0 if report.pass_rate == 1.0 else 1


def _eval_history(args: argparse.Namespace) -> int:
    config = _load_config_or_none()
    if config is None:
        return 2
    history_path = args.history or effective_eval_history_path(config)
    try:
        runs = load_runs(history_path)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not runs:
        print(f"No recorded runs yet ({history_path}). Run `voice-studio eval --record` first.")
        return 0
    if args.json:
        print(json.dumps([run.to_dict() for run in runs], indent=2))
        return 0
    print(format_history(runs))
    print(summarize_trend(runs).headline())
    return 0


def _batch(args: argparse.Namespace) -> int:
    try:
        job = load_job_file(args.jobs)
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: cannot load job file {args.jobs!r}: {exc}", file=sys.stderr)
        return 2
    if args.out_dir:
        job.out_dir = args.out_dir

    def _progress(result) -> None:
        status = "ok" if result.ok else result.status
        print(f"[{result.index}] {result.kind}: {status} — {result.summary or result.error}")

    # --workers wins, then the config file, then the job file (None
    # lets run_batch fall back to the job's own "workers" key).
    config = _load_config_or_none()
    if config is None:
        return 2
    requested = args.workers if args.workers is not None else config.workers
    try:
        workers = validate_workers(requested) if requested is not None else None
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result = run_batch(
        job, _library(args), stop_on_error=args.stop_on_error, progress=_progress, workers=workers
    )
    print(result.headline())
    if args.report:
        write_report(result, args.report)
        print(f"Report written to {args.report}")
    if args.result_json:
        write_result_json(result, args.result_json)
        print(f"Result JSON written to {args.result_json}")
    return 0 if result.passed else 1


def _serve(args: argparse.Namespace) -> int:
    config = _load_config_or_none()
    if config is None:
        return 2
    token_file = args.token_file or config.token_file
    token = args.token
    if token_file is not None:
        if token is not None:
            print("error: --token and --token-file cannot be combined", file=sys.stderr)
            return 2
        try:
            with open(token_file, encoding="utf-8") as handle:
                token = handle.readline().strip()
        except OSError as exc:
            print(f"error: cannot read --token-file: {exc}", file=sys.stderr)
            return 2
        if not token:
            print("error: --token-file is empty", file=sys.stderr)
            return 2
    # Flag wins, then the environment, then the config file, then 120.
    rate_limit_flag = args.rate_limit
    if rate_limit_flag is None and RATE_LIMIT_ENV_VAR not in os.environ:
        rate_limit_flag = config.rate_limit
    try:
        rate_limit = resolve_rate_limit(rate_limit_flag)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    serve(
        host=args.host or config.host,
        port=args.port if args.port is not None else config.port,
        library=_library(args),
        token=resolve_token(token),
        rate_limit=rate_limit,
    )
    return 0


def _repl(args: argparse.Namespace) -> int:
    return run_repl(_library(args), out_dir=args.out_dir)


def _load_config_or_none() -> Config | None:
    """Load the config file; on a broken file print the error, return None."""
    try:
        return load_config()
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None


def _config_cmd(args: argparse.Namespace) -> int:
    if args.config_command is None:
        print("usage: voice-studio config {list,get,set,unset,path} ...")
        return 2
    if args.config_command == "path":
        print(str(default_config_path()))
        return 0
    if args.config_command == "list":
        config = _load_config_or_none()
        if config is None:
            return 2
        print(f"# {default_config_path()}")
        for key in CONFIG_KEYS:
            value = getattr(config, key)
            shown = "(not set)" if value is None else str(value)
            print(f"{key} = {shown}  # {CONFIG_HELP[key]}")
        return 0
    if args.config_command in ("get", "set", "unset"):
        if args.key not in CONFIG_KEYS:
            print(
                f"error: unknown config key {args.key!r} (one of: {', '.join(CONFIG_KEYS)})",
                file=sys.stderr,
            )
            return 2
        config = _load_config_or_none()
        if config is None:
            return 2
        if args.config_command == "get":
            value = getattr(config, args.key)
            print("(not set)" if value is None else str(value))
            return 0
        try:
            config.set_value(args.key, "none" if args.config_command == "unset" else args.value)
        except ConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        save_config(config)
        value = getattr(config, args.key)
        if value is None:
            print(f"{args.key} cleared")
        else:
            print(f"{args.key} = {value}")
        return 0
    print(f"error: unknown config command {args.config_command!r}", file=sys.stderr)
    return 2


def _library(args: argparse.Namespace) -> VoiceLibrary:
    config = _load_config_or_none()
    if config is None:
        raise SystemExit(2)
    return VoiceLibrary(args.library or effective_library_dir(config))


def _library_cmd(args: argparse.Namespace) -> int:
    library = _library(args)
    command = args.library_command
    if command == "add":
        try:
            profile = SpeakerProfile.load(args.profile)
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: cannot load profile {args.profile!r}: {exc}", file=sys.stderr)
            return 2
        tags = [tag.strip() for tag in args.tags.split(",")] if args.tags else []
        try:
            entry = library.add(profile, tags=tags, notes=args.notes, overwrite=args.overwrite)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"Added voice {entry.name!r} to the library ({library.path}).")
        return 0
    if command == "list":
        voices = library.list_voices()
        if not voices:
            print("No cloned voices yet — record a reference clip first.")
            return 0
        for entry in voices:
            print(describe_entry(entry))
        return 0
    if command == "show":
        try:
            entry = library.get(args.name)
        except KeyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(describe(entry.profile))
        print(f"Tags: {', '.join(entry.tags) if entry.tags else '(none)'}")
        print(f"Notes: {entry.notes or '(none)'}")
        print(f"Added: {entry.added_at}")
        return 0
    if command == "remove":
        try:
            library.remove(args.name)
        except KeyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"Removed voice {args.name!r} from the library.")
        return 0
    if command == "rename":
        try:
            entry = library.rename(args.old_name, args.new_name)
        except (KeyError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"Renamed voice {args.old_name!r} to {entry.name!r}.")
        return 0
    if command == "tag":
        try:
            entry = library.tag(args.name, *args.tags)
        except KeyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"Voice {entry.name!r} tags: {', '.join(entry.tags)}")
        return 0
    if command == "untag":
        try:
            entry = library.untag(args.name, *args.tags)
        except KeyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"Voice {entry.name!r} tags: {', '.join(entry.tags) if entry.tags else '(none)'}")
        return 0
    if command == "duplicates":
        pairs = library.find_duplicates(threshold=args.threshold)
        if not pairs:
            print(f"No voice pairs above similarity {args.threshold:.2f}.")
            return 0
        for first, second, similarity in pairs:
            print(f"{first} ~ {second}: similarity {similarity:.3f}")
        return 0
    if command == "import-dir":
        result = library.import_dir(args.directory, overwrite=args.overwrite)
        print(f"Imported {len(result['imported'])} voice(s): {', '.join(result['imported'])}")
        if result["skipped"]:
            print(f"Skipped {len(result['skipped'])} file(s): {', '.join(result['skipped'])}")
        return 0
    if command == "prune":
        try:
            removed = library.prune_duplicates(threshold=args.threshold, keep=args.keep)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if not removed:
            print(f"No near-duplicate voices above similarity {args.threshold:.2f}.")
            return 0
        print(f"Removed {len(removed)} duplicate voice(s): {', '.join(removed)}")
        return 0
    if command == "stats":
        print(library.describe_stats())
        return 0
    if command == "search":
        matches = library.search(args.query)
        if not matches:
            print(f"No voices match {args.query!r}.")
            return 0
        for entry in matches:
            print(describe_entry(entry))
        return 0
    if command == "similar":
        try:
            profile = SpeakerProfile.load(args.profile)
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: cannot load profile {args.profile!r}: {exc}", file=sys.stderr)
            return 2
        similar = library.find_similar(profile, top_n=args.top)
        if not similar:
            print("No other voices in the library to compare with.")
            return 0
        for name, similarity in similar:
            print(f"{name}: similarity {similarity:.3f}")
        return 0
    if command == "export":
        try:
            library.export(args.name, args.out)
        except KeyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"Exported voice {args.name!r} to {args.out}")
        return 0
    if command == "import":
        try:
            entry = library.import_voice(args.path, overwrite=args.overwrite)
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: cannot import {args.path!r}: {exc}", file=sys.stderr)
            return 2
        print(f"Imported voice {entry.name!r} into the library.")
        return 0
    if command == "export-pack":
        library.export_pack(args.out)
        print(f"Exported {len(library)} voice(s) to {args.out}")
        return 0
    if command == "backup":
        path = library.backup(args.dir)
        print(f"Backed up {len(library)} voice(s) to {path}")
        return 0
    if command == "report":
        text = library.report()
        if args.out:
            with open(args.out, "w", encoding="utf-8") as handle:
                handle.write(text)
            print(f"Report written to {args.out}")
        else:
            print(text)
        return 0
    if command == "import-pack":
        try:
            names = library.import_pack(args.path, overwrite=args.overwrite)
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: cannot import pack {args.path!r}: {exc}", file=sys.stderr)
            return 2
        print(f"Imported {len(names)} voice(s): {', '.join(names)}")
        return 0
    print(
        "Usage: voice-studio library {add|list|show|remove|rename|tag|untag|"
        "duplicates|stats|search|similar|export|import|export-pack|import-pack|"
        "import-dir|prune|backup|report}"
    )
    return 2


def _bundle_cmd(args: argparse.Namespace) -> int:
    library = _library(args)
    command = args.bundle_command
    if command == "export":
        try:
            entry = library.get(args.name)
        except KeyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        try:
            path = export_bundle(entry, args.out, references=args.reference)
        except BundleError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        refs = len(args.reference)
        print(
            f"Exported voice {entry.name!r} to {path}"
            + (f" ({refs} reference WAV(s) included)" if refs else "")
            + "."
        )
        return 0
    if command == "import":
        try:
            entry = import_bundle(args.file, library, overwrite=args.overwrite)
        except BundleError as exc:
            print(f"error: cannot import bundle {args.file!r}: {exc}", file=sys.stderr)
            return 2
        print(f"Imported voice {entry.name!r} into the library ({library.path}).")
        return 0
    print("error: give a bundle subcommand: export or import", file=sys.stderr)
    return 2


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "analyze":
        return _analyze(args)
    if args.command == "quality":
        return _quality(args)
    if args.command == "vad":
        return _vad(args)
    if args.command == "compare":
        return _compare(args)
    if args.command == "clone":
        return _clone(args)
    if args.command == "speak":
        return _speak(args)
    if args.command == "dialogue":
        return _dialogue(args)
    if args.command == "narrate":
        return _narrate(args)
    if args.command == "lexicon":
        return _lexicon_cmd(args)
    if args.command == "styles":
        return _list_styles(args)
    if args.command == "prosody":
        return _prosody(args)
    if args.command == "evaluate":
        return _evaluate(args)
    if args.command == "eval":
        return _eval(args)
    if args.command == "eval-history":
        return _eval_history(args)
    if args.command == "verify":
        return _verify(args)
    if args.command == "morph":
        return _morph(args)
    if args.command == "identify":
        return _identify(args)
    if args.command == "matrix":
        return _matrix(args)
    if args.command == "serve":
        return _serve(args)
    if args.command == "batch":
        return _batch(args)
    if args.command == "library":
        return _library_cmd(args)
    if args.command == "bundle":
        return _bundle_cmd(args)
    if args.command == "repl":
        return _repl(args)
    if args.command == "config":
        return _config_cmd(args)
    if args.list_voices:
        library = _library(args)
        voices = library.list_voices()
        if not voices:
            print("No cloned voices yet — record a reference clip first.")
            return 0
        for entry in voices:
            print(describe_entry(entry))
        return 0
    print("Voice Cloning Studio — analyse a reference clip, then clone a voice.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
