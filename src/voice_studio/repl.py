"""Interactive REPL: try the studio without memorising flags.

Start it with ``voice-studio repl``. One command per line::

    help                        show this list
    list                        list library voices
    analyze <wav> <name>        analyse a reference clip into the library
    speak <voice> <text...>     speak text in a voice, save a WAV
    clone <voice> <wav> [out]   reshape a recording toward a voice
    compare <wav1> <wav2>       similarity between two recordings
    quit                        leave the REPL

Commands never raise: a bad file, an unknown voice, or a typo comes
back as an ``error: ...`` line and the session carries on. Spoken and
cloned audio lands in ``repl-out/`` (or the directory given to
:func:`run_repl`), so nothing is written into the library by
accident. ``Ctrl-D`` (EOF) exits cleanly, like ``quit``.
"""

from __future__ import annotations

import shlex
from pathlib import Path

try:  # History + line editing in real terminals; the REPL works without it.
    import readline  # noqa: F401
except ImportError:  # pragma: no cover - readline is absent on some builds
    readline = None  # type: ignore[assignment]

from voice_studio.analyze import analyze_reference
from voice_studio.audio import TARGET_SAMPLE_RATE, AudioError, load_wav, resample, write_wav
from voice_studio.clone import VoiceModel, clone_voice
from voice_studio.embedding import cosine_similarity, embed_samples
from voice_studio.library import VoiceLibrary, describe_entry
from voice_studio.tts import speak

BANNER = (
    "Voice Cloning Studio — interactive mode. Type 'help' for commands, 'quit' to leave."
)

HELP = """Commands:
  help                        show this list
  list                        list library voices
  analyze <wav> <name>        analyse a reference clip into the library
  speak <voice> <text...>     speak text in a voice, save a WAV
  clone <voice> <wav> [out]   reshape a recording toward a voice
  compare <wav1> <wav2>       similarity between two recordings
  quit                        leave the REPL"""


class ReplSession:
    """One REPL session: a library, an output directory, and a command table."""

    def __init__(self, library: VoiceLibrary, out_dir: str | Path = "repl-out") -> None:
        self.library = library
        self.out_dir = Path(out_dir)
        self.done = False

    # -- plumbing ----------------------------------------------------------

    def _out_path(self, name: str) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        return self.out_dir / name

    def _model(self, voice: str) -> VoiceModel:
        return VoiceModel.from_profile(self.library.get(voice).profile)

    # -- commands ----------------------------------------------------------

    def cmd_help(self, args: list[str]) -> str:
        return HELP

    def cmd_list(self, args: list[str]) -> str:
        voices = self.library.list_voices()
        if not voices:
            return "No cloned voices yet — record a reference clip first."
        return "\n".join(describe_entry(entry) for entry in voices)

    def cmd_analyze(self, args: list[str]) -> str:
        if len(args) != 2:
            return "error: usage: analyze <wav> <name>"
        wav, name = args
        result = analyze_reference(wav, name=name)
        self.library.add(result.profile)
        profile = result.profile
        return (
            f"Added voice {name!r}: {profile.mean_f0:.0f} Hz, "
            f"{profile.duration_s:.1f}s, {profile.voiced_fraction:.0%} voiced."
        )

    def cmd_speak(self, args: list[str]) -> str:
        if len(args) < 2:
            return "error: usage: speak <voice> <text...>"
        voice, text = args[0], " ".join(args[1:])
        model = self._model(voice)
        result = speak(text, model)
        out = self._out_path(f"speak-{voice.lower()}-{result.n_words}w.wav")
        write_wav(str(out), result.samples, TARGET_SAMPLE_RATE)
        return (
            f"Spoke {result.n_words} words in {voice!r} "
            f"({result.duration_s:.1f}s, similarity {result.similarity:.3f}) -> {out}"
        )

    def cmd_clone(self, args: list[str]) -> str:
        if len(args) not in (2, 3):
            return "error: usage: clone <voice> <wav> [out]"
        voice, wav = args[0], args[1]
        out = Path(args[2]) if len(args) == 3 else self._out_path(f"clone-{voice.lower()}.wav")
        samples, rate = load_wav(wav)
        if rate != TARGET_SAMPLE_RATE:
            samples = resample(samples, rate, TARGET_SAMPLE_RATE)
        model = self._model(voice)
        result = clone_voice(samples, TARGET_SAMPLE_RATE, model)
        similarity = cosine_similarity(
            embed_samples(result.samples, TARGET_SAMPLE_RATE), model.embedding
        )
        write_wav(str(out), result.samples, TARGET_SAMPLE_RATE)
        return (
            f"Cloned {wav} toward {voice!r}: "
            f"{result.source_f0:.0f} Hz -> {result.target_f0:.0f} Hz, "
            f"similarity {similarity:.3f} -> {out}"
        )

    def cmd_compare(self, args: list[str]) -> str:
        if len(args) != 2:
            return "error: usage: compare <wav1> <wav2>"
        similarities = []
        for wav in args:
            samples, rate = load_wav(wav)
            if rate != TARGET_SAMPLE_RATE:
                samples = resample(samples, rate, TARGET_SAMPLE_RATE)
            similarities.append(embed_samples(samples, rate))
        score = cosine_similarity(similarities[0], similarities[1])
        if score >= 0.9:
            verdict = "likely the same voice"
        elif score <= 0.8:
            verdict = "likely different voices"
        else:
            verdict = "uncertain"
        return f"Similarity {score:.3f} — {verdict}."

    def cmd_quit(self, args: list[str]) -> None:
        self.done = True
        return None

    # -- dispatch ----------------------------------------------------------

    def dispatch(self, line: str) -> str | None:
        """Run one input line; returns the text to print (None to exit)."""
        try:
            parts = shlex.split(line)
        except ValueError as exc:
            return f"error: cannot parse line: {exc}"
        if not parts:
            return ""
        command, args = parts[0].lower(), parts[1:]
        handler = {
            "help": self.cmd_help,
            "list": self.cmd_list,
            "analyze": self.cmd_analyze,
            "speak": self.cmd_speak,
            "clone": self.cmd_clone,
            "compare": self.cmd_compare,
            "quit": self.cmd_quit,
            "exit": self.cmd_quit,
        }.get(command)
        if handler is None:
            return f"error: unknown command {command!r} — type 'help' for the list"
        try:
            return handler(args)
        except (OSError, ValueError, KeyError, AudioError) as exc:
            # KeyError str() adds quotes around its message; unwrap it.
            message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
            return f"error: {message}"


def run_repl(
    library: VoiceLibrary,
    input_fn=input,
    output_fn=print,
    out_dir: str | Path = "repl-out",
) -> int:
    """Run the interactive loop until ``quit`` or EOF. Always returns 0."""
    session = ReplSession(library, out_dir=out_dir)
    output_fn(BANNER)
    while not session.done:
        try:
            line = input_fn("voice-studio> ")
        except EOFError:
            break
        except KeyboardInterrupt:
            break
        text = session.dispatch(line)
        if text:
            output_fn(text)
    output_fn("Goodbye.")
    return 0
