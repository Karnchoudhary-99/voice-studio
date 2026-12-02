# Voice Cloning Studio — persistent-configuration baseline

The same sentence in alice's voice (target 112 Hz), once with the
remembered defaults and once with an explicit `--style` override —
`voice-studio config set default_voice alice`,
`voice-studio config set default_style happy`, then
`voice-studio speak "Hello from Mars" --out spoken.wav`:

| run | style | duration | pitch | similarity to alice |
| --- | --- | ---: | ---: | ---: |
| configured defaults | happy | 1.2 s | 112 Hz | 0.943 |
| `--style neutral` | neutral | 1.4 s | 104 Hz | 0.936 |

The defaults change *how* the line is delivered, never *whose*
voice it is: the happy default is shorter and higher (the style's
tempo and pitch lift), the similarity stays in the cloned-voice
band (0.943 vs 0.936), and the explicit flag wins over the file
without touching it.

The file itself is plain JSON — only the keys actually set are
stored:

```json
{
  "version": 1,
  "default_voice": "alice",
  "default_style": "happy",
  "host": "127.0.0.1",
  "port": 8000
}
```

Precedence, verified by the CLI tests in
`tests/test_config_cli.py`: explicit flag > environment variable >
config file > built-in default. `serve` takes host/port/token-file/
rate-limit from the file (a `VOICE_STUDIO_RATE_LIMIT` in the
environment still beats the file); `batch` takes `workers` from the
file only when `--workers` is omitted, and an unset `workers` falls
through to the job file's own `"workers"` key. A malformed file
fails loudly (`error: ...`, exit 2) rather than being silently
ignored. See `src/voice_studio/config.py` for the validation rules
and `README.md` for the full key table.
