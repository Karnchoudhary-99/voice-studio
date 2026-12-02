"""Persistent configuration: remember the studio's defaults.

The studio's settings used to live only in flags and environment
variables — ``VOICE_STUDIO_TOKEN``, ``VOICE_STUDIO_LIBRARY`` and
friends — so every repeat command re-spelled them. A config file
remembers the boring parts instead: the default voice and style for
``speak``, where the library and lexicon live, and what the API
server binds to.

The file is plain JSON at ``~/.voice-studio/config.json`` (or the
path in ``VOICE_STUDIO_CONFIG``), so a user can read it, edit it by
hand, and version it with a project. Only the keys the user actually
set are stored; everything else falls back to the built-in defaults.

Precedence is always: explicit flag > environment variable > config
file > built-in default. A flag never has to fight the file, and the
file never has to fight the environment.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

from voice_studio.eval_history import default_history_path
from voice_studio.lexicon import default_lexicon_path
from voice_studio.library import default_library_dir
from voice_studio.style import STYLES

CONFIG_FORMAT_VERSION = 1
CONFIG_ENV_VAR = "VOICE_STUDIO_CONFIG"

# Config keys and the type each one expects. ``set`` in the CLI uses
# this table to parse values; ``from_dict`` uses it to reject typos
# and wrong types instead of silently ignoring them.
_FIELD_TYPES: dict[str, type] = {
    "default_voice": str,
    "default_style": str,
    "library_dir": str,
    "lexicon_path": str,
    "eval_history_path": str,
    "host": str,
    "port": int,
    "rate_limit": int,
    "token_file": str,
    "workers": int,
}

# Fields that may be left unset (stored as JSON null / omitted).
_OPTIONAL_FIELDS = {
    "default_voice",
    "default_style",
    "library_dir",
    "lexicon_path",
    "eval_history_path",
    "rate_limit",
    "token_file",
    "workers",
}


class ConfigError(ValueError):
    """The config file exists but cannot be used (bad JSON, bad value)."""


def default_config_path() -> Path:
    """Default config location, honouring ``VOICE_STUDIO_CONFIG``."""
    override = os.environ.get(CONFIG_ENV_VAR)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".voice-studio" / "config.json"


def _validate_int(name: str, value: object, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"config {name!r} must be an integer, got {value!r}")
    if not low <= value <= high:
        raise ConfigError(f"config {name!r} must be between {low} and {high}, got {value}")
    return value


def _validate_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"config {name!r} must be a non-empty string, got {value!r}")
    return value.strip()


@dataclass
class Config:
    """The studio's remembered defaults.

    ``None`` on an optional field means "not configured — fall back
    to the environment or the built-in default". ``host`` and ``port``
    always have a value, so they read as the effective default even
    when the file never mentions them.
    """

    default_voice: str | None = None
    default_style: str | None = None
    library_dir: str | None = None
    lexicon_path: str | None = None
    eval_history_path: str | None = None
    host: str = "127.0.0.1"
    port: int = 8000
    rate_limit: int | None = None
    token_file: str | None = None
    workers: int | None = None

    def __post_init__(self) -> None:
        if self.default_voice is not None:
            self.default_voice = _validate_str("default_voice", self.default_voice)
        if self.default_style is not None:
            self.default_style = _validate_str("default_style", self.default_style)
            if self.default_style not in STYLES:
                known = ", ".join(sorted(STYLES))
                raise ConfigError(
                    f"config 'default_style' must be one of {known}, got {self.default_style!r}"
                )
        if self.library_dir is not None:
            self.library_dir = _validate_str("library_dir", self.library_dir)
        if self.lexicon_path is not None:
            self.lexicon_path = _validate_str("lexicon_path", self.lexicon_path)
        if self.eval_history_path is not None:
            self.eval_history_path = _validate_str("eval_history_path", self.eval_history_path)
        self.host = _validate_str("host", self.host)
        self.port = _validate_int("port", self.port, 1, 65535)
        if self.rate_limit is not None:
            self.rate_limit = _validate_int("rate_limit", self.rate_limit, 0, 100000)
        if self.token_file is not None:
            self.token_file = _validate_str("token_file", self.token_file)
        if self.workers is not None:
            self.workers = _validate_int("workers", self.workers, 1, 16)

    def to_dict(self) -> dict:
        """Serialise, omitting unset optional fields for a tidy file."""
        data: dict = {"version": CONFIG_FORMAT_VERSION}
        for name in _FIELD_TYPES:
            value = getattr(self, name)
            if value is None and name in _OPTIONAL_FIELDS:
                continue
            data[name] = value
        return data

    @classmethod
    def from_dict(cls, data: object) -> Config:
        """Parse a decoded JSON value, rejecting unknown keys and bad types."""
        if not isinstance(data, dict):
            raise ConfigError(f"config file must hold a JSON object, got {type(data).__name__}")
        version = data.get("version", CONFIG_FORMAT_VERSION)
        if version != CONFIG_FORMAT_VERSION:
            raise ConfigError(
                f"unsupported config version {version!r} (expected {CONFIG_FORMAT_VERSION})"
            )
        unknown = sorted(set(data) - {"version"} - set(_FIELD_TYPES))
        if unknown:
            raise ConfigError(f"unknown config key(s): {', '.join(unknown)}")
        kwargs: dict = {}
        for name, expected in _FIELD_TYPES.items():
            if name not in data:
                continue
            value = data[name]
            if value is None:
                if name in _OPTIONAL_FIELDS:
                    kwargs[name] = None
                    continue
                raise ConfigError(f"config {name!r} must not be null")
            if expected is int and (isinstance(value, bool) or not isinstance(value, int)):
                raise ConfigError(f"config {name!r} must be an integer, got {value!r}")
            if expected is str and not isinstance(value, str):
                raise ConfigError(f"config {name!r} must be a string, got {value!r}")
            kwargs[name] = value
        return cls(**kwargs)

    def set_value(self, key: str, raw: str) -> None:
        """Set one key from its string form (the `config set` command).

        Integers are parsed (``"8000"`` -> ``8000``); the strings
        ``""`` / ``"none"`` / ``"null"`` clear an optional field.
        Validation runs through ``__post_init__`` on a copy first, so
        a bad value never half-applies.
        """
        if key not in _FIELD_TYPES:
            raise ConfigError(f"unknown config key {key!r}")
        expected = _FIELD_TYPES[key]
        if raw.strip().lower() in ("", "none", "null"):
            if key not in _OPTIONAL_FIELDS:
                raise ConfigError(f"config {key!r} cannot be cleared (it always has a value)")
            value: object = None
        elif expected is int:
            try:
                value = int(raw, 10)
            except ValueError:
                raise ConfigError(f"config {key!r} must be an integer, got {raw!r}") from None
        else:
            value = raw
        # Validate on a copy first (dataclasses.replace re-runs
        # __post_init__), so a bad value never half-applies.
        trial = replace(self, **{key: value})
        setattr(self, key, getattr(trial, key))


def load_config(path: str | Path | None = None) -> Config:
    """Load the config file; a missing file means "all defaults"."""
    target = Path(path).expanduser() if path is not None else default_config_path()
    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        return Config()
    except OSError as exc:
        raise ConfigError(f"cannot read config file {target}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"config file {target} is not valid JSON: {exc}") from exc
    try:
        return Config.from_dict(data)
    except ConfigError as exc:
        raise ConfigError(f"config file {target}: {exc}") from exc


def save_config(config: Config, path: str | Path | None = None) -> Path:
    """Write the config file, creating its parent directory if needed."""
    target = Path(path).expanduser() if path is not None else default_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")
    return target


def _pick(env_name: str, config_value: str | None, default_fn) -> Path:
    """One precedence step for a path setting.

    An environment variable wins over the config file (the existing
    ``default_*`` helpers already honour the variable); otherwise the
    configured path wins over the built-in default.
    """
    if os.environ.get(env_name):
        return default_fn()
    if config_value is not None:
        return Path(config_value).expanduser()
    return default_fn()


def effective_library_dir(config: Config) -> Path:
    """Library location: ``VOICE_STUDIO_LIBRARY`` > config > default."""
    return _pick("VOICE_STUDIO_LIBRARY", config.library_dir, default_library_dir)


def effective_lexicon_path(config: Config) -> Path:
    """Lexicon location: ``VOICE_STUDIO_LEXICON`` > config > default."""
    return _pick("VOICE_STUDIO_LEXICON", config.lexicon_path, default_lexicon_path)


def effective_eval_history_path(config: Config) -> Path:
    """History location: ``VOICE_STUDIO_EVAL_HISTORY`` > config > default."""
    return _pick("VOICE_STUDIO_EVAL_HISTORY", config.eval_history_path, default_history_path)


#: Config keys in display order, for `config list`.
CONFIG_KEYS: list[str] = list(_FIELD_TYPES)

#: One-line help for each key, shown by `config list --help` text.
CONFIG_HELP: dict[str, str] = {
    "default_voice": "Voice `speak`/`clone` use when no --voice or profile is given",
    "default_style": "Speaking style `speak` uses when --style is omitted",
    "library_dir": "Where the voice library lives",
    "lexicon_path": "Pronunciation lexicon applied by `speak` when --lexicon is omitted",
    "eval_history_path": "Where `eval --record` appends gold-set runs",
    "host": "Host `serve` binds to",
    "port": "Port `serve` binds to",
    "rate_limit": "Requests/minute per key for `serve` (empty = server default 120)",
    "token_file": "File holding the API token `serve` requires",
    "workers": "Threads `batch` runs tasks on when --workers is omitted (empty = the job file's workers, else 1)",
}
