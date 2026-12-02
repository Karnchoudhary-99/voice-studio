"""Unit tests for persistent configuration (config.py)."""

import json

import pytest

from voice_studio.config import (
    CONFIG_FORMAT_VERSION,
    Config,
    ConfigError,
    default_config_path,
    effective_eval_history_path,
    effective_lexicon_path,
    effective_library_dir,
    load_config,
    save_config,
)


def test_defaults_are_sane():
    config = Config()
    assert config.host == "127.0.0.1"
    assert config.port == 8000
    assert config.workers is None
    assert config.default_voice is None
    assert config.default_style is None
    assert config.rate_limit is None


def test_round_trip_through_json(tmp_path):
    path = tmp_path / "config.json"
    config = Config(default_voice="alice", default_style="happy", port=9000, workers=4)
    saved = save_config(config, path)
    assert saved == path
    assert json.loads(path.read_text())["version"] == CONFIG_FORMAT_VERSION
    loaded = load_config(path)
    assert loaded == config


def test_missing_file_means_defaults(tmp_path):
    assert load_config(tmp_path / "nope.json") == Config()


def test_unset_optionals_are_omitted_from_file(tmp_path):
    path = tmp_path / "config.json"
    save_config(Config(), path)
    data = json.loads(path.read_text())
    assert "default_voice" not in data
    assert "rate_limit" not in data
    assert "workers" not in data
    assert data["host"] == "127.0.0.1"
    assert data["port"] == 8000


def test_malformed_json_is_rejected(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid JSON"):
        load_config(path)


def test_non_object_is_rejected(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ConfigError, match="must hold a JSON object"):
        load_config(path)


def test_unknown_key_is_rejected(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"bogus": 1}), encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown config key"):
        load_config(path)


def test_unsupported_version_is_rejected(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"version": 99}), encoding="utf-8")
    with pytest.raises(ConfigError, match="unsupported config version"):
        load_config(path)


def test_wrong_types_are_rejected():
    with pytest.raises(ConfigError, match="must be an integer"):
        Config(port="8000")
    with pytest.raises(ConfigError, match="must be an integer"):
        Config(port=True)
    with pytest.raises(ConfigError, match="must be a non-empty string"):
        Config(default_voice="   ")
    with pytest.raises(ConfigError, match="must not be null"):
        Config.from_dict({"host": None})


def test_ranges_are_enforced():
    with pytest.raises(ConfigError, match="between 1 and 65535"):
        Config(port=0)
    with pytest.raises(ConfigError, match="between 1 and 65535"):
        Config(port=70000)
    with pytest.raises(ConfigError, match="between 0 and 100000"):
        Config(rate_limit=-1)
    with pytest.raises(ConfigError, match="between 1 and 16"):
        Config(workers=17)
    with pytest.raises(ConfigError, match="must be one of"):
        Config(default_style="manic")
    Config(port=1, rate_limit=0, workers=16, default_style="calm")


def test_set_value_parses_ints_and_clears_optionals():
    config = Config()
    config.set_value("port", "9000")
    assert config.port == 9000
    config.set_value("default_voice", "alice")
    assert config.default_voice == "alice"
    config.set_value("default_voice", "none")
    assert config.default_voice is None


def test_set_value_rejects_bad_values_without_applying():
    config = Config(port=8000)
    with pytest.raises(ConfigError, match="must be an integer"):
        config.set_value("port", "eighty")
    assert config.port == 8000
    with pytest.raises(ConfigError, match="unknown config key"):
        config.set_value("bogus", "x")
    with pytest.raises(ConfigError, match="cannot be cleared"):
        config.set_value("port", "none")
    assert config.port == 8000


def test_default_path_honours_home_and_env(tmp_path, monkeypatch):
    # Both Path.home() and "~" expansion read $HOME on POSIX.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("VOICE_STUDIO_CONFIG", raising=False)
    assert default_config_path() == tmp_path / ".voice-studio" / "config.json"
    monkeypatch.setenv("VOICE_STUDIO_CONFIG", "~/custom/config.json")
    assert default_config_path() == tmp_path / "custom" / "config.json"


def test_save_creates_parent_directory(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.delenv("VOICE_STUDIO_CONFIG", raising=False)
    saved = save_config(Config(default_voice="alice"))
    assert saved.exists()
    assert load_config() == Config(default_voice="alice")


def test_effective_paths_prefer_env_over_config(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    config = Config(
        library_dir=str(tmp_path / "cfg-lib"),
        lexicon_path=str(tmp_path / "cfg-lex.json"),
        eval_history_path=str(tmp_path / "cfg-hist.jsonl"),
    )
    for var in ("VOICE_STUDIO_LIBRARY", "VOICE_STUDIO_LEXICON", "VOICE_STUDIO_EVAL_HISTORY"):
        monkeypatch.delenv(var, raising=False)
    assert effective_library_dir(config) == tmp_path / "cfg-lib"
    assert effective_lexicon_path(config) == tmp_path / "cfg-lex.json"
    assert effective_eval_history_path(config) == tmp_path / "cfg-hist.jsonl"
    monkeypatch.setenv("VOICE_STUDIO_LIBRARY", str(tmp_path / "env-lib"))
    monkeypatch.setenv("VOICE_STUDIO_LEXICON", str(tmp_path / "env-lex.json"))
    monkeypatch.setenv("VOICE_STUDIO_EVAL_HISTORY", str(tmp_path / "env-hist.jsonl"))
    assert effective_library_dir(config) == tmp_path / "env-lib"
    assert effective_lexicon_path(config) == tmp_path / "env-lex.json"
    assert effective_eval_history_path(config) == tmp_path / "env-hist.jsonl"


def test_effective_paths_fall_back_to_builtins(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    for var in ("VOICE_STUDIO_LIBRARY", "VOICE_STUDIO_LEXICON", "VOICE_STUDIO_EVAL_HISTORY"):
        monkeypatch.delenv(var, raising=False)
    config = Config()
    assert effective_library_dir(config) == tmp_path / ".voice-studio" / "library"
    assert effective_lexicon_path(config) == tmp_path / ".voice-studio" / "lexicon.json"
    assert effective_eval_history_path(config) == tmp_path / ".voice-studio" / "eval-history.jsonl"
