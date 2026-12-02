"""CLI tests for `voice-studio config` (persistent defaults)."""

import json

import pytest

from voice_studio.audio import write_wav
from voice_studio.cli import main
from voice_studio.synth import SPEAKER_A, synthesize_utterance

SR = 16000


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Point HOME at a temp dir so the config file stays isolated."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("VOICE_STUDIO_CONFIG", raising=False)
    return tmp_path


def _config_file(home):
    return home / ".voice-studio" / "config.json"


def _library_voice(home, tmp_path, name="alice"):
    """Analyse a synthetic clip and add it to the (temp-HOME) library."""
    wav = tmp_path / f"{name}.wav"
    samples = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=1, sample_rate=SR)
    write_wav(str(wav), samples, SR)
    profile = tmp_path / f"{name}.json"
    assert main(["analyze", str(wav), "--name", name, "--save", str(profile)]) == 0
    assert main(["library", "add", str(profile)]) == 0


def test_config_path(home, capsys):
    assert main(["config", "path"]) == 0
    assert capsys.readouterr().out.strip() == str(_config_file(home))


def test_config_list_shows_defaults(home, capsys):
    assert main(["config", "list"]) == 0
    out = capsys.readouterr().out
    assert str(_config_file(home)) in out
    assert "default_voice = (not set)" in out
    assert "workers = (not set)" in out
    assert "host = 127.0.0.1" in out
    assert "port = 8000" in out


def test_config_set_get_unset_round_trip(home, capsys):
    assert main(["config", "set", "default_voice", "alice"]) == 0
    assert capsys.readouterr().out.strip() == "default_voice = alice"
    assert main(["config", "get", "default_voice"]) == 0
    assert capsys.readouterr().out.strip() == "alice"
    data = json.loads(_config_file(home).read_text())
    assert data["default_voice"] == "alice"
    assert main(["config", "unset", "default_voice"]) == 0
    assert capsys.readouterr().out.strip() == "default_voice cleared"
    assert main(["config", "get", "default_voice"]) == 0
    assert capsys.readouterr().out.strip() == "(not set)"


def test_config_set_validates_values(home, capsys):
    assert main(["config", "set", "port", "eighty"]) == 2
    assert "must be an integer" in capsys.readouterr().err
    assert main(["config", "set", "port", "70000"]) == 2
    assert main(["config", "set", "default_style", "manic"]) == 2
    assert "must be one of" in capsys.readouterr().err
    assert main(["config", "set", "bogus", "x"]) == 2
    assert "unknown config key" in capsys.readouterr().err
    assert main(["config", "get", "bogus"]) == 2
    # Nothing was written for the rejected values.
    assert not _config_file(home).exists()


def test_config_set_cannot_clear_required_keys(home, capsys):
    assert main(["config", "set", "port", "none"]) == 2
    assert "cannot be cleared" in capsys.readouterr().err


def test_config_without_subcommand_is_an_error(capsys):
    assert main(["config"]) == 2
    assert "usage:" in capsys.readouterr().out


def test_config_list_fails_loudly_on_broken_file(home, capsys):
    path = _config_file(home)
    path.parent.mkdir(parents=True)
    path.write_text("{broken", encoding="utf-8")
    assert main(["config", "list"]) == 2
    assert "not valid JSON" in capsys.readouterr().err


def test_config_honours_voice_studio_config_env(home, tmp_path, monkeypatch, capsys):
    custom = tmp_path / "elsewhere" / "cfg.json"
    monkeypatch.setenv("VOICE_STUDIO_CONFIG", str(custom))
    assert main(["config", "set", "default_style", "calm"]) == 0
    assert capsys.readouterr().out.strip() == "default_style = calm"
    assert custom.exists()
    assert not _config_file(home).exists()
    assert main(["config", "path"]) == 0
    assert capsys.readouterr().out.strip() == str(custom)


def test_speak_uses_configured_default_voice(home, tmp_path, capsys):
    _library_voice(home, tmp_path)
    assert main(["config", "set", "default_voice", "alice"]) == 0
    out_path = tmp_path / "spoken.wav"
    assert main(["speak", "Hello world", "--out", str(out_path)]) == 0
    assert out_path.exists()
    assert "Style: neutral" in capsys.readouterr().out


def test_speak_uses_configured_default_style(home, tmp_path, capsys):
    _library_voice(home, tmp_path)
    assert main(["config", "set", "default_voice", "alice"]) == 0
    assert main(["config", "set", "default_style", "happy"]) == 0
    out_path = tmp_path / "spoken.wav"
    assert main(["speak", "Hello world", "--out", str(out_path)]) == 0
    assert "Style: happy" in capsys.readouterr().out
    # An explicit --style wins over the configured one.
    assert main(["speak", "Hello world", "--out", str(out_path), "--style", "calm"]) == 0
    assert "Style: calm" in capsys.readouterr().out


def test_speak_without_voice_or_default_still_errors(home, tmp_path, capsys):
    assert main(["speak", "Hello world", "--out", str(tmp_path / "x.wav")]) == 2
    assert "give a profile file or --voice" in capsys.readouterr().err


def test_speak_with_missing_default_voice_errors(home, tmp_path, capsys):
    assert main(["config", "set", "default_voice", "ghost"]) == 0
    assert main(["speak", "Hello world", "--out", str(tmp_path / "x.wav")]) == 2
    assert "ghost" in capsys.readouterr().err


def test_clone_uses_configured_default_voice(home, tmp_path, capsys):
    _library_voice(home, tmp_path)
    assert main(["config", "set", "default_voice", "alice"]) == 0
    base = tmp_path / "base.wav"
    samples = synthesize_utterance(SPEAKER_A, duration_s=2.0, seed=7, sample_rate=SR)
    write_wav(str(base), samples, SR)
    out_path = tmp_path / "cloned.wav"
    assert main(["clone", str(base), "--out", str(out_path)]) == 0
    assert out_path.exists()
    assert "Cloned audio written to" in capsys.readouterr().out


def test_speak_applies_configured_lexicon(home, tmp_path, capsys):
    _library_voice(home, tmp_path)
    assert main(["config", "set", "default_voice", "alice"]) == 0
    lexicon_path = tmp_path / "lex.json"
    lexicon_path.write_text(
        json.dumps({"version": 1, "entries": {"sql": "sequel"}}), encoding="utf-8"
    )
    assert main(["config", "set", "lexicon_path", str(lexicon_path)]) == 0
    out_path = tmp_path / "spoken.wav"
    assert main(["speak", "Learn SQL today", "--out", str(out_path)]) == 0
    assert "Pronunciation lexicon applied (1 entries)" in capsys.readouterr().out
    # An explicit --lexicon wins over the configured one.
    other = tmp_path / "other.json"
    other.write_text(
        json.dumps({"version": 1, "entries": {"sql": "sequel", "gif": "jif"}}),
        encoding="utf-8",
    )
    assert main(["speak", "Learn SQL today", "--out", str(out_path), "--lexicon", str(other)]) == 0
    assert "Pronunciation lexicon applied (2 entries)" in capsys.readouterr().out


def test_serve_uses_configured_host_port_token_file_and_rate_limit(
    home, tmp_path, monkeypatch, capsys
):
    token_file = tmp_path / "token.txt"
    token_file.write_text("secret-token\n", encoding="utf-8")
    assert main(["config", "set", "host", "0.0.0.0"]) == 0
    assert main(["config", "set", "port", "9001"]) == 0
    assert main(["config", "set", "token_file", str(token_file)]) == 0
    assert main(["config", "set", "rate_limit", "42"]) == 0
    seen = {}

    def _stub_serve(**kwargs):
        seen.update(kwargs)

    monkeypatch.setattr("voice_studio.cli.serve", _stub_serve)
    assert main(["serve"]) == 0
    assert seen["host"] == "0.0.0.0"
    assert seen["port"] == 9001
    assert seen["token"] == "secret-token"
    assert seen["rate_limit"] == 42
    # Flags win over the configured values.
    assert main(["serve", "--host", "127.0.0.9", "--port", "9002"]) == 0
    assert seen["host"] == "127.0.0.9"
    assert seen["port"] == 9002
    assert seen["token"] == "secret-token"


def test_serve_rate_limit_env_beats_config(home, tmp_path, monkeypatch):
    assert main(["config", "set", "rate_limit", "42"]) == 0
    monkeypatch.setenv("VOICE_STUDIO_RATE_LIMIT", "7")
    seen = {}

    def _stub_serve(**kwargs):
        seen.update(kwargs)

    monkeypatch.setattr("voice_studio.cli.serve", _stub_serve)
    assert main(["serve"]) == 0
    assert seen["rate_limit"] == 7


def _stub_run_batch(monkeypatch):
    seen = {}

    class _Result:
        passed = True

        def headline(self):
            return "stubbed batch: all ok"

    def _stub(job, library, **kwargs):
        seen.update(kwargs)
        return _Result()

    monkeypatch.setattr("voice_studio.cli.run_batch", _stub)
    return seen


def _write_jobs(tmp_path, jobs=None):
    # A bare "matrix" task validates with no files on disk; run_batch
    # is stubbed in these tests, so the task never executes.
    path = tmp_path / "jobs.json"
    path.write_text(
        json.dumps({"version": 1, "jobs": jobs or [{"type": "matrix"}]}), encoding="utf-8"
    )
    return str(path)


def test_batch_workers_from_config(home, tmp_path, monkeypatch, capsys):
    seen = _stub_run_batch(monkeypatch)
    assert main(["config", "set", "workers", "4"]) == 0
    assert main(["batch", _write_jobs(tmp_path)]) == 0
    assert seen["workers"] == 4
    # A --workers flag wins over the configured value.
    assert main(["batch", _write_jobs(tmp_path), "--workers", "2"]) == 0
    assert seen["workers"] == 2


def test_batch_workers_unset_falls_back_to_job_file(home, tmp_path, monkeypatch, capsys):
    seen = _stub_run_batch(monkeypatch)
    assert main(["batch", _write_jobs(tmp_path)]) == 0
    assert seen["workers"] is None


def test_lexicon_command_uses_configured_path(home, tmp_path, capsys):
    lexicon_path = tmp_path / "my-lexicon.json"
    assert main(["config", "set", "lexicon_path", str(lexicon_path)]) == 0
    assert main(["lexicon", "add", "SQL", "sequel"]) == 0
    assert "Added sql -> sequel" in capsys.readouterr().out
    assert json.loads(lexicon_path.read_text())["entries"] == {"sql": "sequel"}
    assert not (home / ".voice-studio" / "lexicon.json").exists()
    assert main(["lexicon", "list"]) == 0
    assert "sql -> sequel" in capsys.readouterr().out


def test_eval_history_uses_configured_path(home, tmp_path, capsys):
    history_path = tmp_path / "my-history.jsonl"
    assert main(["config", "set", "eval_history_path", str(history_path)]) == 0
    assert main(["eval", "--record", "--label", "config-test"]) == 0
    assert history_path.exists()
    assert not (home / ".voice-studio" / "eval-history.jsonl").exists()
    assert main(["eval-history"]) == 0
    assert "config-test" in capsys.readouterr().out
